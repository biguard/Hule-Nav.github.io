import math
import time
from pathlib import Path

import gym
import numpy as np
import cv2

import sys
import os

# ===========================
# 尝试导入 ROS 相关依赖，如果没有（比如只做离线图片测试），用占位类代替，
# 这样 main_with_gpt40_real.py 在 USE_TEST_IMAGE=True 时不会因为 import 失败而崩溃。
# ===========================
try:
    from arm_control.msg._pos_cmd import PosCmd  # type: ignore
except ImportError:
    class PosCmd:  # 占位，避免导入错误；真机运行时需确保安装 arm_control 包
        def __init__(self):
            self.chx = 0.0
            self.chy = 0.0
            self.chz = 0.0
            self.height = 0.0
            self.mode1 = 0

try:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ARX_ROOT = os.path.join(BASE_DIR, "ARX_Realenv", "ROS2")
    if ARX_ROOT not in sys.path:
        sys.path.append(ARX_ROOT)
    from arx_ros2_env import ARXRobotEnv  # type: ignore
except ImportError:
    ARXRobotEnv = None  # 占位，离线测试不会用到

# depth_to_meters：改为从当前工程 real_robot.nav_utils 导入
try:
    from .nav_utils import depth_to_meters  # type: ignore
except ImportError:
    def depth_to_meters(x: float) -> float:
        return float(x)


# ===============================
# 相机内参（沿用你给的参数）
# ===============================
K = np.array([
    [391.9335632324219, 0.0, 320.5389099121094],
    [0.0, 391.6839294433594, 239.18849182128906],
    [0.0, 0.0, 1.0]
])

FX, FY = K[0, 0], K[1, 1]
CX, CY = K[0, 2], K[1, 2]


# ===============================
# 相机 → base_link 外参（左相机）
# ===============================
T_CAM2REF_L = np.array([
    [-0.01022451527760726, -0.5071681372702741, 0.861786481574838, 0.019333535519116728],
    [-0.9997376669412061, -0.012479673613300601, -0.019205599325708644, -0.23751223916353767],
    [0.020495282049587504, -0.8617567744348205, -0.5069074916879823, 0.13595597780350663],
    [0.0, 0.0, 0.0, 1.0]
])

BIAS_REF2CAM_L = np.array([0.0, 0.48, 0.0, 0.0])


class RealHabitatLikeEnv(gym.Env):
    """
    使用 ARX 真机封装一个 Habitat 风格的环境，接口尽量对齐 ObjectGoal_Env：
      - reset() -> (state, info)
      - plan_act_and_preprocess(planner_input) -> (state, reward, done, info)
    """

    metadata = {}

    def __init__(self, args):
        super().__init__()
        self.args = args

        if ARXRobotEnv is None:
            raise RuntimeError("ARXRobotEnv 未找到，请在真机上部署时安装对应 ROS2 环境。")

        # 真机环境
        self.arx = ARXRobotEnv(
            duration_per_step=1.0 / 20.0,
            min_steps=20,
            max_v_xyz=0.15,
            max_a_xyz=0.20,
            max_v_rpy=0.5,
            max_a_rpy=1.00,
            camera_type="all",
            camera_view=("camera_h",),
            img_size=(args.frame_width, args.frame_height),
        )

        self.dt = 0.05
        self.running = True

        # 观测空间：4 通道（RGB3 + depth1），后续语义通道由 Semantic_Mapping 预测
        self.observation_space = gym.spaces.Box(
            0,
            255,
            shape=(4, args.frame_height, args.frame_width),
            dtype="uint8",
        )

        # 动作空间只做占位，真正用的是 planner_input['action']
        self.action_space = gym.spaces.Discrete(4)

        # 目标信息（可从 args 传入）
        self.goal_cat_id = getattr(args, "goal_cat_id", 0)
        self.goal_name = getattr(args, "goal_name", "object")

        # 里程计状态
        self.x_r = 0.0
        self.y_r = 0.0
        self.theta_r = 0.0
        self.pose_log = []

        self.timestep = 0

        # 默认升高到一定高度
        self.default_height = 15.0
        self._lift_to_default_height()

    # ================= 相机 / 底盘接口 =================

    def _lift_to_default_height(self):
        self.arx.step_lift(self.default_height)

    def _get_color_depth(self):
        frames = self.arx.node.get_camera(
            target_size=(self.args.frame_width, self.args.frame_height),
            return_status=False,
        )
        color = frames.get("camera_h_color")
        depth = frames.get("camera_h_aligned_depth_to_color")
        return color, depth

    def _pixel_to_pw(self, u, v, depth_img):
        """
        像素 (u,v) + 深度 -> 机器人 base_link 下的三维点 Pw
        """
        z = depth_to_meters(float(depth_img[int(v), int(u)]))
        retry = 0
        while z <= 0 and retry < 3:
            _, depth_img = self._get_color_depth()
            z = depth_to_meters(float(depth_img[int(v), int(u)]))
            retry += 1

        x = (u - CX) * z / FX
        y = (v - CY) * z / FY
        Pc = np.array([x, y, z, 1.0], dtype=np.float64)

        Pw = T_CAM2REF_L @ Pc
        Pw = Pw + BIAS_REF2CAM_L
        return Pw

    def _send_base_cmd(self, chx=0.0, chy=0.0, chz=0.0, mode1=1):
        msg = PosCmd()
        msg.chx = float(chx)
        msg.chy = float(chy)
        msg.chz = float(chz)
        base_status = self.arx.node.get_robot_status().get("base")
        msg.height = float(base_status.height) if base_status is not None else 0.0
        msg.mode1 = mode1
        self.arx.node.send_base_msg(msg)

    def _stop(self):
        self._send_base_cmd(0.0, 0.0, 0.0, mode1=2)

    # ================= 里程计积分 =================

    def _initialize_pose(self):
        self.x_r = 0.0
        self.y_r = 0.0
        self.theta_r = 0.0
        self.pose_log = []

    def _update_pose(self, v, omega):
        self.x_r += v * math.cos(self.theta_r) * self.dt
        self.y_r += v * math.sin(self.theta_r) * self.dt
        self.theta_r += omega * self.dt
        self.pose_log.append((self.x_r, self.y_r, self.theta_r))

    def _integrate_motion(self, v, omega, duration):
        t = 0.0
        while t < duration and self.running:
            self._update_pose(v, omega)
            time.sleep(self.dt)
            t += self.dt

    def _get_robot_pose(self):
        return self.x_r, self.y_r, self.theta_r

    # ================= Habitat 兼容接口 =================

    def _compose_state(self, rgb, depth):
        """
        rgb(H,W,3, uint8), depth(H,W) -> state(C,H,W)
        C: [R,G,B,Depth(0~255)]
        """
        h, w = rgb.shape[:2]
        depth_norm = depth.astype(np.float32)
        depth_norm = np.clip(depth_norm, 0.0, 10.0) / 10.0
        depth_norm = (depth_norm * 255.0).astype(np.uint8)
        depth_norm = depth_norm.reshape(h, w, 1)
        state = np.concatenate([rgb.astype(np.uint8), depth_norm], axis=2)
        state = state.transpose(2, 0, 1)
        return state

    def reset(self):
        """
        对齐 ObjectGoal_Env.reset()：
          返回 state: (C,H,W) np.uint8
               info: dict
        """
        self.timestep = 0
        self._initialize_pose()

        color, depth = self._get_color_depth()
        state = self._compose_state(color, depth)

        info = {
            "time": self.timestep,
            "sensor_pose": [0.0, 0.0, 0.0],
            "eve_angle": 1,
            "goal_cat_id": self.goal_cat_id,
            "goal_name": self.goal_name,
            "clear_flag": 0,
            "distance_to_goal": None,
            "spl": None,
            "success": 0,
        }

        return state, info

    def step(self, action_dict):
        """
        可选 step 接口（仿真里是 RLEnv.step），这里只做简单实现。
        action_dict: {"action": int}
        """
        action = int(action_dict["action"])
        if action == 0:
            chx, chz, duration = 0.0, 0.0, 0.0
        elif action == 1:  # forward
            chx, chz, duration = 0.5, 0.0, 0.5
        elif action == 2:  # left
            chx, chz, duration = 0.0, 0.5, 0.5
        elif action == 3:  # right
            chx, chz, duration = 0.0, -0.5, 0.5
        else:
            chx, chz, duration = 0.0, 0.0, 0.0

        v = 0.24 * (chx ** 2)
        omega = chz * (2 * math.pi / 20.6)

        if duration > 0:
            self._send_base_cmd(chx=chx, chz=chz, mode1=1)
            self._integrate_motion(v, omega, duration)
            self._stop()

        color, depth = self._get_color_depth()
        state = self._compose_state(color, depth)

        if len(self.pose_log) >= 2:
            x0, y0, th0 = self.pose_log[-2]
            x1, y1, th1 = self.pose_log[-1]
            dx, dy = x1 - x0, y1 - y0
            dth = th1 - th0
        else:
            dx = dy = dth = 0.0

        self.timestep += 1
        done = self.timestep >= self.args.max_episode_length
        reward = 0.0

        info = {
            "time": self.timestep,
            "sensor_pose": [dx, dy, dth],
            "eve_angle": 1,
            "goal_cat_id": self.goal_cat_id,
            "goal_name": self.goal_name,
            "clear_flag": 0,
            "distance_to_goal": None,
            "spl": None,
            "success": 0,
        }

        return state, reward, done, info

    def plan_act_and_preprocess(self, planner_input: dict):
        """
        关键接口：main_with_gpt40 中调用 envs.plan_act_and_preprocess(planner_inputs)
        这里只关心 planner_input['action']。
        """
        action = int(planner_input.get("action", 3))
        state, rew, done, info = self.step({"action": action})
        return state, rew, done, info

    def close(self):
        self.running = False
        try:
            self._stop()
        except Exception:
            pass
        self.arx.close()

