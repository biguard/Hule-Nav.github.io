import math
import os
import shutil
import cv2
import numpy as np
import skimage.morphology
from skimage import measure
from PIL import Image
from torchvision import transforms
import time
import matplotlib.colors as mcolors
from envs.utils.fmm_planner import FMMPlanner
from envs.habitat.objectgoal_env import ObjectGoal_Env
from envs.habitat.objectgoal_env21 import ObjectGoal_Env21
from agents.utils.semantic_prediction import SemanticPredMaskRCNN
from constants import color_palette
import envs.utils.pose as pu
import agents.utils.visualization as vu
import csv
from RedNet.RedNet_model import load_rednet
from constants import mp_categories_mapping
import torch
import json
import subprocess
import random
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower


class Sem_Exp_Env_Agent(ObjectGoal_Env21):
    """The Sem_Exp environment agent class. A seperate Sem_Exp_Env_Agent class
    object is used for each environment thread.

    """

    def __init__(self, args, rank, config_env, dataset):

        self.args = args
        super().__init__(args, rank, config_env, dataset)

        # initialize transform for RGB observations
        self.res = transforms.Compose(
            [transforms.ToPILImage(),
             transforms.Resize((args.frame_height, args.frame_width),
                               interpolation=Image.NEAREST)])

        # initialize semantic segmentation prediction model
        if args.sem_gpu_id == -1:
            args.sem_gpu_id = config_env.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID

        self.device = args.device
        self.sem_pred = SemanticPredMaskRCNN(args)
        self.red_sem_pred = load_rednet(
            self.device, ckpt='RedNet/model/rednet_semmap_mp3d_40.pth', resize=True,  # since we train on half-vision
        )
        self.red_sem_pred.eval()
        # self.red_sem_pred.to(self.device)

        # initializations for planning:
        self.selem = skimage.morphology.disk(3)

        self.obs = None
        self.obs_shape = None
        self.collision_map = None
        self.visited = None
        self.visited_vis = None
        self.col_width = None
        self.curr_loc = None
        self.last_loc = None
        self.last_action = None
        self.count_forward_actions = None
        self.obs_history_buffer = []

        self.replan_count = 0
        self.collision_n = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.sem_map_vis_rotated = None

        if args.visualize or args.print_images:
            self.legend = cv2.imread('docs/legend.png')
            self.vis_image = None
            self.rgb_vis = None

        self.fail_case = {}
        self.fail_case['collision'] = 0
        self.fail_case['success'] = 0
        self.fail_case['detection'] = 0
        self.fail_case['exploration'] = 0

        self.eve_angle = 0

        self.image_counter = 0

    def reset(self):
        args = self.args

        self.replan_count = 0
        self.collision_n = 0
        self.collision_cooldown = 0

        obs, info = super().reset()
        obs = self._preprocess_obs(obs)

        self.obs_shape = obs.shape

        # Episode initializations
        map_shape = (args.map_size_cm // args.map_resolution,
                     args.map_size_cm // args.map_resolution)
        self.collision_map = np.zeros(map_shape)
        self.visited = np.zeros(map_shape)
        self.visited_vis = np.zeros(map_shape)
        self.col_width = 1
        self.count_forward_actions = 0
        self.curr_loc = [args.map_size_cm / 100.0 / 2.0,
                         args.map_size_cm / 100.0 / 2.0, 0.]
        self.last_action = None
        self.obs_history_buffer = []
        self.history_length = 3

        self.eve_angle = 0
        self.eve_angle_old = 0
        self.pending_llm_actions = []

        info['eve_angle'] = self.eve_angle

        self.pending_llm_actions = []

        if args.visualize or args.print_images:
            self.vis_image = vu.init_vis_image(self.goal_name, self.legend)

        return obs, info

    def plan_act_and_preprocess(self, planner_inputs):
        """Function responsible for planning, taking the action and
        preprocessing observations

        Args:
            planner_inputs (dict):
                dict with following keys:
                    'map_pred'  (ndarray): (M, M) map prediction
                    'goal'      (ndarray): (M, M) mat denoting goal locations
                    'pose_pred' (ndarray): (7,) array denoting pose (x,y,o)
                                 and planning window (gx1, gx2, gy1, gy2)
                     'found_goal' (bool): whether the goal object is found

        Returns:
            obs (ndarray): preprocessed observations ((4+C) x H x W)
            reward (float): amount of reward returned after previous action
            done (bool): whether the episode has ended
            info (dict): contains timestep, pose, goal category and
                         evaluation metric info
        """
        # s_time = time.time()

        # plan
        if planner_inputs["wait"]:
            self.last_action = None
            self.info["sensor_pose"] = [0., 0., 0.]
            return np.zeros(self.obs.shape), self.fail_case, False, self.info

        # Reset reward if new long-term goal
        if planner_inputs["new_goal"]:
            goal = planner_inputs['goal']
            if np.sum(goal == 1) == 1 and self.args.task_config == "tasks/objectnav_gibson.yaml":
                frontier_loc = np.where(goal == 1)
                # self.info["g_reward"] = self.get_llm_distance(planner_inputs["map_target"], frontier_loc)

            # self.collision_map = np.zeros(self.visited.shape)
            self.info['clear_flag'] = 0

        action_origin = self._plan(planner_inputs)

        # c_time = time.time()
        # ss_time = c_time - s_time
        # print('plan map: %.3f秒'%ss_time) 0.19

        if self.collision_n > 80 or self.replan_count > 76:
            self.info['clear_flag'] = 1
            self.collision_n = 0

        if self.args.visualize or self.args.print_images:
            # print(planner_inputs)
            self._visualize(planner_inputs)
            # print(planner_inputs['goal'])

        from agents.vlm_policy import LLaVAClient
        base_url = "http://localhost:7885"
        llava_client = LLaVAClient(base_url=base_url)
        text = f"""
        Try to explore the environment, move to the '{self.goal_name}' and stop. And describe the map.
        """
        map = cv2.cvtColor(self.sem_map_vis_rotated, cv2.COLOR_BGR2RGB)
        image = cv2.cvtColor(self.rgb_vis, cv2.COLOR_BGR2RGB)

        if len(self.obs_history_buffer) >= self.history_length:
            self.obs_history_buffer.pop(0)
            self.obs_history_buffer.append(self.rgb_vis.copy())

        imgs = [cv2.cvtColor(self.rgb_vis, cv2.COLOR_BGR2RGB)]  # 当前帧 t

        # 添加历史帧（从后往前）
        history_needed = self.history_length
        for i in range(1, history_needed + 1):
            if len(self.obs_history_buffer) - i >= 0:
                img = self.obs_history_buffer[-i]
            else:
                img = self.rgb_vis  # 不足补当前帧
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # print("with map!")
        # ret= llava_client.process_image(text, image)
        # ret= llava_client.process_frame(text, map, image)
        # ret= llava_client.process_frame_withhistory(text, map, imgs)
        # # action = int(ret.strip().split()[0])
        # action_str = ret.strip().split()[0]
        # # print(ret)
        # ACTION_MAP = {
        #     "Stop": 0,
        #     "Forward": 1,
        #     "Left": 2,
        #     "Right": 3
        # }
        # # action = ACTION_MAP.get(action_str, -1)

        # 连续执行多个动作：
        if len(self.pending_llm_actions) == 0:
            ret = llava_client.process_frame_withhistory(text, map, imgs)
            action_strs = ret.strip().split()
            cleaned_actions = [s.strip('.,') for s in action_strs]
            ACTION_MAP = {"Stop": 0, "Forward": 1, "Left": 2, "Right": 3}
            self.pending_llm_actions = [a for a in cleaned_actions if a in ACTION_MAP]

        if len(self.pending_llm_actions) > 0:
            next_action_str = self.pending_llm_actions.pop(0)
            ACTION_MAP = {"Stop": 0, "Forward": 1, "Left": 2, "Right": 3}
            action = ACTION_MAP.get(next_action_str, -1)
        else:
            action = -1

        if self.collision_cooldown == 0 and self.collision_n > 15:
            self.collision_cooldown = 10
            print("collision:", self.collision_n, "!!!!!!!!!!!!")

        if self.collision_cooldown > 0:
            action = action_origin
            if random.random() < 0.5:
                # 50% 概率选择随机动作（除了 Stop）
                action = random.choice([1, 2, 3])  # Forward, Left, Right
                print(">>> collision cooldown RANDOM ACTION")
            else:
                action = action_origin
                print(">>> collision cooldown ORIGINAL ACTION")
            self.collision_cooldown -= 1
            if self.collision_cooldown == 0:
                self.collision_n = 0
            print(">>> collision cooldown START")
        # goal_pos = self.habitat_env.current_episode.goals[0].position

        # follower = ShortestPathFollower(
        #     self.habitat_env.sim, 0.3, False
        # )
        # best_action = follower.get_next_action(
        #             goal_pos
        #         )
        # print(goal_pos)
        # # print(best_action)

        # print(self.curr_loc)
        # print(self.curr_distance)
        # print(self.get_sim_location())
        # print(self.get_reward(goal_pos))
        # print(self.get_info)
        if planner_inputs['found_goal']:
            action = action_origin

            # action =  best_action

        if action >= 0:

            # act
            if "action" in planner_inputs:
                action_num = int(planner_inputs["action"])
                action = {'action': action_num}
            else:
                action = {'action': action}

            obs, rew, done, info = super().step(action)

            if done and self.info['success'] == 0:
                if self.info['time'] >= self.args.max_episode_length - 1:
                    self.fail_case['exploration'] += 1
                elif self.replan_count > 26:
                    self.fail_case['collision'] += 1
                else:
                    self.fail_case['detection'] += 1

            if done and self.info['success'] == 1:
                self.fail_case['success'] += 1

            if done:
                self.pending_llm_actions = []
                # 执行 OSS 上传命令
                # self.upload_to_oss()

                # # 删除本地文件夹
                # self.cleanup_episode_folder()

            # preprocess obs
            obs = self._preprocess_obs(obs)
            self.last_action = action['action']
            self.obs = obs
            self.info = info
            info['eve_angle'] = self.eve_angle
            self.done = done
            # print(done)
            # print()

            # e_time = time.time()
            # ss_time = e_time - c_time
            # print('act map: %.3f秒'%ss_time) 0.23

            # info['g_reward'] += rew

            return obs, self.fail_case, done, info

        else:
            self.last_action = None
            self.info["sensor_pose"] = [0., 0., 0.]
            return np.zeros(self.obs_shape), self.fail_case, False, self.info

    def _plan(self, planner_inputs):
        """Function responsible for planning

        Args:
            planner_inputs (dict):
                dict with following keys:
                    'map_pred'  (ndarray): (M, M) map prediction
                    'goal'      (ndarray): (M, M) goal locations
                    'pose_pred' (ndarray): (7,) array  denoting pose (x,y,o)
                                 and planning window (gx1, gx2, gy1, gy2)
                    'found_goal' (bool): whether the goal object is found

        Returns:
            action (int): action id
        """
        args = self.args

        self.last_loc = self.curr_loc

        # Get Map prediction
        map_pred = np.rint(planner_inputs['map_pred'])
        exp_pred = np.rint(planner_inputs['exp_pred'])
        goal = planner_inputs['goal']

        # Get pose prediction and global policy planning window
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = \
            planner_inputs['pose_pred']
        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
        planning_window = [gx1, gx2, gy1, gy2]

        # Get curr loc
        self.curr_loc = [start_x, start_y, start_o]
        r, c = start_y, start_x
        start = [int(r * 100.0 / args.map_resolution - gx1),
                 int(c * 100.0 / args.map_resolution - gy1)]
        start = pu.threshold_poses(start, map_pred.shape)

        self.visited[gx1:gx2, gy1:gy2][start[0] - 0:start[0] + 1,
        start[1] - 0:start[1] + 1] = 1

        # if args.visualize or args.print_images:
        # Get last loc
        last_start_x, last_start_y = self.last_loc[0], self.last_loc[1]
        r, c = last_start_y, last_start_x
        last_start = [int(r * 100.0 / args.map_resolution - gx1),
                      int(c * 100.0 / args.map_resolution - gy1)]
        last_start = pu.threshold_poses(last_start, map_pred.shape)
        self.visited_vis[gx1:gx2, gy1:gy2] = \
            vu.draw_line(last_start, start,
                         self.visited_vis[gx1:gx2, gy1:gy2])

        # Collision check
        if self.last_action == 1 and not planner_inputs["new_goal"]:
            x1, y1, t1 = self.last_loc
            x2, y2, _ = self.curr_loc
            buf = 4
            length = 2

            if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 0.05:
                self.col_width += 2
                if self.col_width == 7:
                    length = 4
                    buf = 3
                self.col_width = min(self.col_width, 5)
            else:
                self.col_width = 1

            dist = pu.get_l2_distance(x1, x2, y1, y2)
            if dist < args.collision_threshold:  # Collision
                self.collision_n += 1
                width = self.col_width
                for i in range(length):
                    for j in range(width):
                        wx = x1 + 0.05 * \
                             ((i + buf) * np.cos(np.deg2rad(t1))
                              + (j - width // 2) * np.sin(np.deg2rad(t1)))
                        wy = y1 + 0.05 * \
                             ((i + buf) * np.sin(np.deg2rad(t1))
                              - (j - width // 2) * np.cos(np.deg2rad(t1)))
                        r, c = wy, wx
                        r, c = int(r * 100 / args.map_resolution), \
                               int(c * 100 / args.map_resolution)
                        [r, c] = pu.threshold_poses([r, c],
                                                    self.collision_map.shape)
                        self.collision_map[r, c] = 1

        stg, replan, stop = self._get_stg(map_pred, start, np.copy(goal),
                                          planning_window)

        if replan:
            self.replan_count += 1
            print("false: ", self.replan_count)
        else:
            self.replan_count = 0

        # Deterministic Local Policy
        if (stop and planner_inputs['found_goal'] == 1) or self.replan_count > 26:
            action = 0  # Stop
        else:
            (stg_x, stg_y) = stg
            angle_st_goal = math.degrees(math.atan2(stg_x - start[0],
                                                    stg_y - start[1]))
            angle_agent = (start_o) % 360.0
            if angle_agent > 180:
                angle_agent -= 360

            relative_angle = (angle_agent - angle_st_goal) % 360.0
            if relative_angle > 180:
                relative_angle -= 360

            ## add the evelution angle
            eve_start_x = int(5 * math.sin(angle_st_goal) + start[0])
            eve_start_y = int(5 * math.cos(angle_st_goal) + start[1])
            if eve_start_x > map_pred.shape[0]: eve_start_x = map_pred.shape[0]
            if eve_start_y > map_pred.shape[0]: eve_start_y = map_pred.shape[0]
            if eve_start_x < 0: eve_start_x = 0
            if eve_start_y < 0: eve_start_y = 0
            # if exp_pred[eve_start_x, eve_start_y] == 0 and self.eve_angle > -60:
            #     action = 5
            #     self.eve_angle -= 30
            # elif exp_pred[eve_start_x, eve_start_y] == 1 and self.eve_angle < 0:
            #     action = 4
            #     self.eve_angle += 30
            # elif relative_angle > self.args.turn_angle / 2.:
            #     action = 3  # Right
            # elif relative_angle < -self.args.turn_angle / 2.:
            #     action = 2  # Left
            # else:
            #     action = 1  # Forward
            if relative_angle > self.args.turn_angle / 2.:
                action = 3  # Right
            elif relative_angle < -self.args.turn_angle / 2.:
                action = 2  # Left
            else:
                action = 1  # Forward

        return action

    def _get_stg(self, grid, start, goal, planning_window):
        """Get short-term goal"""

        [gx1, gx2, gy1, gy2] = planning_window

        x1, y1, = 0, 0
        x2, y2 = grid.shape

        def add_boundary(mat, value=1):
            h, w = mat.shape
            new_mat = np.zeros((h + 2, w + 2)) + value
            new_mat[1:h + 1, 1:w + 1] = mat
            return new_mat

        traversible = skimage.morphology.binary_dilation(
            grid[x1:x2, y1:y2],
            self.selem) != True
        traversible[self.collision_map[gx1:gx2, gy1:gy2]
                    [x1:x2, y1:y2] == 1] = 0
        traversible[cv2.dilate(self.visited_vis[gx1:gx2, gy1:gy2][x1:x2, y1:y2], self.kernel) == 1] = 1

        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
        int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        traversible = add_boundary(traversible)
        goal = add_boundary(goal, value=0)

        planner = FMMPlanner(traversible)
        selem = skimage.morphology.disk(10)
        goal = skimage.morphology.binary_dilation(
            goal, selem) != True
        goal = 1 - goal * 1.
        planner.set_multi_goal(goal)

        state = [start[0] - x1 + 1, start[1] - y1 + 1]
        stg_x, stg_y, replan, stop = planner.get_short_term_goal(state)

        stg_x, stg_y = stg_x + x1 - 1, stg_y + y1 - 1

        return (stg_x, stg_y), replan, stop

    def _preprocess_obs(self, obs, use_seg=True):
        args = self.args
        # print("obs: ", obs)
        obs = obs.transpose(1, 2, 0)
        rgb = obs[:, :, :3]
        depth = obs[:, :, 3:4]
        semantic = obs[:, :, 4:5].squeeze()
        # print("obs: ", semantic.shape)
        if args.use_gtsem:
            self.rgb_vis = rgb
            sem_seg_pred = np.zeros((rgb.shape[0], rgb.shape[1], 15 + 1))
            for i in range(16):
                sem_seg_pred[:, :, i][semantic == i + 1] = 1
        else:
            red_semantic_pred, semantic_pred = self._get_sem_pred(
                rgb.astype(np.uint8), depth, use_seg=use_seg)

            sem_seg_pred = np.zeros((rgb.shape[0], rgb.shape[1], 15 + 1))
            for i in range(0, 15):
                # print(mp_categories_mapping[i])
                sem_seg_pred[:, :, i][red_semantic_pred == mp_categories_mapping[i]] = 1

            sem_seg_pred[:, :, 0][semantic_pred[:, :, 0] == 0] = 0
            sem_seg_pred[:, :, 1][semantic_pred[:, :, 1] == 0] = 0
            sem_seg_pred[:, :, 3][semantic_pred[:, :, 3] == 0] = 0
            sem_seg_pred[:, :, 4][semantic_pred[:, :, 4] == 1] = 1
            sem_seg_pred[:, :, 5][semantic_pred[:, :, 5] == 1] = 1

        # sem_seg_pred = self._get_sem_pred(
        #     rgb.astype(np.uint8), depth, use_seg=use_seg)

        depth = self._preprocess_depth(depth, args.min_depth, args.max_depth)

        ds = args.env_frame_width // args.frame_width  # Downscaling factor
        if ds != 1:
            rgb = np.asarray(self.res(rgb.astype(np.uint8)))
            depth = depth[ds // 2::ds, ds // 2::ds]
            sem_seg_pred = sem_seg_pred[ds // 2::ds, ds // 2::ds]

        depth = np.expand_dims(depth, axis=2)
        state = np.concatenate((rgb, depth, sem_seg_pred),
                               axis=2).transpose(2, 0, 1)

        # # get rbg_obs
        # save_path = f'/home/hpl/PycharmProjects/pythonProject/navigation/L3MVN/tmp/output_obs/obs_{self.image_counter}.jpg'
        # new_width, new_height = 800, 600
        # resized_image = cv2.resize(cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR), (new_width, new_height))
        # cv2.imshow('RGB Image', resized_image)
        # cv2.imwrite(save_path, resized_image)
        # self.image_counter+=1

        return state

    def _preprocess_depth(self, depth, min_d, max_d):
        depth = depth[:, :, 0] * 1

        for i in range(depth.shape[1]):
            depth[:, i][depth[:, i] == 0.] = depth[:, i].max()

        mask2 = depth > 0.99
        depth[mask2] = 0.

        mask1 = depth == 0
        depth[mask1] = 100.0
        # depth = min_d * 100.0 + depth * max_d * 100.0
        depth = min_d * 100.0 + depth * (max_d - min_d) * 100.0
        # depth = depth*1000.

        return depth

    def _get_sem_pred(self, rgb, depth, use_seg=True):
        if use_seg:
            image = torch.from_numpy(rgb).to(self.device).unsqueeze_(0).float()
            depth = torch.from_numpy(depth).to(self.device).unsqueeze_(0).float()
            with torch.no_grad():
                red_semantic_pred = self.red_sem_pred(image, depth)
                red_semantic_pred = red_semantic_pred.squeeze().cpu().detach().numpy()
            semantic_pred, self.rgb_vis = self.sem_pred.get_prediction(rgb)
            semantic_pred = semantic_pred.astype(np.float32)
        else:
            semantic_pred = np.zeros((rgb.shape[0], rgb.shape[1], 16))
            self.rgb_vis = rgb[:, :, ::-1]
        return red_semantic_pred, semantic_pred

    def _visualize(self, inputs):
        args = self.args
        dump_dir = "{}/dump/{}/".format(args.dump_location,
                                        args.exp_name)
        ep_dir = '{}/episodes/thread_{}/eps_{}/'.format(
            dump_dir, self.rank, self.episode_no)
        if not os.path.exists(ep_dir):
            os.makedirs(ep_dir)

        local_w = inputs['map_pred'].shape[0]

        map_pred = inputs['map_pred']
        exp_pred = inputs['exp_pred']
        map_edge = inputs['map_edge']
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = inputs['pose_pred']

        goal = inputs['goal']
        sem_map = inputs['sem_map_pred']

        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)

        sem_map += 5

        no_cat_mask = sem_map == 20
        map_mask = np.rint(map_pred) == 1
        exp_mask = np.rint(exp_pred) == 1
        vis_mask = self.visited_vis[gx1:gx2, gy1:gy2] == 1
        edge_mask = map_edge == 1

        sem_map[no_cat_mask] = 0
        m1 = np.logical_and(no_cat_mask, exp_mask)
        sem_map[m1] = 2

        m2 = np.logical_and(no_cat_mask, map_mask)
        sem_map[m2] = 1

        sem_map[vis_mask] = 3
        sem_map[edge_mask] = 3

        selem = skimage.morphology.disk(4)
        goal_mat = 1 - skimage.morphology.binary_dilation(
            goal, selem) != True

        goal_mask = goal_mat == 1
        sem_map[goal_mask] = 4
        # if np.sum(goal) == 1:
        #     f_pos = np.argwhere(goal == 1)
        #     # fmb = get_frontier_boundaries((f_pos[0][0], f_pos[0][1]))
        #     # goal_fmb = skimage.draw.circle_perimeter(int((fmb[0]+fmb[1])/2), int((fmb[2]+fmb[3])/2), 23)
        #     # goal_fmb = skimage.draw.circle_perimeter(f_pos[0][0], f_pos[0][1], local_w/4-2)
        #     goal_fmb = skimage.draw.circle_perimeter(f_pos[0][0], f_pos[0][1], int(local_w / 4 - 2))
        #     goal_fmb[0][goal_fmb[0] > local_w-1] = local_w-1
        #     goal_fmb[1][goal_fmb[1] > local_w-1] = local_w-1
        #     goal_fmb[0][goal_fmb[0] < 0] = 0
        #     goal_fmb[1][goal_fmb[1] < 0] = 0
        #     # goal_fmb[goal_fmb < 0] =0
        #     goal_mask[goal_fmb[0], goal_fmb[1]] = 1
        #     sem_map[goal_mask] = 4

        color_pal = [int(x * 255.) for x in color_palette]
        sem_map_vis = Image.new("P", (sem_map.shape[1],
                                      sem_map.shape[0]))
        sem_map_vis.putpalette(color_pal)
        sem_map_vis.putdata(sem_map.flatten().astype(np.uint8))
        sem_map_vis = sem_map_vis.convert("RGB")
        sem_map_vis = np.flipud(sem_map_vis)

        sem_map_vis = sem_map_vis[:, :, [2, 1, 0]]
        sem_map_vis = cv2.resize(sem_map_vis, (480, 480),
                                 interpolation=cv2.INTER_NEAREST)
        self.vis_image[50:530, 15:655] = self.rgb_vis
        self.vis_image[50:530, 670:1150] = sem_map_vis

        pos = (
            (start_x * 100. / args.map_resolution - gy1)
            * 480 / map_pred.shape[0],
            (map_pred.shape[1] - start_y * 100. / args.map_resolution + gx1)
            * 480 / map_pred.shape[1],
            np.deg2rad(-start_o)
        )

        agent_arrow = vu.get_contour_points(pos, origin=(670, 50), size=10)
        color = (int(color_palette[11] * 255),
                 int(color_palette[10] * 255),
                 int(color_palette[9] * 255))
        cv2.drawContours(self.vis_image, [agent_arrow], 0, color, -1)
        # ----------------------------------------------------------------------------------------------------------------------
        arrow_pos = (
            (start_x * 100. / args.map_resolution - gy1) * 480 / map_pred.shape[0],
            (map_pred.shape[1] - start_y * 100. / args.map_resolution + gx1) * 480 / map_pred.shape[1],
            np.deg2rad(-start_o)
        )
        agent_arrow = vu.get_contour_points(arrow_pos, origin=(0, 0), size=10)  # 注意：origin 现在是 (0,0) 因为是直接画在地图图像上
        color = (int(color_palette[11] * 255),
                 int(color_palette[10] * 255),
                 int(color_palette[9] * 255))
        cv2.drawContours(sem_map_vis, [agent_arrow], 0, color, -1)

        # direction = self.get_arrow_direction(agent_arrow)
        # print("箭头朝向:", direction)
        # arrow_center = agent_arrow[0]

        angle = self.get_arrow_angle(agent_arrow)
        angle_to_rotate = angle + 90  # 使箭头朝上
        sem_map_vis_rotated = self.rotate_image_by_angle(sem_map_vis, angle_to_rotate)
        crop_size = 240  # 要保留的地图区域大小 (你可以调整)
        h, w = sem_map_vis.shape[:2]
        center_y, center_x = h // 2, w // 2

        # 计算裁剪边界
        y1 = max(center_y - crop_size // 2, 0)
        y2 = min(center_y + crop_size // 2, h)
        x1 = max(center_x - crop_size // 2, 0)
        x2 = min(center_x + crop_size // 2, w)

        # 裁剪图像
        sem_map_vis_rotated = sem_map_vis_rotated[y1:y2, x1:x2]
        output_size = 480  # 最终保存尺寸
        sem_map_vis_rotated = cv2.resize(sem_map_vis_rotated, (output_size, output_size),
                                         interpolation=cv2.INTER_NEAREST)
        self.sem_map_vis_rotated = sem_map_vis_rotated
        # sem_map_vis_rotated = cv2.resize(sem_map_vis_rotated, (480, 480),
        #                          interpolation=cv2.INTER_NEAREST)

        # 提取坐标
        center = tuple(agent_arrow[0].reshape(-1))  # 转成 (x, y)
        tip = tuple(agent_arrow[2].reshape(-1))
        # arrow_x, arrow_y = int(arrow_center[0]), int(arrow_center[1])
        # print(center,tip)
        my_sem_map = inputs['my_sem_map']
        # print(angle)
        info = self.analyze_sector_full_rotation(map_pred, my_sem_map, center, angle)

        # for angle, data in info.items():
        #     status = f"{angle:>3}° | "
        #     status += "🚧 有障碍物" if data["obstacle"] else "✅ 无障碍"
        #     if data["objects"]:
        #         status += f" | 发现物体: {', '.join(data['objects'])}"
        #     else:
        #         status += " | 无物体"
        #     if data["free"]:
        #         status += " | 可通行"
        #     else:
        #         status += " | 不可通行"
        #     print(status)
        # analyze_sector_info(map_pred, exp_pred, my_sem_map, center, tip, radius, min_free_length)

        log_path = os.path.join(ep_dir, "sector_result_log.csv")
        write_header = not os.path.exists(log_path)
        goal_indices = np.argwhere(goal != 0)
        if len(goal_indices) > 0:
            goal_y, goal_x = goal_indices[0]
        else:
            goal_y, goal_x = None, None  # 没有目标点就记个空

        current_action = self.last_action if self.last_action is not None else -1

        done_flag = self.done
        success_flag = self.info['success']
        # print(self.info)
        fail_reason = "none"
        if done_flag and success_flag == 0:
            if self.info['time'] >= self.args.max_episode_length - 1:
                fail_reason = "exploration"
            elif self.replan_count > 26:
                fail_reason = "collision"
            else:
                fail_reason = "detection"

        goal_pos = self.habitat_env.current_episode.goals[0].position
        # print(goal_pos)
        # # print(best_action)
        # # action =  best_action
        # print(self.curr_loc)
        # print(self.curr_distance)
        # print(self.get_sim_location())
        # print(self.get_reward(goal_pos))

        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    ["timestep", "sector_result", "goal", "goal_object", "action", "done", "success", "fail_reason",
                     "goal_pos", "curr_loc", "curr_distance"])

            # 转成 JSON 字符串以便存入 CSV
            json_str = json.dumps(info, ensure_ascii=False)
            goal_indices = (goal_x, goal_y)
            writer.writerow(
                [self.timestep, json_str, goal_indices, self.goal_name, current_action, done_flag, success_flag,
                 fail_reason, goal_pos, self.get_sim_location(), self.curr_distance])

        # with open(log_path, 'a') as f:
        #     if write_header:
        #         f.write("timestep,x,y,direction\n")
        #     f.write(f"{self.timestep},{arrow_x},{arrow_y},{direction}\n")
        # ----------------------------------------------------------------------------------------------------------------------
        if args.visualize:
            # Displaying the image
            cv2.imshow("Thread {}".format(self.rank), self.vis_image)
            cv2.imshow('RGB Image', self.rgb_vis)
            cv2.waitKey(1)

        if args.print_images:
            fn = '{}/episodes/thread_{}/eps_{}/{}-{}-Vis-{}.png'.format(
                dump_dir, self.rank, self.episode_no,
                self.rank, self.episode_no, self.timestep)
            cv2.imwrite(fn, self.vis_image)

            fn = '{}/episodes/thread_{}/eps_{}/{}-{}-obs_image-{}.png'.format(
                dump_dir, self.rank, self.episode_no,
                self.rank, self.episode_no, self.timestep)
            cv2.imwrite(fn, self.rgb_vis)
            fn = '{}/episodes/thread_{}/eps_{}/{}-{}-map_image-{}.png'.format(
                dump_dir, self.rank, self.episode_no,
                self.rank, self.episode_no, self.timestep)
            cv2.imwrite(fn, sem_map_vis_rotated)

    # ----------------------------------------------------------------------------------------------------------------------
    # ----------------------------------------------------------------------------------------------------------------------
    def rotate_image_by_angle(self, img, angle_deg):
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rotated = cv2.warpAffine(img, rot_mat, (w, h),
                                 flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
        return rotated

    def get_arrow_angle(self, pts):
        pt1, _, pt3, _ = pts
        dx, dy = pt3[0] - pt1[0], pt3[1] - pt1[1]
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    # def get_arrow_direction(self, pts):
    #     pt1, _, pt3, _ = pts
    #     dx, dy = pt3[0] - pt1[0], pt3[1] - pt1[1]
    #     angle_rad = np.arctan2(dy, dx)
    #     angle_deg = np.degrees(angle_rad)
    #     return angle_deg
    # pt1, pt2, pt3, pt4 = pts
    # dx, dy = pt3[0] - pt1[0], pt3[1] - pt1[1]
    # angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360  # 注意：dy 不取负号！

    # if 345 <= angle or angle < 15:
    #     return "Right"
    # elif 15 <= angle < 45:
    #     return "Right-Down"
    # elif 45 <= angle < 75:
    #     return "Down-Right"
    # elif 75 <= angle < 105:
    #     return "Down"
    # elif 105 <= angle < 135:
    #     return "Down-Left"
    # elif 135 <= angle < 165:
    #     return "Left-Down"
    # elif 165 <= angle < 195:
    #     return "Left"
    # elif 195 <= angle < 225:
    #     return "Left-Up"
    # elif 225 <= angle < 255:
    #     return "Up-Left"
    # elif 255 <= angle < 285:
    #     return "Up"
    # elif 285 <= angle < 315:
    #     return "Up-Right"
    # elif 315 <= angle < 345:
    #     return "Right-Up"

    def log_pose_and_direction(self, pos, direction):
        dump_dir = "{}/dump/{}/".format(self.args.dump_location, self.args.exp_name)
        ep_dir = '{}/episodes/thread_{}/eps_{}/'.format(dump_dir, self.rank, self.episode_no)
        csv_path = os.path.join(ep_dir, "trajectory.csv")

        arrow_x = int(pos[0] + 670)  # origin[0]
        arrow_y = int(pos[1] + 50)  # origin[1]
        theta_deg = round(np.rad2deg(pos[2]), 2)
        step = self.timestep
        img_name = f"Vis-{step}.png"

        header = ['timestep', 'arrow_x', 'arrow_y', 'theta_deg', 'direction', 'image']
        row = [step, arrow_x, arrow_y, theta_deg, direction, img_name]

        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow(row)

    def analyze_sector_full_rotation(
            self,
            map_pred,
            my_sem_map,
            center,
            facing_angle_deg,
            radius_obs=30,
            radius_obj=100,
            step_angle_deg=30
    ):
        """
        全方向扫描障碍物和物体，以 agent 当前朝向为 0 度，顺时针旋转。

        参数:
        - facing_angle_deg: 当前朝向角度（0 表示上，90 右，180 下，270 左）
        - radius_obs: 障碍物检测最大半径
        - radius_obj: 物体检测最大半径
        - step_angle_deg: 每次扫描的角度增量

        返回格式：
        {
            angle_deg: {
                "obstacle": True/False,
                "objects": [类别名, ...],
                "free": True/False
            },
            ...
        }
        """
        import math

        hm3d_category = [
            "chair", "sofa", "plant", "bed", "toilet", "tv_monitor",
            "bathtub", "shower", "fireplace", "appliances", "towel", "sink",
            "chest_of_drawers", "table", "stairs"
        ]
        num_categories = min(len(hm3d_category), len(my_sem_map))

        cy, cx = center
        H, W = map_pred.shape

        summary = {}

        for angle_deg in range(0, 360, step_angle_deg):
            # 以朝向为0度，顺时针旋转
            scan_angle = (facing_angle_deg + angle_deg) % 360
            angle_rad = math.radians(scan_angle)

            dx = math.cos(angle_rad)
            dy = -math.sin(angle_rad)  # 注意：图像 y 轴向下，取负使其向上为正

            x_float, y_float = cx + 0.5, cy + 0.5

            found_obstacle = False
            found_objects = set()
            free_steps = 0

            for step in range(1, max(radius_obs, radius_obj) + 1):
                x = int(round(x_float))
                y = int(round(y_float))

                if x < 0 or x >= W or y < 0 or y >= H:
                    break

                # ✅ 障碍物检测（只在障碍物半径内考虑）
                if step <= radius_obs and not found_obstacle and map_pred[y][x] != 0:
                    found_obstacle = True

                # ✅ 物体检测（只在物体半径内考虑）
                if step <= radius_obj:
                    for cat_idx in range(num_categories):
                        if my_sem_map[cat_idx][y][x] != 0:
                            found_objects.add(hm3d_category[cat_idx])
                            # print(hm3d_category[cat_idx], x, y)
                            break

                free_steps += 1
                x_float += dx
                y_float += dy

            summary[angle_deg] = {
                "obstacle": found_obstacle,
                "objects": sorted(list(found_objects)),
                "free": not found_obstacle and free_steps >= radius_obs // 2  # 自由判断基于障碍物半径
            }

        return summary

    def upload_to_oss(self):
        """Upload the current episode folder to OSS"""

        # Correctly format the path with f-string
        episode_dir = f"/home/robotic/workspace/L3MVN/L3MVN/tmp/dump/exp1/episodes/thread_0/eps_{self.episode_no}"

        # Execute OSS upload command
        command = f"aws --endpoint-url=http://oss-internal.i.brainpp.cn s3 mv {episode_dir} s3://mem/nav/L3_withreward_full/eps_{int(self.episode_no)} --recursive"
        try:
            print(f"Uploading to OSS from {episode_dir}...")
            subprocess.run(command, shell=True, check=True)
            print("Upload successful!")
        except subprocess.CalledProcessError as e:
            print(f"Error uploading to OSS: {e}")

    def cleanup_episode_folder(self):
        """Delete the local episode folder"""

        # Correctly format the path with f-string
        episode_dir = f"/home/robotic/workspace/L3MVN/L3MVN/tmp/dump/exp1/episodes/thread_0/eps_{self.episode_no}"

        try:
            print(f"Deleting local folder {episode_dir}...")
            shutil.rmtree(episode_dir)
            print(f"Local folder {episode_dir} deleted successfully!")
        except Exception as e:
            print(f"Error deleting local folder: {e}")

