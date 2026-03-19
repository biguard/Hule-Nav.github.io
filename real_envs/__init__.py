import numpy as np
import torch

from real_robot.real_habitat_env import RealHabitatLikeEnv


class VecPyTorchReal:
    """
    简化版 VecPyTorch，只支持单环境（num_envs = 1），
    接口对齐 envs.VecPyTorch：
      - reset() -> (obs, infos)
      - plan_act_and_preprocess(planner_inputs) -> (obs, rews, dones, infos)
    """

    def __init__(self, args, device):
        self.device = device
        self.env = RealHabitatLikeEnv(args)
        self.num_envs = 1
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    def reset(self):
        state, info = self.env.reset()
        obs = torch.from_numpy(state).float().to(self.device)  # (C,H,W)
        obs = obs.unsqueeze(0)  # (1,C,H,W)
        infos = [info]
        return obs, infos

    def plan_act_and_preprocess(self, inputs_list):
        """
        inputs_list: list[dict]，长度 == num_envs；这里 num_envs=1
        """
        planner_input = inputs_list[0]
        state, rew, done, info = self.env.plan_act_and_preprocess(planner_input)

        obs = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        rews = [rew]
        dones = np.array([done], dtype=bool)
        infos = [info]
        return obs, rews, dones, infos

    def close(self):
        self.env.close()


def make_vec_envs_real(args):
    device = args.device
    return VecPyTorchReal(args, device)

