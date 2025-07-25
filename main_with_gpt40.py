from collections import deque, defaultdict
from itertools import count
import os
import logging
import time
import json
import gym
import torch.nn as nn
import torch
import torch.optim as optim
import numpy as np
from torch.autograd import Variable
import torch.nn.functional as F

from transformers import (
    BertTokenizer,
    BertForMaskedLM,
    RobertaTokenizer,
    RobertaForMaskedLM,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    GPTNeoForCausalLM,
    AutoTokenizer,
    AutoModelForCausalLM,
    GPTJForCausalLM,
)

from skimage import measure
import skimage.morphology

import cv2


from model import Semantic_Mapping, FeedforwardNet
from envs.utils.fmm_planner import FMMPlanner
from envs import make_vec_envs
from arguments import get_args
# import algo
import matplotlib.pyplot as plt

from constants import category_to_id, hm3d_category, category_to_id_gibson
import envs.utils.pose as pu
from llm_utils.obs_vlm import get_gpt4
from llm_utils.reward_function import reward_function,euclidean_distance

os.environ["OMP_NUM_THREADS"] = "1"




def find_big_connect(image):
    img_label, num = measure.label(image, connectivity=2, return_num=True)#输出二值图像中所有的连通域
    props = measure.regionprops(img_label)#输出连通域的属性，包括面积等
    # print("img_label.shape: ", img_label.shape) # 480*480
    resMatrix = np.zeros(img_label.shape)
    tmp_area = 0
    for i in range(0, len(props)):
        if props[i].area > tmp_area:
            tmp = (img_label == i + 1).astype(np.uint8)
            resMatrix = tmp
            tmp_area = props[i].area

    return resMatrix


def main():
    args = get_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.cuda:
        torch.cuda.manual_seed(args.seed)

    # Setup Logging
    log_dir = "{}/models/{}/".format(args.dump_location, args.exp_name)
    dump_dir = "{}/dump/{}/".format(args.dump_location, args.exp_name)

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    if not os.path.exists(dump_dir):
        os.makedirs(dump_dir)

    logging.basicConfig(
        filename=log_dir + 'train.log',
        level=logging.INFO)
    print("Dumping at {}".format(log_dir))
    print(args)
    logging.info(args)

    # Logging and loss variables
    num_scenes = args.num_processes
    num_episodes = int(args.num_eval_episodes)
    device = args.device = torch.device("cuda:0" if args.cuda else "cpu")

    g_masks = torch.ones(num_scenes).float().to(device)
    step_masks = torch.zeros(num_scenes).float().to(device)

    if args.eval:
        episode_success = []
        episode_spl = []
        episode_dist = []
        for _ in range(args.num_processes):
            episode_success.append(deque(maxlen=num_episodes))
            episode_spl.append(deque(maxlen=num_episodes))
            episode_dist.append(deque(maxlen=num_episodes))

    episode_sem_frontier = []
    episode_sem_goal = []
    episode_loc_frontier = []
    for _ in range(args.num_processes):
        episode_sem_frontier.append([])
        episode_sem_goal.append([])
        episode_loc_frontier.append([])

    finished = np.zeros((args.num_processes))
    wait_env = np.zeros((args.num_processes))

    g_process_rewards = 0
    g_total_rewards = np.ones((num_scenes))
    g_sum_rewards = 1
    g_sum_global = 1

    stair_flag = np.zeros((num_scenes))
    clear_flag = np.zeros((num_scenes))

    # Starting environments
    torch.set_num_threads(1)
    envs = make_vec_envs(args)
    obs, infos = envs.reset()

    torch.set_grad_enabled(False)

    # Initialize map variables:
    # Full map consists of multiple channels containing the following:
    # 1. Obstacle Map
    # 2. Exploread Area
    # 3. Current Agent Location
    # 4. Past Agent Locations
    # 5,6,7,.. : Semantic Categories
    nc = args.num_sem_categories + 4  # num channels

    # Calculating full and local map sizes
    map_size = args.map_size_cm // args.map_resolution
    full_w, full_h = map_size, map_size # 2400/5=480
    local_w = int(full_w / args.global_downscaling)
    local_h = int(full_h / args.global_downscaling)

    # Initializing full and local map
    full_map = torch.zeros(num_scenes, nc, full_w, full_h).float().to(device)
    local_map = torch.zeros(num_scenes, nc, local_w,
                            local_h).float().to(device)

    local_ob_map = np.zeros((num_scenes, local_w,
                            local_h))

    local_ex_map = np.zeros((num_scenes, local_w,
                            local_h))

    target_edge_map = np.zeros((num_scenes, local_w,
                            local_h))
    target_point_map = np.zeros((num_scenes, local_w,
                            local_h))

    # dialate for target map
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(3, 3))
    tv_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(7, 7))

    # Initial full and local pose
    full_pose = torch.zeros(num_scenes, 3).float().to(device)
    local_pose = torch.zeros(num_scenes, 3).float().to(device)

    # Origin of local map
    origins = np.zeros((num_scenes, 3))

    # Local Map Boundaries
    lmb = np.zeros((num_scenes, 4)).astype(int)

    # Planner pose inputs has 7 dimensions
    # 1-3 store continuous global agent location
    # 4-7 store local map boundaries
    planner_pose_inputs = np.zeros((num_scenes, 7))

    frontier_score_list = []
    for _ in range(args.num_processes):
        frontier_score_list.append(deque(maxlen=10))


    # object_norm_inv_perplexity = torch.tensor(np.load('data/object_norm_inv_perplexity.npy')).to(device)

    def get_local_map_boundaries(agent_loc, local_sizes, full_sizes):
        loc_r, loc_c = agent_loc
        local_w, local_h = local_sizes
        full_w, full_h = full_sizes

        if args.global_downscaling > 1:
            gx1, gy1 = loc_r - local_w // 2, loc_c - local_h // 2
            gx2, gy2 = gx1 + local_w, gy1 + local_h
            if gx1 < 0:
                gx1, gx2 = 0, local_w
            if gx2 > full_w:
                gx1, gx2 = full_w - local_w, full_w

            if gy1 < 0:
                gy1, gy2 = 0, local_h
            if gy2 > full_h:
                gy1, gy2 = full_h - local_h, full_h
        else:
            gx1, gx2, gy1, gy2 = 0, full_w, 0, full_h

        return [gx1, gx2, gy1, gy2]

    def get_frontier_boundaries(frontier_loc, frontier_sizes, map_sizes):
        loc_r, loc_c = frontier_loc
        local_w, local_h = frontier_sizes
        full_w, full_h = map_sizes

        gx1, gy1 = loc_r - local_w // 2, loc_c - local_h // 2
        gx2, gy2 = gx1 + local_w, gy1 + local_h
        if gx1 < 0:
            gx1, gx2 = 0, local_w
        if gx2 > full_w:
            gx1, gx2 = full_w - local_w, full_w

        if gy1 < 0:
            gy1, gy2 = 0, local_h
        if gy2 > full_h:
            gy1, gy2 = full_h - local_h, full_h

        return [int(gx1), int(gx2), int(gy1), int(gy2)]

    def init_map_and_pose():
        full_map.fill_(0.)
        full_pose.fill_(0.)
        full_pose[:, :2] = args.map_size_cm / 100.0 / 2.0

        locs = full_pose.cpu().numpy()
        planner_pose_inputs[:, :3] = locs
        for e in range(num_scenes):
            r, c = locs[e, 1], locs[e, 0]
            loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                            int(c * 100.0 / args.map_resolution)]

            full_map[e, 2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.0

            lmb[e] = get_local_map_boundaries((loc_r, loc_c),
                                              (local_w, local_h),
                                              (full_w, full_h))

            planner_pose_inputs[e, 3:] = lmb[e]
            origins[e] = [lmb[e][2] * args.map_resolution / 100.0,
                          lmb[e][0] * args.map_resolution / 100.0, 0.]

        for e in range(num_scenes):
            local_map[e] = full_map[e, :,
                                    lmb[e, 0]:lmb[e, 1],
                                    lmb[e, 2]:lmb[e, 3]]
            local_pose[e] = full_pose[e] - \
                torch.from_numpy(origins[e]).to(device).float()

    def init_map_and_pose_for_env(e):
        full_map[e].fill_(0.)
        full_pose[e].fill_(0.)
        local_ob_map[e]=np.zeros((local_w,
                            local_h))
        local_ex_map[e]=np.zeros((local_w,
                            local_h))
        target_edge_map[e]=np.zeros((local_w,
                            local_h))
        target_point_map[e]=np.zeros((local_w,
                            local_h))

        step_masks[e]=0
        stair_flag[e] = 0
        clear_flag[e] = 0


        full_pose[e, :2] = args.map_size_cm / 100.0 / 2.0

        locs = full_pose[e].cpu().numpy()
        planner_pose_inputs[e, :3] = locs
        r, c = locs[1], locs[0]
        loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                        int(c * 100.0 / args.map_resolution)]

        full_map[e, 2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.0

        lmb[e] = get_local_map_boundaries((loc_r, loc_c),
                                          (local_w, local_h),
                                          (full_w, full_h))

        planner_pose_inputs[e, 3:] = lmb[e]
        origins[e] = [lmb[e][2] * args.map_resolution / 100.0,
                      lmb[e][0] * args.map_resolution / 100.0, 0.]

        local_map[e] = full_map[e, :, lmb[e, 0]:lmb[e, 1], lmb[e, 2]:lmb[e, 3]]
        local_pose[e] = full_pose[e] - \
            torch.from_numpy(origins[e]).to(device).float()

    init_map_and_pose()


    def remove_small_points(local_ob_map, image, threshold_point, pose):
        # print("goal_cat_id: ", goal_cat_id)
        # print("sem: ", sem.shape)
        selem = skimage.morphology.disk(1)
        traversible = skimage.morphology.binary_dilation(
            local_ob_map, selem) != True
        # traversible = 1 - traversible
        planner = FMMPlanner(traversible)
        goal_pose_map = np.zeros((local_ob_map.shape))
        pose_x = int(pose[0].cpu()) if int(pose[0].cpu()) < local_w-1 else local_w-1
        pose_y = int(pose[1].cpu()) if int(pose[1].cpu()) < local_w-1 else local_w-1
        goal_pose_map[pose_x, pose_y] = 1
        # goal_map = skimage.morphology.binary_dilation(
        #     goal_pose_map, selem) != True
        # goal_map = 1 - goal_map
        planner.set_multi_goal(goal_pose_map)

        img_label, num = measure.label(image, connectivity=2, return_num=True)#输出二值图像中所有的连通域
        props = measure.regionprops(img_label)#输出连通域的属性，包括面积等
        # print("img_label.shape: ", img_label.shape) # 480*480
        # print("img_label.dtype: ", img_label.dtype) # 480*480
        Goal_edge = np.zeros((img_label.shape[0], img_label.shape[1]))
        Goal_point = np.zeros(img_label.shape)
        Goal_score = []

        dict_cost = {}
        for i in range(1, len(props)):
            # print("area: ", props[i].area)
            # dist = pu.get_l2_distance(props[i].centroid[0], pose[0], props[i].centroid[1], pose[1])
            dist = planner.fmm_dist[int(props[i].centroid[0]), int(props[i].centroid[1])] * 5
            dist_s = 8 if dist < 300 else 0

            cost = props[i].area + dist_s

            if props[i].area > threshold_point and dist > 50 and dist < 500:
                dict_cost[i] = cost

        if dict_cost:
            dict_cost = sorted(dict_cost.items(), key=lambda x: x[1], reverse=True)

            # print(dict_cost)
            for i, (key, value) in enumerate(dict_cost):
                # print(i, key)
                Goal_edge[img_label == key + 1] = 1
                Goal_point[int(props[key].centroid[0]), int(props[key].centroid[1])] = i+1 #
                Goal_score.append(value)
                # if i == 3:
                #     break

        return Goal_edge, Goal_point, Goal_score

    def bresenham(x0, y0, x1, y1):
        """Bresenham's Line Algorithm to generate points on a line between two points."""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            points.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = err * 2
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return points

    # def is_path_clear_to_any_target(current_pose, target_edge_map, local_ob_map, seen_edges):
    #     target_indices = np.argwhere(target_edge_map > 0)
    #
    #     current_x, current_y = current_pose
    #     new_target_seen = False
    #
    #     for target_idx in target_indices:
    #         target_x, target_y = target_idx
    #         if not seen_edges[target_x, target_y]:
    #             line_points = bresenham(current_x, current_y, target_x, target_y)
    #             path_clear = all(local_ob_map[pt[0], pt[1]] == 0 for pt in line_points)
    #
    #             if path_clear:
    #                 seen_edges[target_x, target_y] = True  # 将这条边标记为已看到
    #                 new_target_seen = True
    #
    #     return new_target_seen

    def is_path_clear_to_any_target(current_pose, target_edge_map, local_ob_map, seen_edges):
        target_indices = np.argwhere(target_edge_map > 0)

        current_x, current_y = current_pose
        new_target_seen = False

        for target_idx in target_indices:
            target_x, target_y = target_idx
            edge_id = target_edge_map[target_x, target_y]
            if edge_id not in seen_edges:
                line_points = bresenham(current_x, current_y, target_x, target_y)
                # path_clear = all(local_ob_map[pt[0], pt[1]] == 0 for pt in line_points)
                path_clear = all(0 <= pt[0] < local_h and 0 <= pt[1] < local_w and local_ob_map[pt[0], pt[1]] == 0 for pt in line_points)

                if path_clear:
                    seen_edges.add(edge_id)
                    print("current and target:",current_pose,target_idx)
                    new_target_seen = True
                    break  # 可以去掉这个 break ，如果你想检查所有目标边缘点

        return new_target_seen

    def is_path_clear_to_any_target_point(current_pose, target_point_map, local_ob_map, seen_points):
        target_indices = np.argwhere(target_point_map > 0)

        current_x, current_y = current_pose
        new_target_seen = False

        for target_idx in target_indices:
            target_x, target_y = target_idx
            if (target_x, target_y) not in seen_points:
                line_points = bresenham(current_x, current_y, target_x, target_y)
                path_clear = all(
                    0 <= pt[0] < local_h and 0 <= pt[1] < local_w and local_ob_map[pt[0], pt[1]] == 0 for pt in
                    line_points)

                if path_clear:
                    seen_points.add((target_x, target_y))
                    new_target_seen = True
                    break  # 如果只想找到一个新的目标点，可以在这里跳出循环

        return new_target_seen
    def configure_lm(lm):
        """
        Configure the language model, tokenizer, and embedding generator function.

        Sets self.lm, self.lm_model, self.tokenizer, and self.embedder based on the
        selected language model inputted to this function.

        Args:
            lm: str representing name of LM to use

        Returns:
            None
        """

        if lm == "BERT":
            raise NotImplemented
            tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            lm_model = BertForMaskedLM.from_pretrained("bert-base-uncased")
            object_norm_inv_perplexity = compute_object_norm_inv_ppl(
                "./label_matrices/bert_base_mean_pll/room_object.npy")
            start = "[CLS]"
            end = "[SEP]"
            mask_id = 103
        elif lm == "BERT-large":
            raise NotImplemented
            tokenizer = BertTokenizer.from_pretrained("bert-large-uncased")
            lm_model = BertForMaskedLM.from_pretrained("bert-large-uncased")
            # object_norm_inv_perplexity = compute_object_norm_inv_ppl(
            #     "./label_matrices/bert_large_mean_pll/room_object.npy")
            start = "[CLS]"
            end = "[SEP]"
            mask_id = 103
        elif lm == "RoBERTa":
            raise NotImplemented
            tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            lm_model = RobertaForMaskedLM.from_pretrained("roberta-base")
            object_norm_inv_perplexity = compute_object_norm_inv_ppl(
                "./label_matrices/roberta_base_mean_pll/room_object.npy")
            start = "<s>"
            end = "</s>"
            mask_id = tokenizer.convert_tokens_to_ids(
                tokenizer.tokenize("<mask>"))[0]
        elif lm == "RoBERTa-large":
            tokenizer = RobertaTokenizer.from_pretrained("roberta-large")
            lm_model = RobertaForMaskedLM.from_pretrained("roberta-large")
            # object_norm_inv_perplexity = compute_object_norm_inv_ppl(
            #     "./cooccurrency_matrices/" + label_set +
            #     "_roberta_large/room_object.npy")
            start = "<s>"
            end = "</s>"
            mask_id = tokenizer.convert_tokens_to_ids(
                tokenizer.tokenize("<mask>"))[0]
        elif lm == "GPT2-large":
            # raise NotImplemented
            lm_model = GPT2LMHeadModel.from_pretrained("gpt2-large")
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2-large")
            # object_norm_inv_perplexity = compute_object_norm_inv_ppl(
            #     "./label_matrices/gpt2_large_negcrossent/room_object.npy")
        elif lm == "GPT-Neo":
            raise NotImplemented
            lm_model = GPTNeoForCausalLM.from_pretrained("EleutherAI/gpt-neo-1.3B")
            tokenizer = GPT2Tokenizer.from_pretrained("EleutherAI/gpt-neo-1.3B")
            object_norm_inv_perplexity = compute_object_norm_inv_ppl(
                "./label_matrices/gptneo_negcrossent/room_object.npy")
        else:
            print("Model option " + lm + " not implemented yet")
            raise NotImplemented


        lm_model.eval()
        # print("GPT2:")
        print(lm_model.eval())
        lm_model = lm_model.to(device)

        def scoring_fxn(text):
            tokens_tensor = tokenizer.encode(text,
                                            add_special_tokens=False,
                                            return_tensors="pt").to(device)
            with torch.no_grad():
                output = lm_model(tokens_tensor, labels=tokens_tensor)
                loss = output[0]

                return -loss

        # def scoring_fxn(text, mean=True):
        #     # Tokenize input
        #     text = start + " " + text.capitalize() + " " + end
        #     tokenized_text = tokenizer.tokenize(text)
        #     indexed_tokens = tokenizer.convert_tokens_to_ids(tokenized_text)
        #     tokens_tensor = torch.tensor([indexed_tokens]).reshape(-1)
        #     masked_tokens_tensor = tokens_tensor.repeat(tokens_tensor.shape[0] - 3,
        #                                                 1)

        #     # Mask out one token per row
        #     ind1 = np.arange(masked_tokens_tensor.shape[0])
        #     ind2 = np.arange(1, masked_tokens_tensor.shape[0] + 1)
        #     masked_tokens_tensor[ind1, ind2] = mask_id

        #     masked_tokens_tensor = masked_tokens_tensor.to(
        #         device)  # if you have gpu

        #     # Predict all tokens
        #     with torch.no_grad():
        #         total = 0
        #         for i in range(len(masked_tokens_tensor)):
        #             outputs = lm_model(masked_tokens_tensor[i].unsqueeze(0))
        #             predictions = outputs[0]  # .to("cpu")
        #             mask_scores = predictions[0, i + 1]
        #             total += mask_scores[tokens_tensor[i + 1]] - torch.logsumexp(
        #                 mask_scores, dim=0)

        #     Z = len(masked_tokens_tensor) if mean else 1

        #     return total / Z

        return scoring_fxn

    scoring_fxn = configure_lm("GPT2-large")

    ### LLM
    def construct_dist(objs,cname):
        query_str = "A room containing "
        for ob in objs:
            query_str += ob + ", "
        query_str += "and"

        TEMP = []
        for label in category_to_id:
            TEMP_STR = query_str + " "
            TEMP_STR += label + "."
            # get_gpt4(TEMP_STR,cname)

            score = scoring_fxn(TEMP_STR)
            TEMP.append(score)
        dist = torch.tensor(TEMP)

        return dist

    # ### LLM
    # def construct_dist(objs, cname):
    #     query_str = "A room containing "
    #     for ob in objs:
    #         query_str += ob + ", "
    #     query_str += "and "
    #     query_str += cname + "."

    #     score = scoring_fxn(query_str)
    #     # dist = torch.tensor(TEMP)

    #     return score


    # Semantic Mapping
    sem_map_module = Semantic_Mapping(args).to(device)
    sem_map_module.eval()


    # Predict semantic map from frame 1
    poses = torch.from_numpy(np.asarray(
        [infos[env_idx]['sensor_pose'] for env_idx in range(num_scenes)])
    ).float().to(device)

    eve_angle = np.asarray(
        [infos[env_idx]['eve_angle'] for env_idx
            in range(num_scenes)])


    increase_local_map, local_map, local_map_stair, local_pose = \
        sem_map_module(obs, poses, local_map, local_pose, eve_angle)

    local_map[:, 0, :, :][local_map[:, 13, :, :] > 0] = 0


    actions = torch.randn(num_scenes, 2)*6
    # print(actions)
    cpu_actions = nn.Sigmoid()(actions).cpu().numpy()
    # print(cpu_actions)
    global_goals = [[int(action[0] * local_w), int(action[1] * local_h)]
                    for action in cpu_actions]
    global_goals = [[min(x, int(local_w - 1)), min(y, int(local_h - 1))]
                    for x, y in global_goals]

    goal_maps = [np.zeros((local_w, local_h)) for _ in range(num_scenes)]

    for e in range(num_scenes):
        goal_maps[e][global_goals[e][0], global_goals[e][1]] = 1

    planner_inputs = [{} for e in range(num_scenes)]
    for e, p_input in enumerate(planner_inputs):
        p_input['map_pred'] = local_map[e, 0, :, :].cpu().numpy()
        p_input['exp_pred'] = local_map[e, 1, :, :].cpu().numpy()
        p_input['pose_pred'] = planner_pose_inputs[e]
        p_input['goal'] = goal_maps[e]  # global_goals[e]
        p_input['map_target'] = target_point_map[e]  # global_goals[e]
        p_input['new_goal'] = 1
        p_input['found_goal'] = 0
        p_input['wait'] = wait_env[e] or finished[e]
        p_input['action'] = 3
        print("turn around!!!")
        if args.visualize or args.print_images:
            p_input['map_edge'] = target_edge_map[e]
            local_map[e, -1, :, :] = 1e-5
            p_input['sem_map_pred'] = local_map[e, 4:, :, :
                                                ].argmax(0).cpu().numpy()

    obs, _, done, infos = envs.plan_act_and_preprocess(planner_inputs)
    # print(obs)
    # image = obs[e]['image']
    # plt.imshow(image)
    # plt.title(f"Scene {e} Image")
    # plt.show()

    # actions = torch.zeros(num_scenes, 2).to(device)
    # actions[:, 1] = 4
    #
    # rotation_increment = np.pi / 5
    #
    # current_angles = np.zeros(num_scenes)
    #
    # for step in range(10):
    #     print(actions)
    #     # print("actions: ", actions.shape)
    #     cpu_actions = nn.Sigmoid()(actions).cpu().numpy()
    #     print(cpu_actions)
    #
    #     # Update the current angles
    #     current_angles += rotation_increment
    #
    #     # Calculate new global goals based on the current angles
    #     global_goals = [
    #         [int(local_w / 2 + (local_w / 2) * np.cos(angle)), int(local_h / 2 + (local_h / 2) * np.sin(angle))]
    #         for angle in current_angles]
    #     global_goals = [[min(x, int(local_w - 1)), min(y, int(local_h - 1))]
    #                     for x, y in global_goals]
    #
    #     goal_maps = [np.zeros((local_w, local_h)) for _ in range(num_scenes)]
    #
    #     for e in range(num_scenes):
    #         goal_maps[e][global_goals[e][0], global_goals[e][1]] = 1
    #
    #     planner_inputs = [{} for e in range(num_scenes)]
    #     for e, p_input in enumerate(planner_inputs):
    #         p_input['map_pred'] = local_map[e, 0, :, :].cpu().numpy()
    #         p_input['exp_pred'] = local_map[e, 1, :, :].cpu().numpy()
    #         p_input['pose_pred'] = planner_pose_inputs[e]
    #         p_input['goal'] = goal_maps[e]  # global_goals[e]
    #         p_input['map_target'] = target_point_map[e]  # global_goals[e]
    #         p_input['new_goal'] = 1
    #         p_input['found_goal'] = 0
    #         p_input['wait'] = wait_env[e] or finished[e]
    #         if args.visualize or args.print_images:
    #             p_input['map_edge'] = target_edge_map[e]
    #             local_map[e, -1, :, :] = 1e-5
    #             p_input['sem_map_pred'] = local_map[e, 4:, :, :].argmax(0).cpu().numpy()
    #
    #     obs, _, done, infos = envs.plan_act_and_preprocess(planner_inputs)

    start = time.time()
    episode_step=[1 for _ in range(num_scenes)]
    episode=[1 for _ in range(num_scenes)]
    turn_around=[0 for _ in range(num_scenes)]
    turn_around_step= [0 for _ in range(num_scenes)]
    turnover_logs = [[] for _ in range(num_scenes)]
    g_reward = 0
    gpt4_result_x = [None for _ in range(num_scenes)]
    gpt4_result_y = [None for _ in range(num_scenes)]
    global_gpt4_result_x = [None for _ in range(num_scenes)]
    global_gpt4_result_y = [None for _ in range(num_scenes)]
    seen_edges_list = [set() for _ in range(num_scenes)]
    seen_edges = seen_edges_list[e]
    arrive_subgoal=[0 for _ in range(num_scenes)]
    current_pose=[(0,0) for _ in range(num_scenes)]
    current_angel=[0 for _ in range(num_scenes)]

    seen_points_list = [set() for _ in range(num_scenes)]
    seen_points = seen_points_list[e]

    torch.set_grad_enabled(False)
    spl_per_category = defaultdict(list)
    success_per_category = defaultdict(list)

    for step in range(args.num_training_frames // args.num_processes + 1):
        if finished.sum() == args.num_processes:
            break

        g_step = (step // args.num_local_steps) % args.num_global_steps
        l_step = step % args.num_local_steps

        # ------------------------------------------------------------------
        # Reinitialize variables when episode ends
        l_masks = torch.FloatTensor([0 if x else 1
                                     for x in done]).to(device)
        g_masks *= l_masks

        for e, x in enumerate(done):
            if x:
                spl = infos[e]['spl']
                success = infos[e]['success']
                dist = infos[e]['distance_to_goal']
                spl_per_category[infos[e]['goal_name']].append(spl)
                success_per_category[infos[e]['goal_name']].append(success)
                episode_step[e]=0
                turn_around_step[e]=0
                turnover_logs[e]=[]
                episode[e] += 1
                if args.eval:
                    episode_success[e].append(success)
                    episode_spl[e].append(spl)
                    episode_dist[e].append(dist)
                    if len(episode_success[e]) == num_episodes:
                        finished[e] = 1

                wait_env[e] = 1.
                init_map_and_pose_for_env(e)
        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # Semantic Mapping Module
        poses = torch.from_numpy(np.asarray(
            [infos[env_idx]['sensor_pose'] for env_idx
             in range(num_scenes)])
        ).float().to(device)

        eve_angle = np.asarray(
            [infos[env_idx]['eve_angle'] for env_idx
             in range(num_scenes)])


        increase_local_map, local_map, local_map_stair, local_pose = \
            sem_map_module(obs, poses, local_map, local_pose, eve_angle)

        locs = local_pose.cpu().numpy()
        planner_pose_inputs[:, :3] = locs + origins
        local_map[:, 2, :, :].fill_(0.)  # Resetting current location channel
        for e in range(num_scenes):
            locs = local_pose.cpu().numpy()
            current_angel[e] = locs[e, 2]
            print("locs:", locs)
            r, c = locs[e, 1], locs[e, 0]
            loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                            int(c * 100.0 / args.map_resolution)]
            local_map[e, 2:4, loc_r - 2:loc_r + 3, loc_c - 2:loc_c + 3] = 1.
            current_pose[e] = (loc_r, loc_c)
            print(loc_r,loc_c)
            # work for stairs in val
            # ------------------------------------------------------------------
            if args.eval:
            # # clear the obstacle during the stairs
                if loc_r > local_w: loc_r = local_w-1
                if loc_c > local_h: loc_c = local_h-1
                if infos[e]['clear_flag'] or local_map[e, 18, loc_r, loc_c] > 0.5:
                    stair_flag[e] = 1

                if stair_flag[e]:
                    # must > 0
                    if torch.any(local_map[e, 18, :, :] > 0.5):
                        local_map[e, 0, :, :] = local_map_stair[e, 0, :, :]
                    local_map[e, 0, :, :] = local_map_stair[e, 0, :, :]
            # ------------------------------------------------------------------


        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # Global Policy
        for e in range(num_scenes):
            # if (l_step == args.num_local_steps - 1 and turn_around_step[e]>11) or (arrive_subgoal[e]==1 and turn_around_step[e]>11):
            if turn_around_step[e] == args.num_local_steps - 1 or len(turnover_logs[e])>11:
            # if len(turnover_logs[e]) > 11:
                arrive_subgoal[e]=0
                # For every global step, update the full and local maps
                step_masks[e]+=1

                if wait_env[e] == 1:  # New episode
                    wait_env[e] = 0.


                full_map[e, :, lmb[e, 0]:lmb[e, 1], lmb[e, 2]:lmb[e, 3]] = \
                    local_map[e]
                full_pose[e] = local_pose[e] + \
                    torch.from_numpy(origins[e]).to(device).float()

                locs = full_pose[e].cpu().numpy()
                r, c = locs[1], locs[0]
                loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                                int(c * 100.0 / args.map_resolution)]

                lmb[e] = get_local_map_boundaries((loc_r, loc_c),
                                                (local_w, local_h),
                                                (full_w, full_h))

                planner_pose_inputs[e, 3:] = lmb[e]
                origins[e] = [lmb[e][2] * args.map_resolution / 100.0,
                            lmb[e][0] * args.map_resolution / 100.0, 0.]

                local_map[e] = full_map[e, :,
                                        lmb[e, 0]:lmb[e, 1],
                                        lmb[e, 2]:lmb[e, 3]]
                local_pose[e] = full_pose[e] - \
                    torch.from_numpy(origins[e]).to(device).float()

                print("full pose:",full_pose)
                print("local pose:", local_pose)

                if infos[e]['clear_flag']:
                    clear_flag[e] = 1

                if clear_flag[e]:
                    local_map[e].fill_(0.)
                    clear_flag[e] = 0

                # ------------------------------------------------------------------

                ### select the frontier edge
                # ------------------------------------------------------------------
                # Edge Update

                    ############################ choose global goal map #############################
                    # choose global goal map
                _local_ob_map = local_map[e][0].cpu().numpy()
                local_ob_map[e] = cv2.dilate(_local_ob_map, kernel)

                show_ex = cv2.inRange(local_map[e][1].cpu().numpy(),0.1,1)

                kernel = np.ones((5, 5), dtype=np.uint8)
                free_map = cv2.morphologyEx(show_ex, cv2.MORPH_CLOSE, kernel)

                contours,_=cv2.findContours(free_map, cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
                if len(contours)>0:
                    contour = max(contours, key = cv2.contourArea)
                    cv2.drawContours(local_ex_map[e],contour,-1,1,1)

                # clear the boundary
                local_ex_map[e, 0:2, 0:local_w]=0.0
                local_ex_map[e, local_w-2:local_w, 0:local_w-1]=0.0
                local_ex_map[e, 0:local_w, 0:2]=0.0
                local_ex_map[e, 0:local_w, local_w-2:local_w]=0.0

                target_edge = np.zeros((local_w, local_h))
                target_edge = local_ex_map[e]-local_ob_map[e]

                target_edge[target_edge>0.8]=1.0
                target_edge[target_edge!=1.0]=0.0

                local_pose_map = [local_pose[e][1]*100/args.map_resolution, local_pose[e][0]*100/args.map_resolution]
                target_edge_map[e], target_point_map[e], Goal_score = remove_small_points(_local_ob_map, target_edge, 2, local_pose_map)
                # print("target_point_map[e]:", np.where(target_point_map[e] != 0))

                # seen_edges = np.zeros_like(target_edge_map[e], dtype=bool)
                seen_edges_list = [set() for _ in range(num_scenes)]
                seen_edges = seen_edges_list[e]
                seen_points_list = [set() for _ in range(num_scenes)]
                seen_points = seen_points_list[e]
                # print("target_point_map[e]:", np.where(local_map > 0))
                #
                # plt.imshow(_local_ob_map, cmap='gray')
                # plt.title("_local_ob_map")
                # plt.gca().invert_yaxis()
                # plt.show()
                # # print("target_point_map[e]:", np.where(local_map > 0))
                # plt.imshow(local_ob_map[e], cmap='gray')
                # plt.title("local_ob_map")
                # plt.gca().invert_yaxis()
                # plt.show()
                # # 可视化 target_point_map[e]
                # plt.imshow(local_ex_map[e], cmap='gray')
                # plt.title("local_ex_map[e]")
                # plt.gca().invert_yaxis()
                # plt.show()
                try:
                    if len(turnover_logs[e]) > 0:
                        cname = infos[e]['goal_name']
                        result = get_gpt4(cname, turnover_logs[e], episode[e], e)
                        if result:
                            coordinates = result['coordinates']
                            angle=int(float(result['angle']))
                            gpt4_result_x[e], gpt4_result_y[e] = int(coordinates[0]), int(coordinates[1])
                            print("Updated gpt4_result_x[e], gpt4_result_y[e]:", gpt4_result_x[e], gpt4_result_y[e])
                            gpt4_result_x[e], gpt4_result_y[e] = reward_function(current_pose[e], angle, local_ex_map[e],local_ob_map[e],target_point_map[e], gpt4_result_x[e], gpt4_result_y[e])
                            print("Adjusted gpt4_result_x[e], gpt4_result_y[e]:", gpt4_result_x[e], gpt4_result_y[e])
                            global_gpt4_result_x[e] = gpt4_result_x[e] + origins[e][0] * 100 / args.map_resolution
                            global_gpt4_result_y[e] = gpt4_result_y[e] + origins[e][1] * 100 / args.map_resolution

                    print(f"turnover_logs",turnover_logs[e])
                    turnover_logs[e] = []
                    gpt4_result_x[e] = int(global_gpt4_result_x[e] - origins[e][0] * 100 / args.map_resolution)
                    gpt4_result_y[e] = int(global_gpt4_result_y[e] - origins[e][1] * 100 / args.map_resolution)
                except Exception as error:
                    print(f"Exist error: {error}")

                local_ob_map[e]=np.zeros((local_w,
                        local_h))
                local_ex_map[e]=np.zeros((local_w,
                        local_h))

                # ------------------------------------------------------------------

                ##### LLM frontier score
                # ------------------------------------------------------------------
                # cn = infos[e]['goal_cat_id'] + 4
                # frontier_score_list[e] = []
                # tpm = len(list(set(target_point_map[e].ravel()))) -1
                #
                # for lay in range(tpm):
                #     f_pos = np.argwhere(target_point_map[e] == lay+1)
                #     fmb = get_frontier_boundaries((f_pos[0][0], f_pos[0][1]),
                #                                     (local_w/6, local_h/6),
                #                                     (local_w, local_h))
                #     objs_list = []
                #     for se_cn in range(args.num_sem_categories-1):
                #         if local_map[e][se_cn+4, fmb[0]:fmb[1], fmb[2]:fmb[3]].sum() != 0.:
                #             objs_list.append(hm3d_category[se_cn])
                #
                #     if len(objs_list)>0 and found_goal[e] == 0:
                #         ref_dist = F.softmax(construct_dist(objs_list,cname),
                #                             dim=0).to(device)
                #         new_dist = ref_dist
                #         print(new_dist)
                #
                #         # for obj in objs_list:
                #         #     if obj in category_to_id:
                #         #         new_dist[category_to_id.index(obj)] = 0.0001
                #
                #         # ref = torch.argmax(new_dist)
                #         # frontier_score_list[e].append(new_dist)
                #         frontier_score_list[e].append(new_dist[category_to_id.index(cname)])
                #     else:
                #         frontier_score_list[e].append(Goal_score[lay]/max(Goal_score) * 0.1 + 0.1)
                # print(frontier_score_list[e])


                # ------------------------------------------------------------------

                # ------------------------------------------------------------------


        ##### select randomly point
        # ------------------------------------------------------------------
                actions = torch.randn(num_scenes, 2)*6
                cpu_actions = nn.Sigmoid()(actions).numpy()
                global_goals = [[int(action[0] * local_w),
                                    int(action[1] * local_h)]
                                for action in cpu_actions]
                global_goals = [[min(x, int(local_w - 1)),
                                    min(y, int(local_h - 1))]
                                for x, y in global_goals]

                g_masks = torch.ones(num_scenes).float().to(device)

        # --------------------------------------------------------------------


        # ------------------------------------------------------------------
        # Update long-term goal if target object is found
        found_goal = [0 for _ in range(num_scenes)]

        local_goal_maps = [np.zeros((local_w, local_h)) for _ in range(num_scenes)]



        for e in range(num_scenes):

            # ------------------------------------------------------------------
            ##### select frontier point
            # ------------------------------------------------------------------
            # global_item = 0
            # if len(frontier_score_list[e]) > 0:
            #     if max(frontier_score_list[e]) > 0.3:
            #         global_item = frontier_score_list[e].index(max(frontier_score_list[e]))
            #
            #     elif max(frontier_score_list[e]) > 0.1:
            #         for f_score in frontier_score_list[e]:
            #             if f_score > 0.1:
            #                 break
            #             else:
            #                 global_item += 1
            #     else:
            #         global_item = 0
            #     #------------------------------------------------------------------
            #
            #     ###### Get llm frontier reward
            #     # ------------------------------------------------------------------
            #     if max(frontier_score_list[e]) > 0.1:
            #         if args.task_config == "tasks/objectnav_gibson.yaml":
            #             g_reward = infos[e]['g_reward']
            #             g_process_rewards += g_reward
            #         g_sum_rewards += 1
            #         # print("get llm result!")

            if gpt4_result_x[e] is not None and gpt4_result_y[e] is not None:
                local_goal_maps[e][min(gpt4_result_y[e],local_w-1), min(gpt4_result_x[e],local_h-1)] = 1
                print("gpt4_result_x[e], gpt4_result_y[e]:",gpt4_result_x[e], gpt4_result_y[e])

            # elif np.any(target_point_map[e] == global_item+1):
            #     local_goal_maps[e][target_point_map[e] == global_item+1] = 1
            #     print("target_point_map[e]:", np.where(target_point_map[e] == global_item + 1))
            #     # print("Find the edge")
            #     g_sum_global += 1
            else:
                local_goal_maps[e][global_goals[e][0], global_goals[e][1]] = 1

                # print("Don't Find the edge")


            cn = infos[e]['goal_cat_id'] + 4
            if local_map[e, cn, :, :].sum() != 0.:
                print("Find the target")
                cat_semantic_map = local_map[e, cn, :, :].cpu().numpy()
                cat_semantic_scores = cat_semantic_map
                cat_semantic_scores[cat_semantic_scores > 0] = 1.
                if cn == 9:
                    cat_semantic_scores = cv2.dilate(cat_semantic_scores, tv_kernel)
                local_goal_maps[e] = find_big_connect(cat_semantic_scores)
                found_goal[e] = 1

            if step > args.num_local_steps - 1:
                current_pose[e] = (loc_r, loc_c)
                print("current pose:",current_pose)
                # turn_around[e] = is_path_clear_to_any_target(current_pose[e], target_edge_map[e],
                #                                           local_map[e][0].cpu().numpy(), seen_edges)
                turn_around[e]=is_path_clear_to_any_target_point(current_pose[e], target_point_map[e],
                                             local_map[e][0].cpu().numpy(), seen_points)
                if (len(turnover_logs[e]) == 0 and turn_around_step[e]>20):
                    if turn_around_step[e]>30:
                        turn_around_step[e] = 0
                elif euclidean_distance(loc_r, loc_c, gpt4_result_x[e], gpt4_result_y[e]) < 10:
                    arrive_subgoal[e] = 1
                    turn_around_step[e] = 0

                print("is there any other point can be watched:",turn_around[e])
        # plt.imshow(target_point_map[e], cmap='gray')
        # plt.title("target_point_map[e]")
        # plt.show()
        #
        # # 可视化 target_point_map[e]
        # plt.imshow(local_goal_maps[e], cmap='gray')
        # plt.title("local_goal_maps[e]")
        # plt.show()

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # Take action and get next observation
        print("episode_step:", episode_step[e])
        print("turn_around_step",turn_around_step[e])
        # target_edge_map[e][target_edge_map[e] > 0] = 1
        planner_inputs = [{} for e in range(num_scenes)]
        for e, p_input in enumerate(planner_inputs):
            # planner_pose_inputs[e, 3:] = [0, local_w, 0, local_h]
            p_input['map_pred'] = local_map[e, 0, :, :].cpu().numpy()
            p_input['exp_pred'] = local_map[e, 1, :, :].cpu().numpy()
            p_input['pose_pred'] = planner_pose_inputs[e]
            p_input['goal'] = local_goal_maps[e]  # global_goals[e]
            p_input['map_target'] = target_point_map[e]  # global_goals[e]
            p_input['new_goal'] = l_step == args.num_local_steps - 1
            p_input['found_goal'] = found_goal[e]
            p_input['wait'] = wait_env[e] or finished[e]
            # if episode_step >11 and turn_around_step<12:
            if turn_around_step[e] < 12 and found_goal[e]==0 and episode_step[e]>0:
                p_input['action'] = 3
                turnover_logs[e].append({
                    'position': current_pose[e],
                    'angle': current_angel[e],
                    'step': episode_step[e]
                })
                print("turn around!!!")
            if args.visualize or args.print_images:
                p_input['map_edge'] = target_edge_map[e]
                local_map[e, -1, :, :] = 1e-5
                p_input['sem_map_pred'] = local_map[e, 4:, :,
                                                :].argmax(0).cpu().numpy()

        obs, fail_case, done, infos = envs.plan_act_and_preprocess(planner_inputs)
        print(infos)

        for e in range(num_scenes):
            turn_around_step[e] += 1
            episode_step[e] = int(infos[e]['time'])
            if episode_step[e]==1:
                turn_around_step[e]=1
        # ------------------------------------------------------------------

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------

        if step % args.log_interval == 0:
            end = time.time()
            time_elapsed = time.gmtime(end - start)
            log = " ".join([
                "Time: {0:0=2d}d".format(time_elapsed.tm_mday - 1),
                "{},".format(time.strftime("%Hh %Mm %Ss", time_elapsed)),
                "num timesteps {},".format(step * num_scenes),
                "FPS {},".format(int(step * num_scenes / (end - start)))
            ])

            log += "\n\tLLM Rewards: " + str(g_process_rewards /g_sum_rewards)
            log += "\n\tLLM use rate: " + str(g_sum_rewards /g_sum_global)

            if args.eval:
                total_success = []
                total_spl = []
                total_dist = []
                for e in range(args.num_processes):
                    for acc in episode_success[e]:
                        total_success.append(acc)
                    for dist in episode_dist[e]:
                        total_dist.append(dist)
                    for spl in episode_spl[e]:
                        total_spl.append(spl)

                if len(total_spl) > 0:
                    log += " ObjectNav succ/spl/dtg:"
                    log += " {:.3f}/{:.3f}/{:.3f}({:.0f}),".format(
                        np.mean(total_success),
                        np.mean(total_spl),
                        np.mean(total_dist),
                        len(total_spl))

                total_collision = []
                total_exploration = []
                total_detection = []
                total_success = []
                for e in range(args.num_processes):
                    total_collision.append(fail_case[e]['collision'])
                    total_exploration.append(fail_case[e]['exploration'])
                    total_detection.append(fail_case[e]['detection'])
                    total_success.append(fail_case[e]['success'])

                if len(total_spl) > 0:
                    log += " Fail Case: collision/exploration/detection/success:"
                    log += " {:.0f}/{:.0f}/{:.0f}/{:.0f}({:.0f}),".format(
                        np.sum(total_collision),
                        np.sum(total_exploration),
                        np.sum(total_detection),
                        np.sum(total_success),
                        len(total_spl))


            print(log)
            logging.info(log)
        # ------------------------------------------------------------------


    # Print and save model performance numbers during evaluation
    if args.eval:
        print("Dumping eval details...")

        log += "\n\tLLM Rewards: " + str(g_process_rewards /g_sum_rewards)
        log += "\n\tLLM use rate: " + str(g_sum_rewards /g_sum_global)


        total_success = []
        total_spl = []
        total_dist = []
        for e in range(args.num_processes):
            for acc in episode_success[e]:
                total_success.append(acc)
            for dist in episode_dist[e]:
                total_dist.append(dist)
            for spl in episode_spl[e]:
                total_spl.append(spl)

        if len(total_spl) > 0:
            log = "Final ObjectNav succ/spl/dtg:"
            log += " {:.3f}/{:.3f}/{:.3f}({:.0f}),".format(
                np.mean(total_success),
                np.mean(total_spl),
                np.mean(total_dist),
                len(total_spl))

        print(log)
        logging.info(log)

        # Save the spl per category
        log = "Success | SPL per category\n"
        for key in success_per_category:
            log += "{}: {} | {}\n".format(key,
                                          sum(success_per_category[key]) /
                                          len(success_per_category[key]),
                                          sum(spl_per_category[key]) /
                                          len(spl_per_category[key]))

        print(log)
        logging.info(log)

        with open('{}/{}_spl_per_cat_pred_thr.json'.format(
                dump_dir, args.split), 'w') as f:
            json.dump(spl_per_category, f)

        with open('{}/{}_success_per_cat_pred_thr.json'.format(
                dump_dir, args.split), 'w') as f:
            json.dump(success_per_category, f)



if __name__ == "__main__":
    main()
