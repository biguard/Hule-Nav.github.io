import numpy as np
import matplotlib.pyplot as plt
import torch
import numpy as np


import numpy as np

def select_longterm_goal(local_value_map, target_point_map):
    """
    Selects the long-term goal based on the target_point_map and local_value_map.

    Args:
        local_value_map (torch.Tensor): Local value map with shape (3, local_w, local_h).
        target_point_map (np.ndarray): Target point map with shape (local_w, local_h).

    Returns:
        tuple: Coordinates (x, y) of the long-term goal.
    """
    current_position = (240, 240)

    target_indices = np.argwhere(target_point_map > 0)

    max_value = -np.inf
    longterm_goal = None

    if len(target_indices) > 0:
        distances = [np.sqrt((idx[1] - current_position[0]) ** 2 + (idx[0] - current_position[1]) ** 2) for idx in target_indices]
        min_distance = min(distances)
        max_distance = max(distances)
        distance_range = max_distance - min_distance if max_distance != min_distance else 1.0

        for target_idx in target_indices:
            x, y = target_idx[1], target_idx[0]

            local_max_value_0 = -np.inf
            for dx in range(-10, 10):
                for dy in range(-10, 10):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < local_value_map.shape[2] and 0 <= ny < local_value_map.shape[1]:
                        local_max_value_0 = max(local_max_value_0, local_value_map[0, ny, nx].item())

            value_1 = local_value_map[1, y, x].item()
            value_2 = local_value_map[2, y, x].item()

            distance = np.sqrt((x - current_position[0]) ** 2 + (y - current_position[1]) ** 2)
            normalized_distance = (distance - min_distance) / distance_range

            sum_value = local_max_value_0 + 0.5 * value_1 + 0.0 * value_2 - 0.2 * normalized_distance


            print(x, y, local_max_value_0, value_1, value_2, normalized_distance, sum_value)

            if sum_value > max_value:
                max_value = sum_value
                longterm_goal = (x, y)

    if longterm_goal is None:
        max_value = -np.inf
        nonzero_indices = np.argwhere(local_value_map[0] > 0)

        for idx in nonzero_indices:
            y, x = idx[0], idx[1]

            local_max_value_0 = local_value_map[0, y, x].item()
            value_1 = local_value_map[1, y, x].item()
            value_2 = local_value_map[2, y, x].item()

            distance = np.sqrt((x - current_position[0]) ** 2 + (y - current_position[1]) ** 2)
            normalized_distance = (distance - min_distance) / distance_range

            sum_value = local_max_value_0 + 0.5 * value_1 + 0.3 * value_2 - 0.1 * normalized_distance

            if sum_value > max_value:
                max_value = sum_value
                longterm_goal = (x, y)

        print(f"Max value: {max_value}, Long-term goal: {longterm_goal}")

    return longterm_goal



def calculate_trajectory_memory_map(local_map, local_value_map):
    """
    Calculate and render values to local_value_map based on trajectory points in local_map.

    Parameters:
    local_map (np.ndarray): The local map with trajectory points.
    local_value_map (np.ndarray): The map where values will be rendered.
    r (float): The radius within which points are considered.
    lambda_val (float): The lambda value for the neighborhood size.

    Returns:
    None: This function modifies local_value_map in place.
    """
    r=30
    lambda_val = 10.0
    trajectory_points = np.argwhere(local_map > 0)

    for p in trajectory_points:
        p_x, p_y = p
        for x in range(max(0, p_x - r), min(local_value_map.shape[0], p_x + r + 1)):
            for y in range(max(0, p_y - r), min(local_value_map.shape[1], p_y + r + 1)):
                d_t = np.linalg.norm(np.array([p_x, p_y]) - np.array([x, y]))
                if d_t <= r:
                    neighborhood = trajectory_points[
                        np.linalg.norm(trajectory_points - np.array([x, y]), axis=1) <= r]
                    N_p_r = len(neighborhood)
                    S_t = (1 - d_t / r) * (N_p_r / (lambda_val + N_p_r))
                    local_value_map[x, y] = max(local_value_map[x, y], S_t)

    # Clip the values to be within [0, 1]
    np.clip(local_value_map, 0, 1, out=local_value_map)
    local_value_map = -local_value_map

    return local_value_map


def calculate_trajectory_memory_map(local_map, local_value_map, target_point_map):
    """
    Calculate and render values to local_value_map based on target points in target_point_map
    and their proximity to trajectory points in local_map.

    Parameters:
    local_map (np.ndarray): The local map with trajectory points.
    local_value_map (np.ndarray): The map where values will be rendered.
    target_point_map (np.ndarray): The map containing target points to calculate values for.
    r (float): The radius within which points are considered.
    lambda_val (float): The lambda value for the neighborhood size.

    Returns:
    np.ndarray: The modified local_value_map with calculated values.
    """
    r = 30
    lambda_val = 10.0
    trajectory_points = np.argwhere(local_map > 0)
    target_positions = np.argwhere(target_point_map > 0)

    for pos in target_positions:
        x, y = pos[0], pos[1]
        min_distance = float('inf')
        closest_trajectory_point = None

        for p in trajectory_points:
            p_x, p_y = p
            d_t = np.linalg.norm(np.array([p_x, p_y]) - np.array([x, y]))
            if d_t < min_distance:
                min_distance = d_t
                closest_trajectory_point = (p_x, p_y)

        if min_distance <= r and closest_trajectory_point is not None:
            p_x, p_y = closest_trajectory_point
            neighborhood = trajectory_points[
                np.linalg.norm(trajectory_points - np.array([x, y]), axis=1) <= r]
            # N_p_r = len(neighborhood)
            N_p_r = np.sum([local_map[p[0], p[1]] for p in neighborhood])
            S_t = (1 - min_distance / r) * (N_p_r / (lambda_val + N_p_r))
            local_value_map[x, y] = max(local_value_map[x, y], S_t)

    print(np.argwhere(local_value_map))
    np.clip(local_value_map, 0, 1, out=local_value_map)
    local_value_map = -local_value_map

    return local_value_map


def calculate_object_radiation_map(local_map, local_value_map, object_value_list, hm3d_category):
    r = 30

    temp_map = np.zeros_like(local_value_map)
    count_map = np.zeros_like(local_value_map)

    for i, category in enumerate(hm3d_category):
        if category in object_value_list:
            object_semantic_map = local_map[i + 4]
            object_value = object_value_list[category]

            object_positions = np.argwhere(object_semantic_map > 0)

            if object_positions.size > 0:
                for x in range(local_map.shape[1]):
                    for y in range(local_map.shape[2]):
                        distances = np.sqrt((object_positions[:, 0] - x) ** 2 + (object_positions[:, 1] - y) ** 2)
                        min_distance = np.min(distances)

                        if min_distance <= r:
                            S_t = 1 - min_distance / r
                            temp_map[x, y] += object_value * S_t
                            count_map[x, y] += 1

    non_zero_indices = np.where(count_map > 0)
    local_value_map[non_zero_indices] = temp_map[non_zero_indices] / count_map[non_zero_indices]

    return local_value_map

def calculate_object_radiation_map(local_map, local_value_map, target_point_map, object_value_list, hm3d_category):
    """
    Calculate and render values to local_value_map based on target points in target_point_map
    and the object positions in local_map.

    Parameters:
    local_map (np.ndarray): The local map with semantic object points.
    local_value_map (np.ndarray): The map where values will be rendered.
    target_point_map (np.ndarray): The map containing target points to calculate radiation.
    object_value_list (dict): Dictionary mapping object categories to their associated values.
    hm3d_category (list): List of categories present in the environment.

    Returns:
    local_value_map (np.ndarray): The updated map with calculated radiation values.
    """

    r = 50  # Radiation radius

    for i, category in enumerate(hm3d_category):
        if category in object_value_list:
            object_semantic_map = local_map[i + 4]  # Get the semantic map for the current category
            object_value = object_value_list[category]  # Get the value associated with this category

            object_positions = np.argwhere(object_semantic_map > 0)  # Find positions of the objects in the map

            if object_positions.size > 0:
                # Only compute for positions in the target_point_map
                target_positions = np.argwhere(target_point_map > 0)

                for pos in target_positions:
                    x, y = pos[0], pos[1]

                    # Compute the minimum distance from the current target position to any object position
                    distances = np.array([euclidean_distance(x, y, obj_x, obj_y) for obj_x, obj_y in object_positions])
                    min_distance = np.min(distances)

                    if min_distance <= r:
                        # Calculate the radiation effect based on the distance
                        S_t = 1 - min_distance / r
                        if abs(object_value * S_t) > abs(local_value_map[x, y]):
                            local_value_map[x, y] = object_value * S_t

    return local_value_map

def euclidean_distance(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def is_within_bounds(x, y, map_shape):
    return 0 <= x < map_shape[1] and 0 <= y < map_shape[0]


def angle_between_points(p1, p2):
    angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    return angle if angle >= 0 else angle + 360


def find_nearest_point_in_direction(x, y, angle, local_map):
    points = np.argwhere(local_map == 1)
    nearest_point = (x, y)
    min_distance = float('inf')

    for point in points:
        px, py = point[1], point[0]
        point_angle = angle_between_points((x, y), (px, py))
        angle_diff = min(abs(point_angle - angle), 360 - abs(point_angle - angle))

        # Check if the point is within ±10 degrees of the desired angle
        if angle_diff <= 10:
            distance = euclidean_distance(x, y, px, py)
            if distance < min_distance:
                min_distance = distance
                nearest_point = (px, py)

    return nearest_point

def find_farthest_point_in_direction(x, y, angle, local_map):
    points = np.argwhere(local_map == 1)
    farthest_point = (x, y)
    max_distance = 0

    for point in points:
        px, py = point[1], point[0]
        point_angle = angle_between_points((x, y), (px, py))
        angle_diff = min(abs(point_angle - angle), 360 - abs(point_angle - angle))

        # Check if the point is within ±10 degrees of the desired angle
        if angle_diff <= 2:
            distance = euclidean_distance(x, y, px, py)
            if distance > max_distance:
                max_distance = distance
                farthest_point = (px, py)

    return farthest_point

def find_nearest_point(x, y, angle, local_map, local_ob_map):
    min_distance = float('inf')
    nearest_point = (x, y)
    angle_radians = np.deg2rad(angle)
    dx = np.cos(angle_radians)
    dy = np.sin(angle_radians)

    for dist in range(5, min(local_map.shape)):
        nx = int(x + dx * dist)
        ny = int(y + dy * dist)
        if is_within_bounds(nx, ny, local_map.shape) and local_map[ny, nx] == 1:
            distance = euclidean_distance(x, y, nx, ny)
            if distance < min_distance and local_ob_map[ny, nx] == 0:
                min_distance = distance
                nearest_point = (nx, ny)
            break
    return nearest_point


def is_area_safe(x, y, angle, local_ob_map):
    """
    Checks if the point (x, y) and the 5-cell path back from it in the given angle direction are free of obstacles.
    """
    angle_radians = np.deg2rad(angle)
    dx = -np.cos(angle_radians)
    dy = -np.sin(angle_radians)

    for dist in range(2):  # Check the 5-cell path back
        nx = int(x + dx * dist)
        ny = int(y + dy * dist)
        if is_within_bounds(nx, ny, local_ob_map.shape) and local_ob_map[ny, nx] != 0:
            return False
    return True


def retreat_to_safe_point(x, y, angle, local_ob_map):
    angle_radians = np.deg2rad(angle)
    dx = -np.cos(angle_radians)
    dy = -np.sin(angle_radians)
    safe_point = (x, y)

    for dist in range(1, min(local_ob_map.shape)):
        nx = int(x + dx * dist)
        ny = int(y + dy * dist)
        if is_within_bounds(nx, ny, local_ob_map.shape) and is_area_safe(nx, ny, angle, local_ob_map):
            safe_point = (nx, ny)
            break
    return safe_point

def expand_point(current_x, current_y, current_angle, min_distance):
    angle_radians = np.deg2rad(current_angle)
    dx = np.cos(angle_radians)
    dy = np.sin(angle_radians)
    nx = int(current_x + dx * min_distance)
    ny = int(current_y + dy * min_distance)
    return nx, ny

def reward_function(current_pose, current_angle, local_map, local_ob_map, target_point_map, gpt4_result_x, gpt4_result_y):
    current_x, current_y = current_pose
    if gpt4_result_x is None:
        gpt4_result_x=current_x
    if gpt4_result_y is None:
        gpt4_result_y=current_y
    # Check for close points in target_point_map
    target_points = np.argwhere(target_point_map > 0)
    for point in target_points:
        if euclidean_distance(point[1], point[0], gpt4_result_x, gpt4_result_y) <= 10:
            return point[1], point[0]  # Return the coordinates in (x, y) format

    # If no close points, adjust gpt4_result_x and gpt4_result_y
    gpt4_angle = angle_between_points(current_pose, (gpt4_result_x, gpt4_result_y))

    print(f"Current pose: {current_pose}, GPT-4 result: ({gpt4_result_x}, {gpt4_result_y}), GPT-4 angle: {gpt4_angle}, Current angle: {current_angle}")

    # Convert angles to the range of 0 to 360
    if gpt4_angle < 0:
        gpt4_angle += 360
    if current_angle < 0:
        current_angle += 360

    # Check if gpt4_result is roughly in the direction of current_angle
    if abs(gpt4_angle - current_angle) <= 30 or abs(gpt4_angle - current_angle) >= 330:  # Allow a deviation of 30 degrees
        # nearest_x, nearest_y = find_nearest_point(gpt4_result_x, gpt4_result_y, current_angle, local_map, local_ob_map)
        nearest_x, nearest_y = find_farthest_point_in_direction(current_x, current_y, current_angle, local_map)
        print(f"Nearest point in direction: ({nearest_x}, {nearest_y})")
        if euclidean_distance(current_x, current_y, nearest_x, nearest_y) > euclidean_distance(current_x, current_y, gpt4_result_x, gpt4_result_y):
            nearest_x, nearest_y = gpt4_result_x, gpt4_result_y
    else:
        # Adjust the angle to match current_angle and find the nearest point in that direction
        nearest_x, nearest_y = find_farthest_point_in_direction(current_x, current_y, current_angle, local_map)
        print(f"Adjusted nearest point: ({nearest_x}, {nearest_y})")

    # Check if the found point is on an obstacle or its surrounding 2-cell area has obstacles
    if not is_area_safe(nearest_x, nearest_y, current_angle, local_ob_map):
        nearest_x, nearest_y = retreat_to_safe_point(nearest_x, nearest_y, current_angle, local_ob_map)
        print(f"Retreating to safe point: ({nearest_x}, {nearest_y})")

    # Check for close points in target_point_map again before returning
    closest_point = (nearest_x, nearest_y)
    # min_angle_diff = float('inf')
    # for point in target_points:
    #     point_angle = angle_between_points(current_pose, (point[1], point[0]))
    #     angle_diff = min(abs(point_angle - current_angle), 360 - abs(point_angle - current_angle))
    #     if angle_diff <= 30 and angle_diff < min_angle_diff:
    #         min_angle_diff = angle_diff
    #         closest_point = (point[1], point[0])
    max_distance = 0
    for point in target_points:
        point_angle = angle_between_points(current_pose, (point[1], point[0]))
        angle_diff = min(abs(point_angle - current_angle), 360 - abs(point_angle - current_angle))
        if angle_diff < 30:  # Allow a deviation of 30 degrees
            distance = euclidean_distance(current_x, current_y, point[1], point[0])
            if distance > max_distance:
                max_distance = distance
                closest_point = (point[1], point[0])

    if euclidean_distance(current_x, current_y, closest_point[0], closest_point[1]) < 20:
        closest_point = expand_point(closest_point[0], closest_point[1], current_angle, 40)
        print(f"Expanded point: ({closest_point[0]}, {closest_point[1]})")

    return closest_point[0], closest_point[1]

#
# # 示例调用
# current_pose = (480, 480)  # 中心位置

# current_angle = 30  # 方向
# local_map = np.zeros((960, 960))  # 初始化障碍地图
# local_ob_map = np.zeros((960, 960))  # 初始化局部障碍物地图
# # 设置障碍物和通道
# local_map[200:760, 200:760] = 1
# local_map[400:560, 400:560] = 0  # 这个区域是障碍物
# local_ob_map[400:560, 400:560] = 1  # 障碍物区域
# local_map[480, 480] = 1  # 确保当前位置在地图内部
#
# target_point_map = np.zeros((960, 960))  # 目标点地图
# target_point_map[300, 300] = 1  # 添加一个目标点示例
#
# gpt4_result_x = 500
# gpt4_result_y = 500
#
# result_x, result_y = reward_function(current_pose, current_angle, local_map, local_ob_map, target_point_map, gpt4_result_x, gpt4_result_y)
# print(f"Adjusted coordinates: ({result_x}, {result_y})")
