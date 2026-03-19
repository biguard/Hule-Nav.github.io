import os
import subprocess
import shutil

# 设置基本路径
base_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory'
main_script = os.path.join(base_dir, 'main_with_gpt40.py')
# main_script = os.path.join(base_dir, 'main_ablation.py')
output_dir = os.path.join(base_dir, 'tmp', 'dump', 'exp0', 'episodes')
log_dir = os.path.join(base_dir, 'logs10')

# 创建保存日志的目录
os.makedirs(log_dir, exist_ok=True)

# 循环遍历 val1 到 val20
for i in range(1, 21):
    split_name = f'val{i}'
    log_file = os.path.join(log_dir, f'{split_name}_output.log')

    # 构建命令
    cmd = [
        'python', main_script,
        '--split', split_name,
        '--eval', '1',
        '--auto_gpu_config', '1',
        '-n', '1',
        '--num_eval_episodes', '10',
        '--load', 'pretrained_models/llm_model.pt',
        '--use_gtsem', '0',
        '--num_local_steps', '30',
        '-v', '1',
        '--print_images', '1',
        '--total_num_scenes', '1',
        '--num_processes_per_gpu', '1',
        '--exp_name','exp0'
    ]

    # 运行命令并保存输出到日志文件
    with open(log_file, 'w') as log:
        process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode != 0:
            print(f"Error running {split_name}. Check {log_file} for details.")
            continue

    # 重命名输出目录
    thread_dir = os.path.join(output_dir, 'thread_0')
    new_thread_dir = os.path.join(output_dir, f'scene{i}')


# import os
# import re
#
# log_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/logs10'
# result_file = os.path.join(log_dir, 'final_results.txt')
#
# # 初始化列表来保存每个场景的结果
# results = []
#
# # 循环遍历 val1 到 val19 的日志文件
# for i in range(1, 21):
#     log_file = os.path.join(log_dir, f'val{i}_output.log')
#
#     # 提取并保存 Final ObjectNav 结果
#     with open(log_file, 'r') as log:
#         for line in log:
#             if 'Final ObjectNav succ/spl/dtg:' in line:
#                 match = re.search(r'Final ObjectNav succ/spl/dtg:\s+([\d.]+)/([\d.]+)/([\d.]+)', line)
#                 if match:
#                     succ, spl, dtg = map(float, match.groups())
#                     # 添加 (i, succ, spl, dtg) 到 results 列表
#                     results.append((i, succ, spl, dtg))
#                     break  # 假设每个文件只含有一个目标结果，找到后就退出
#
# # 将结果写入最终结果文件并计算均值
# if results:
#     with open(result_file, 'w') as result_log:
#         result_log.write("Scene\tSucc\tSPL\tDTG\n")
#         total_succ, total_spl, total_dtg = 0.0, 0.0, 0.0
#         for scene_num, succ, spl, dtg in results:
#             result_log.write(f"{scene_num}\t{succ:.3f}\t{spl:.3f}\t{dtg:.3f}\n")
#             total_succ += succ
#             total_spl += spl
#             total_dtg += dtg
#
#         # 计算平均值
#         num_results = len(results)
#         avg_succ = total_succ / num_results
#         avg_spl = total_spl / num_results
#         avg_dtg = total_dtg / num_results
#
#         result_log.write(f"\nAverage\t{avg_succ:.3f}\t{avg_spl:.3f}\t{avg_dtg:.3f}\n")
#
#     print(f"Final results saved to {result_file}")

# import os
# import re
#
# # 设置日志文件和结果文件路径
# log_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/logs1'
# result_file = os.path.join(log_dir, 'final_results.txt')
#
# # 初始化列表来保存每个场景的结果
# scene_results = []
# error_results = []
#
# # 循环遍历 val1 到 val20 的日志文件
# for i in range(1, 21):
#     log_file = os.path.join(log_dir, f'val{i}_output.log')
#     scene_index = i  # 场景编号从1开始
#
#     # 检查日志文件是否存在
#     if not os.path.exists(log_file):
#         print(f"{log_file} not found.")
#         continue
#
#     print(f"Processing {log_file}...")
#
#     # 提取并保存第一个匹配的 succ/spl/dtg 和 Fail Case 结果
#     found = False
#     with open(log_file, 'r') as log:
#         for line in log:
#             # 匹配 succ/spl/dtg: 开头并且以 (10) 结尾的行
#             match = re.search(r'succ/spl/dtg:\s([\d.]+)/([\d.]+)/([\d.]+)\s*\(\d+\),', line)
#             if match and line.strip().endswith("(100),"):
#                 # 保存 succ, spl, dtg 值
#                 succ = float(match.group(1))
#                 spl = float(match.group(2))
#                 dtg = float(match.group(3))
#                 scene_results.append((scene_index, succ, spl, dtg))
#                 print(f"Saved result for val{i}: {line.strip()}")
#
#                 # 提取错误类型信息
#                 error_match = re.search(r'Fail Case: collision/exploration/detection/success: (\d+)/(\d+)/(\d+)/(\d+)', line)
#                 if error_match:
#                     collision = int(error_match.group(1))
#                     exploration = int(error_match.group(2))
#                     detection = int(error_match.group(3))
#                     success = int(error_match.group(4))
#                     error_results.append((scene_index, collision, exploration, detection, success))
#                 found = True
#                 break  # 只保存第一个匹配的行，然后退出循环
#
#     if not found:
#         print(f"No matching results found in {log_file}")
#
# # 将场景结果和错误分类写入最终结果文件
# if scene_results:
#     with open(result_file, 'w') as result_log:
#         # 写入场景结果
#         result_log.write("Scene\tSucc\tSPL\tDTG\n")
#         for scene, succ, spl, dtg in scene_results:
#             result_log.write(f"{scene}\t{succ:.3f}\t{spl:.3f}\t{dtg:.3f}\n")
#
#         # 计算并写入均值
#         avg_succ = sum([r[1] for r in scene_results]) / len(scene_results)
#         avg_spl = sum([r[2] for r in scene_results]) / len(scene_results)
#         avg_dtg = sum([r[3] for r in scene_results]) / len(scene_results)
#         result_log.write(f"\nAverage\t{avg_succ:.3f}\t{avg_spl:.3f}\t{avg_dtg:.3f}\n")
#
#         # 写入错误分类结果
#         result_log.write("\n\nScene\tCollision\tExploration\tDetection\tSuccess\n")
#         for scene, collision, exploration, detection, success in error_results:
#             result_log.write(f"{scene}\t{collision}\t{exploration}\t{detection}\t{success}\n")
#
#     print(f"Final results saved to {result_file}")
# else:
#     print("No results to save.")

# # 设置日志文件和结果文件路径
# log_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/logs5'
# result_file = os.path.join(log_dir, 'final_results.txt')
#
# # 初始化列表来保存每个场景的结果
# scene_results = []
# error_results = []
#
# # 循环遍历 val1 到 val20 的日志文件
# for i in range(1, 21):
#     log_file = os.path.join(log_dir, f'val{i}_output.log')
#     scene_index = i  # 场景编号从1开始
#
#     # 检查日志文件是否存在
#     if not os.path.exists(log_file):
#         print(f"{log_file} not found.")
#         continue
#
#     print(f"Processing {log_file}...")
#
#     # 提取并保存第一个匹配的 succ/spl/dtg 和 Fail Case 结果
#     found = False
#     with open(log_file, 'r') as log:
#         for line in log:
#             # 匹配 succ/spl/dtg: 开头并且以 (10) 结尾的行
#             match = re.search(r'succ/spl/dtg:\s([\d.]+)/([\d.]+)/([\d.]+)\s*\(\d+\),', line)
#             if match and line.strip().endswith("(9),"):
#                 # 保存 succ, spl, dtg 值
#                 succ = float(match.group(1))
#                 spl = float(match.group(2))
#                 dtg = float(match.group(3))
#                 scene_results.append((scene_index, succ, spl, dtg))
#                 print(f"Saved result for val{i}: {line.strip()}")
#
#                 # 提取错误类型信息
#                 error_match = re.search(r'Fail Case: collision/exploration/detection/success: (\d+)/(\d+)/(\d+)/(\d+)', line)
#                 if error_match:
#                     collision = int(error_match.group(1))
#                     exploration = int(error_match.group(2))
#                     detection = int(error_match.group(3))
#                     success = int(error_match.group(4))
#                     error_results.append((scene_index, collision, exploration, detection, success))
#                 found = True
#                 break  # 只保存第一个匹配的行，然后退出循环
#
#     if not found:
#         print(f"No matching results found in {log_file}")
#
# # 将场景结果和错误分类写入最终结果文件
# if scene_results:
#     with open(result_file, 'w') as result_log:
#         # 写入场景结果
#         result_log.write("Scene\tSucc\tSPL\tDTG\n")
#         for scene, succ, spl, dtg in scene_results:
#             result_log.write(f"{scene}\t{succ:.3f}\t{spl:.3f}\t{dtg:.3f}\n")
#
#         # 计算并写入均值
#         avg_succ = sum([r[1] for r in scene_results]) / len(scene_results)
#         avg_spl = sum([r[2] for r in scene_results]) / len(scene_results)
#         avg_dtg = sum([r[3] for r in scene_results]) / len(scene_results)
#         result_log.write(f"\nAverage\t{avg_succ:.3f}\t{avg_spl:.3f}\t{avg_dtg:.3f}\n")
#
#         # 写入错误分类结果
#         result_log.write("\n\nScene\tCollision\tExploration\tDetection\tSuccess\n")
#         for scene, collision, exploration, detection, success in error_results:
#             result_log.write(f"{scene}\t{collision}\t{exploration}\t{detection}\t{success}\n")
#
#     print(f"Final results saved to {result_file}")
# else:
#     print("No results to save.")
#
# import os
# import re
#
# log_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/L3MVN_msj/logs'
# result_file = os.path.join(log_dir, 'average_results.txt')
#
# # 初始化一个字典保存每个对象的值列表，包括 plant
# object_values = {
#     "bed": [],
#     "toilet": [],
#     "chair": [],
#     "sofa": [],
#     "tv_monitor": [],
#     "plant": []
# }
#
# # 循环遍历 val1 到 val20 的日志文件
# for i in range(1, 21):
#     log_file = os.path.join(log_dir, f'val{i}_output.log')
#
#     # 检查日志文件是否存在
#     if not os.path.exists(log_file):
#         print(f"{log_file} not found.")
#         continue
#
#     print(f"Processing {log_file}...")
#
#     # 读取每个日志文件，提取对象值
#     with open(log_file, 'r') as log:
#         for line in log:
#             # 匹配对象名及其两个值的行
#             match = re.search(r'(\w+):\s([\d.]+)\s\|\s([\d.]+)', line)
#             if match:
#                 obj_name = match.group(1)
#                 value1 = float(match.group(2))
#                 value2 = float(match.group(3))
#
#                 # 将值保存到对应的对象列表中
#                 if obj_name in object_values:
#                     object_values[obj_name].append((value1, value2))
#
# # 计算每个对象的均值并写入结果文件
# if object_values:
#     with open(result_file, 'w') as result_log:
#         result_log.write("Object\tAvgValue1\tAvgValue2\n")
#
#         for obj_name, values in object_values.items():
#             if values:
#                 avg_value1 = sum([v[0] for v in values]) / len(values)
#                 avg_value2 = sum([v[1] for v in values]) / len(values)
#                 result_log.write(f"{obj_name}\t{avg_value1:.3f}\t{avg_value2:.3f}\n")
#
#     print(f"Average results saved to {result_file}")
# else:
#     print("No values to calculate averages.")
#
