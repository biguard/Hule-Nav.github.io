import os
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor

# 设置基本路径
base_dir = '/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory'
main_script = os.path.join(base_dir, 'main_ablation2.py')
output_dir = os.path.join(base_dir, 'tmp', 'dump', 'exp0', 'episodes')
log_dir = os.path.join(base_dir, 'logs6')

# 创建保存日志的目录
os.makedirs(log_dir, exist_ok=True)

def run_experiment(i):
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
        '--exp_name', 'exp0'
    ]

    # 运行命令并保存输出到日志文件
    with open(log_file, 'w') as log:
        process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode != 0:
            print(f"Error running {split_name}. Check {log_file} for details.")
            return

    # 重命名输出目录
    thread_dir = os.path.join(output_dir, 'thread_0')
    new_thread_dir = os.path.join(output_dir, f'scene{i}')

    if os.path.exists(thread_dir):
        shutil.move(thread_dir, new_thread_dir)
        print(f"Renamed {thread_dir} to {new_thread_dir}")
    else:
        print(f"{thread_dir} not found, skipping rename.")

    print(f"Completed {split_name}, logs saved to {log_file}.")

# 使用 ThreadPoolExecutor 并行执行任务
with ThreadPoolExecutor(max_workers=4) as executor:  # 设定并行任务数为4
    executor.map(run_experiment, range(1, 21))

