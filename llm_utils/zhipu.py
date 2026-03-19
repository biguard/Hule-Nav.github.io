from zhipuai import ZhipuAI
import base64
import os
import json
import re

client = ZhipuAI(api_key="3c2ab51cdcfec700e1d35c3fe0be4ef4.EZXQlsaKghzxMsBt")  # 替换为你的APIKey

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    return f"data:image/png;base64,{encoded_string}"

def save_response_to_file(content, episode, thread, step):
    directory = f"./responses/episode_{episode}/thread_{thread}/"
    os.makedirs(directory, exist_ok=True)
    file_path = os.path.join(directory, "response.txt")
    with open(file_path, "a") as f:
        f.write(f"Step {step} response:\n")
        f.write(content + "\n\n")

def get_gpt4(goal, turnover_logs, episode, thread):
    content_list = [
        {
            "type": "text",
            "text": f"You are a navigation robot, and now you are looking for the object goal:{goal} in an indoor environment. The images are your view of your current position. Angle represents the Angle directly opposite the center line in this image. Give me a number from 0 to 1 indicating the potential for exploring in each direction to find the target. If the target is not in any of the directions in the picture, you need to give the most likely direction to explore further (do not have the same probability value for each direction). If the current room is not without the target you are looking for, you need to find an open door as soon as possible as an exit."
        },
        {
            "type": "text",
            "text": """Your output should only be enclosed in brackets as a single dictionary and the reason: {"angle":possibility},reason:<>
                       The probability you give corresponds to the given angle! And the sum of the possibilities is 1!
                       The higher the probability, the more potential value this direction has in finding the target, the more inclined you are to explore in this direction. If you see the target, give it as high the grade as possible, like 1 or 0.9.
                       The results in the dict should be sorted in order of the possibility.
                       For example:{"-30.0":0.6,"-90.0":0.2,"-150.0":0.1,"150.0":0.05,"90.0":0.05,"30.0":0.0}, reason:"The current room is a kitchen and dining area, which typically do not contain beds. Angles 0 and 30 show potential pathways leading to other areas of the house where a bed might be located, such as bedrooms."
                    """
        }
    ]

    for turnover_log in turnover_logs:
        image_path = f"/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/exp1/episodes/thread_{thread}/eps_{episode}/{thread}-{episode}-obs_image-{turnover_log['step']}.png"
        if not os.path.exists(image_path):
            print(f"image error: {image_path}")
            continue
        encoded_image = encode_image_to_base64(image_path)
        description = f"Image taken at current position with angle {turnover_log['angle']}."
        content_list.append(
            {
                "type": "image_url",
                "image_url": {"url": encoded_image}
            }
        )
        content_list.append(
            {
                "type": "text",
                "text": description
            }
        )

    payload = {
        "model": "glm-4v",  # 使用的模型名称
        "messages": [
            {"role": "user", "content": content_list}
        ]
    }
    try:
        response = client.chat.completions.create(**payload)

        # 使用属性访问方式获取响应内容
        response_content = response.choices[0].message.content

        print(response_content)

        save_response_to_file(response_content, episode, thread, turnover_logs[-1]['step'])

        json_match = re.search(r'{.*}', response_content, re.DOTALL)
        if json_match:
            json_content = json_match.group()
            result_dict = json.loads(json_content)
            return result_dict
        else:
            print("No valid JSON found in response")
            return None

    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
    except Exception as e:
        print(f"error: {e}")



if __name__ == "__main__":
    # 示例测试数据
    goal = "bed"  # 目标对象
    episode = 1  # 当前测试的episode编号
    thread = 0  # 当前线程编号

    # 模拟机器人在不同角度拍摄的图像日志
    turnover_logs = [
        {'position': (240, 240), 'angle': -30.0, 'step': 0},
        {'position': (240, 240), 'angle': -60.0, 'step': 1},
        {'position': (240, 240), 'angle': -90.0, 'step': 2},
        {'position': (240, 240), 'angle': -120.0, 'step': 3},
        {'position': (240, 240), 'angle': -150.0, 'step': 4},
        {'position': (240, 240), 'angle': -180.0, 'step': 5},
        {'position': (240, 240), 'angle': 150.0, 'step': 6},
        {'position': (240, 240), 'angle': 120.0, 'step': 7},
        {'position': (240, 240), 'angle': 90.0, 'step': 8},
        {'position': (240, 240), 'angle': 60.0, 'step': 9},
        {'position': (240, 240), 'angle': 30.0, 'step': 10},
        {'position': (240, 240), 'angle': 0.0, 'step': 11}
    ]

    # 调用 get_gpt4 函数并输出结果
    result = get_gpt4(goal, turnover_logs, episode, thread)

    # 打印返回的结果字典
    print("Test Result:", result)
