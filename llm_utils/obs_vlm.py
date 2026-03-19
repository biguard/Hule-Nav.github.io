import openai
import base64
import os
import json
import re

def _init_openai_client():
    """
    Configure OpenAI client from environment variables.

    Required:
      - OPENAI_API_KEY
    Optional:
      - OPENAI_API_BASE (defaults to OpenAI official base if unset)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY env var. "
            "Set it in your shell or create a .env file (see .env.example)."
        )
    openai.api_key = api_key
    api_base = os.getenv("OPENAI_API_BASE")
    if api_base:
        openai.api_base = api_base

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

def get_gpt4(goal, turnover_logs, episode, thread,exp):
    _init_openai_client()
    images_payload = []
    for turnover_log in turnover_logs:
        image_path = f"/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/{exp}/episodes/thread_{thread}/eps_{episode}/{thread}-{episode}-obs_image-{turnover_log['step']}.png"
        if not os.path.exists(image_path):
            print(f"image error: {image_path}")
            continue
        encoded_image = encode_image_to_base64(image_path)
        description = f"Image taken at current position with angle {turnover_log['angle']}."
        images_payload.extend([
            {"type": "text", "text": description},
            {"type": "image_url", "image_url": {"url": encoded_image}}
        ])

    question = f"You are a navigation robot, and now you are looking for the object goal:{goal} in an indoor environment.\
                The images are your view of your current position. Angle represents the Angle directly opposite the center line in this image. \
                Give me a number from 0 to 1 indicating the potential for exploring in each direction to find the target.\
                If the target is not in any of the directions in the picture, you need to give the most likely direction to explore further (do not have the same probability value for each direction).\
                Toilets are usually found in corner rooms, such as under stairs; A sofa should be distinguished from a chair"

    answer ="""
            Your output should only be enclosed in brackets as a single dictionary; the reason: {"angle":possibility},reason:<>; and whether you detect the goal, answer with 'yes' or 'no'.
            The probability you give corresponds to the given angle! And the sum of the possibilities is 1!
            The higher the probability, the more potential value this direction has in finding the target, the more inclined you are to explore in this direction. 
            If you see the target, give it as high the grade as possible, like 1 or 0.9!
            The results in the dict should be sorted in order of the possibility.
            For example:{"-30.0":0.6,"-90.0":0.2,"-150.0":0.1,"150.0":0.05,"90.0":0.05,"30.0":0.0}, reason:"The current room is a kitchen and dining area, which typically do not contain beds. Angles 0 and 30 show potential pathways leading to other areas of the house where a bed might be located, such as bedrooms", find_the_goal:"no"
            """


    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": question},
            {"role": "user", "content": answer},
            {"role": "user", "content": images_payload}
        ],
        "max_tokens": 3000
    }


    try:
        response = openai.ChatCompletion.create(**payload)
        response_content = response['choices'][0]['message']['content']
        print(response_content)

        save_response_to_file(response_content, episode, thread, turnover_log['step'])

        # Extract the JSON content within curly braces
        json_match = re.search(r'{.*}', response_content, re.DOTALL)
        if json_match:
            json_content = json_match.group()
            result_dict = json.loads(json_content)
            # print(result_dict)
            return result_dict
        else:
            print("No valid JSON found in response")
            return None

    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
    except openai.error.APIError as e:
        print(f"API error: {e}")
    except Exception as e:
        print(f"error: {e}")

def get_object_value(goal, obj_list):
    _init_openai_client()
    sentence = f"The goal is '{goal}', the object list is: "
    sentence += ", ".join(obj_list) + "."
    question="""Determine the correlation between the objects in the object list and the goal separately." \
                Use a number between -1 and 1 to represent the correlation \
                The higher the correlation means that two objects are more related and the higher the probability of appearing nearby.The greater the negative value, the less likely it is to occur simultaneously\
                 Your output should only be enclosed in brackets as a single dictionary like:" \
                {"table":0.5,"toilet":-0.8}
    """
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": sentence},
            {"role": "user", "content": question},
        ],
        "max_tokens": 3000
    }
    try:
        response = openai.ChatCompletion.create(**payload)
        response_content = response['choices'][0]['message']['content']
        print(response_content)
        json_match = re.search(r'{.*}', response_content, re.DOTALL)
        if json_match:
            json_content = json_match.group()
            result_dict = json.loads(json_content)
            # print(result_dict)
            return result_dict
        else:
            print("No valid JSON found in response")
            return None

    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
    except openai.error.APIError as e:
        print(f"API error: {e}")
    except Exception as e:
        print(f"error: {e}")


def escape_collision(step, episode, thread, exp):
    _init_openai_client()
    # Generate image path
    image_path = f"/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/{exp}/episodes/thread_{thread}/eps_{episode}/{thread}-{episode}-obs_image-{step}.png"
    print(image_path)
    # Check if the image exists
    if not os.path.exists(image_path):
        print(f"image error: {image_path}")
        return None

    # Encode image to base64
    encoded_image = encode_image_to_base64(image_path)
    images_payload = [
        {"type": "image_url", "image_url": {"url": encoded_image}}
    ]

    question = """You are a navigation robot, and you are stuck in a collision. 
                The image represents your view of the current position.
                If you're stuck in a stairwell, walk up or down the stairs; If you're stuck in a corner or get caught in an obstacle, try to get out.
                Suggest a sequence of 15 actions to escape this situation.
                The actions can be one of the following:
                1: Move forward
                2: Turn left 30°
                3: Turn right 30°
                Provide the actions only as a JSON list, e.g., [2, 2, 2, 2, 2, 2, 1, 3, 1, 1, 2, 1, 1, 1, 1].
             """

    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": question},
            {"role": "user", "content": images_payload}
        ],
        "max_tokens": 300
    }

    try:
        response = openai.ChatCompletion.create(**payload)
        response_content = response['choices'][0]['message']['content']
        print(response_content)

        save_response_to_file(response_content, episode, thread, step)

        # Extract the JSON content within square brackets
        json_match = re.search(r'\[.*\]', response_content, re.DOTALL)
        if json_match:
            json_content = json_match.group()
            result_list = json.loads(json_content)
            # print(result_list)
            return result_list
        else:
            print("No valid JSON array found in response")
            return None

    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
    except openai.error.APIError as e:
        print(f"API error: {e}")
    except Exception as e:
        print(f"error: {e}")

def vlm_confirm_target(goal, step, episode, thread, exp):
    _init_openai_client()
    image_path = f"/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/{exp}/episodes/thread_{thread}/eps_{episode}/{thread}-{episode}-obs_image-{step}.png"
    print(image_path)
    if not os.path.exists(image_path):
        print(f"image error: {image_path}")
        return False

    encoded_image = encode_image_to_base64(image_path)
    images_payload = [
        {"type": "image_url", "image_url": {"url": encoded_image}}
    ]

    question = f"""Check if the goal '{goal}' is visible in the image.
                Respond with a 'yes' or 'no', and the reason.
                A sofa should be distinguished from a chair.
             """

    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": question},
            {"role": "user", "content": images_payload}
        ],
        "max_tokens": 100
    }

    try:
        response = openai.ChatCompletion.create(**payload)
        response_content = response['choices'][0]['message']['content']
        print(response_content)

        save_response_to_file(response_content, episode, thread, step)

        # Simple yes/no check
        if "yes" in response_content.lower():
            return True
        elif "no" in response_content.lower():
            return False
        else:
            print("Unclear response received")
            return False

    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
        return False
    except openai.error.APIError as e:
        print(f"API error: {e}")
        return False
    except Exception as e:
        print(f"error: {e}")
        return False

