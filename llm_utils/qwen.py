import requests

url = "http://101.132.98.120:11004/chat/"
# api_key = "InternVL-2-Pro_beba42aafadfa0939fc8d65e218ee3958f5a05101342923a27b848e456894dbf_W7lBGj18"
api_key = "InternVL-2-Pro_7a84b50b38d805f5527a33cb52e4a268579e3e268843fa959b1f6e2d80e1d6e6_DIfyfwvZ"

file_paths = [
    "/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/exp1/episodes/thread_0/eps_1/0-1-obs_image-0.png",
    "/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/exp1/episodes/thread_0/eps_1/0-1-obs_image-1.png",
    "/home/hpl/PycharmProjects/pythonProject/navigation/angle_nav_with_memory/tmp/dump/exp1/episodes/thread_0/eps_1/0-1-obs_image-4.png",
]
question = "Describe the three images in detail."

files = [('files', open(file_path, 'rb')) for file_path in file_paths]
data = {
    'question': question,
    'api_key': api_key
}

try:
    response = requests.post(url, files=files, data=data)
    if response.status_code == 200:
        print("Response:", response.json().get("response", "No response key found in the JSON."))
    else:
        print("Error:", response.status_code, response.text)
except requests.exceptions.RequestException as e:
    print(f"Error: {e}")

# from gradio_client import Client
#
# client = Client("http://semantic-sam.xyzou.net:6123/")
#
# client.predict(
#   history=[["如何通过api使用LLaVA-NeXT Interleave",None]],
#   message={"text":"如何通过api使用","files":[]},
#   api_name="/add_message"
# )
#
