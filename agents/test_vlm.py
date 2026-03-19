from vlm_policy import LLaVAClient
import cv2
base_url="http://localhost:7885"
llava_client = LLaVAClient(base_url=base_url)

text = """
From the current map, is there any objects in the 180-degree direction at close range?
"""
text = """
Try to explore the environment and find the 'chair'.
 """
image = "/home/robotic/workspace/L3MVN/L3MVN/tmp/dump/exp1/episodes/thread_0/test/0-1-map_image-0.png"
image = cv2.imread(image)

image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
# print("with map!")
ret= llava_client.process_image(text, image)
