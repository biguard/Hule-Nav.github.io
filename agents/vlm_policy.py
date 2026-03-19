import requests
import cv2
# import zmq
import pickle as pkl
import numpy as np
import re
import time
import os
import json

ACTION = {
    0: "STOP",
    1: "MOVE_FORWARD",
    2: "TURN_LEFT",
    3: "TURN_RIGHT",
    4: "LOOK_UP",
    5: "LOOK_DOWN"
}


class LLaVAClient:
    def __init__(self, base_url='http://localhost:7885', max_frames=6):
        self.base_url = base_url
        self.max_frames = max_frames

    def reset(self):
        print("reseting vlm...")
        requests.post(self.base_url + "/reset")
        # self.num_frames_in_ctx = 0
        print("reseting done!")

    def process_image(self, text, image):  # image: BGR HWC
        encoded_images = []

        ret, encoded_image = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ret, "Image encode failed"
        # import ipdb;ipdb.set_trace()
        encoded_image = encoded_image.tobytes()
        encoded_images.append(encoded_image)

        ret = requests.post(
            self.base_url + "/process_frame",
            data={"text": text, "temperature": 0.99},
            files=[("image", _img) for _img in encoded_images],
        )
        ret = ret.json().get('response')
        # print(ret)

        return ret

    def process_frame(self, text, top_down_map, image):  # image: BGR HWC
        # self.num_frames_in_ctx += 1
        # assert self.num_frames_in_ctx <= self.max_frames, "Too many frames in the context"
        encoded_images = []
        top_down_map = top_down_map.copy()

        #     top_down_map = cv2.resize(
        #     top_down_map,
        #     (image.shape[0], image.shape[0]),
        #     interpolation=cv2.INTER_CUBIC,
        # )
        # print(image.shape)
        ret, encoded_image = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ret, encoded_map = cv2.imencode('.jpg', top_down_map, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ret, "Image encode failed"
        # import ipdb;ipdb.set_trace()
        encoded_image = encoded_image.tobytes()
        encoded_map = encoded_map.tobytes()
        encoded_images.append(encoded_map)
        encoded_images.append(encoded_image)
        # ret = requests.post(
        #     self.base_url+"/process_frame",
        #     data={"text": text, "temperature": 0.6},
        #     files={"image": encoded_image},
        # )
        ret = requests.post(
            self.base_url + "/process_frame",
            data={"text": text, "temperature": 0.99},
            files=[("image", _img) for _img in encoded_images],
        )
        ret = ret.json().get('response')
        # import pdb;pdb.set_trace()
        # actions = list(map(int, ret.split()))
        # action = int(ret)

        # cv2.putText(image, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        # # cv2.putText(image, ACTION[action], (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        # cv2.putText(image, ret, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        # import pdb; pdb.set_trace()
        return ret

    def process_frame_withhistory(self, text, top_down_map, imgs):
        """
        Send top-down map and image sequence [t, t-1, t-2, t-3] to the server.

        Args:
            text (str): Prompt text
            top_down_map (np.ndarray): BGR map image (HWC)
            imgs (List[np.ndarray]): List of BGR images (each HWC), first is current frame

        Returns:
            str: Response from the server
        """
        assert len(imgs) == 4, "imgs must be a list of 4 images [t, t-1, t-2, t-3]"

        encoded_images = []

        # Encode top-down map
        ret_map, encoded_map = cv2.imencode('.jpg', top_down_map, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ret_map, "Failed to encode map"
        encoded_images.append(('image', encoded_map.tobytes()))

        # Encode each of the 4 images (t, t-1, t-2, t-3)
        for img in imgs:
            ret_img, encoded_img = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ret_img, "Failed to encode an observation image"
            encoded_images.append(('image', encoded_img.tobytes()))

        # Send request
        response = requests.post(
            self.base_url + "/process_frame",
            data={"text": text, "temperature": 0.99},
            files=encoded_images
        )

        return response.json().get('response')

    def process_frame_nomap(self, text, image, goal, pose=None):  # image: BGR HWC

        encoded_images = []

        ret, encoded_image = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])

        assert ret, "Image encode failed"

        encoded_image = encoded_image.tobytes()

        encoded_images.append(encoded_image)

        # ret = requests.post(
        #     self.base_url+"/process_frame",
        #     data={"text": text, "temperature": 0.6},
        #     files={"image": encoded_image},
        # )
        # import pdb;pdb.set_trace()
        # pose = np.array([-0.0, 0.0, 0.5235988], dtype=np.float32)
        # pose_list = pose.tolist()
        pose = np.array(pose, dtype=np.float32)
        pose_list = pose.tolist()
        if pose is not None:
            pose = json.dumps(pose_list)
        ret = requests.post(
            self.base_url + "/process_frame",
            data={"text": text, "temperature": 0.99, "pose": pose},
            files=[("image", _img) for _img in encoded_images],
        )
        ret = ret.json().get('response')
        print(ret)
        # action = int(ret)

        # cv2.putText(image, goal, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        # # cv2.putText(image, ACTION[action], (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        # cv2.putText(image, ret, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        # import pdb; pdb.set_trace()
        return ret, goal, image


def index_to_value(token_ids):
    control_sign = [[-0.02 * 10, 0.02 * 10],
                    [-0.02 * 10, 0.02 * 10],
                    [-0.02 * 10, 0.02 * 10],
                    [0, 256], ]
    value = []
    for i in range(len(token_ids)):
        value.append(
            int(token_ids[i]) / 254 * (control_sign[i % 4][1] - control_sign[i % 4][0]) + control_sign[i % 4][0])
    # value = [v for v in value]
    return value


def decode(token_ids):
    try:
        token_ids = re.sub('\s+', ' ', token_ids)
        # print(token_ids)
        token_ids = token_ids.strip().split(" ")
        outputs = index_to_value(token_ids)
        if len(outputs) != 4:
            return None
        return outputs
    except:
        return None


class SockTest():
    def __init__(self, remote_ip):
        self.remote_ip = remote_ip
        ctx = zmq.Context()
        self.sock_ = ctx.socket(zmq.REQ)
        self.sock_.connect(self.remote_ip)

    def get_state(self):
        self.sock_.send(b'state')
        ret = self.sock_.recv()
        # print (ret)
        return ret

    def get_input_state(self):
        self.sock_.send(b'query')
        # import ipdb; ipdb.set_trace()
        visuals, state = pkl.loads(self.sock_.recv())
        visuals_list = [cv2.imdecode(np.frombuffer(item, dtype='uint8'), 1) for item in visuals]
        return visuals_list, state
        # cv2.imshow("ttt", visuals_list[0])
        # cv2.waitKey(0)
        # # return

    def get_heartbeat(self):
        self.sock_.send(b'hello')
        ret = self.sock_.recv().decode('utf-8').split('\n')[0]
        return True if ret == 'hi' else False

    def send_cmd(self, cmd_list):
        # if len(cmd_list) != 8:
        #     print ("Wrong cmd cnt")
        #     return False
        cmd_list_str = ' '.join([str(item) for item in cmd_list])
        cmd_send = ("goto" + cmd_list_str).encode('utf-8')
        self.sock_.send(cmd_send)
        ret = self.sock_.recv().decode('utf-8').split('\n')[0]
        # check if reach
        # state_0 = self.get_state()
        # state_0_str_list = state_0.decode('utf-8').split(' ')[1:]
        # state_list = np.array([int(item) for item in state_0_str_list])
        # flag = np.any(state_list - np.array(cmd_list) > 10)
        # if flag:
        #     print ("Fail to execute to the target position")
        #     return False

        return True if ret == 'done' else False

# def hold_h(st, cmd):
#     cmd1 = [0,0,0,0,0,0,0,0]
#     # cmd2 = [0,0,0,0,0,0,0,0]
#     cmd1[:3] = cmd[:3]
#     # cmd2[:3] = cmd[:3]
#     cmd1[-1] = cmd[-1]
#     ret_flag = st.send_cmd(cmd1)
#     time.sleep(0.1)
#     ret_flag = st.send_cmd(cmd)
#     return True

# def open_g(st, cmd, flag):
#     cmd1 = [0,0,0,0,0,0,0,0]
#     # cmd2 = [0,0,0,0,0,0,0,0]
#     if not flag:
#         cmd1[:4] = cmd[:4]
#         # cmd2[:3] = cmd[:3]
#         cmd1[-1] = cmd[-1]

#     else:
#         cmd1[:3] = cmd[:3]
#         cmd1[4] = cmd[4]

#     ret_flag = st.send_cmd(cmd1)
#     time.sleep(0.1)
#     ret_flag = st.send_cmd(cmd)
#     return True


# def main():
#     # remote_ip = 'tcp://192.168.220.46:5575'
#     # remote_ip = 'tcp://192.168.0.25:5575'
#     remote_ip = 'tcp://10.170.97.164:5575'
#     st = SockTest(remote_ip)
#     # import ipdb; ipdb.set_trace()
#     llava_client = LLaVAClient()
#     llava_client.reset()
#     st.sock_.send(b"reset")
#     ret = st.sock_.recv().decode('utf-8').split('\n')[0]

#     time_i = 0
#     image_path = "./ur5_result/"+time.strftime("%y%m%d")+"/"+time.strftime("%H%M%S") + "/"
#     # import ipdb; ipdb.set_trace()
#     os.makedirs(image_path)
#     while(True):
#         time_i += 1
#         img_list, state_1 = st.get_input_state()
#         # import ipdb; ipdb.set_trace()
#         state = state_1.split(" ")
#         # import ipdb; ipdb.set_trace()
#         state = [float(s) for s in state]

#         img = img_list[0][12:348,152:488]

#         img = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)

#         text = "What action should the robot take to stack the circle?"
#         # text = "What action should the robot take to sort the cubes in the order of blue, yellow, and red?"
#         # text = "What action should the robot take to sort the cubes in the order of red, blue, and yellow?"
#         # text = "What action should the robot take to put the blue cube in the yellow plastic container?"
#         ret = llava_client.process_frame(text, img)
#         # print(ret)
#         # import ipdb; ipdb.set_trace()

#         cmds_ = decode(ret)
#         if cmds_ is None:
#             continue
#         print(cmds_)
#         if time_i == 1:
#             start = 0
#         else:
#             start = 0
#         # cv2.imwrite("./img.jpg",img)
#         cv2.imwrite(image_path + str(time_i) + ".jpg",img)
#         # import ipdb; ipdb.set_trace()
#         # time.sleep(0.5)
#         for i in range(start,1):

#             flag = False
#             cmd_ = cmds_[i*4 : (i+1)*4]
#             # import ipdb; ipdb.set_trace()
#             # cmd_[1] += 15
#             # cmd_[2] += 15
#             # cmd_[3] += 15
#             # if cmd_[1] > 0 :
#             #     flag = True
#             # cmd_[0] += state[3]
#             # state[3] = cmd_[0]
#             # import ipdb; ipdb.set_trace()
#             cmd_.insert(3,0)
#             cmd_.insert(3,0)
#             cmd_.insert(3,0)
#             cmd_ = np.array(cmd_)
#             cmd_[:6] = cmd_[:6]  + np.array(state[:6] )
#             cmd_ = cmd_.tolist()
#                 # hold_h(st, cmd_)
#                 # continue
#             # if cmd_[4] >=11200 and cmd_[3] > 1900:
#             #     open_g(st, cmd_, flag)
#             #     continue
#             # import ipdb; ipdb.set_trace()
#             ret_flag = st.send_cmd(cmd_)
#             # time.sleep(0.3)
#             # cv2.waitKey(0)
#             print(cmd_)
#             # import ipdb; ipdb.set_trace()
#             # print (hf)

#             # cmd_ = [2048, 2048, 2048, 2401, 0, 1000, 1000, 18000]


#         # time.sleep(0.5)

#     # print (ret_flag)

# if __name__ == "__main__":
#     main()

