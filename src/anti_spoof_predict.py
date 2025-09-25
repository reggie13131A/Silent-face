# -*- coding: utf-8 -*-
# @Time : 20-6-9 上午10:20
# @Author : zhuying
# @Company : Minivision
# @File : anti_spoof_predict.py
# @Software : PyCharm

import os
import cv2
import math
import torch
import numpy as np
import torch.nn.functional as F


from src.model_lib.MiniFASNet import MiniFASNetV1, MiniFASNetV2,MiniFASNetV1SE,MiniFASNetV2SE
from src.model_lib.MultiFTNet import MultiFTNet
from src.data_io import transform as trans
from src.utility import get_kernel, parse_model_name

MODEL_MAPPING = {
    'MiniFASNetV1': MiniFASNetV1,
    'MiniFASNetV2': MiniFASNetV2,
    'MiniFASNetV1SE':MiniFASNetV1SE,
    'MiniFASNetV2SE':MiniFASNetV2SE
}


class Detection:
    def __init__(self):
        caffemodel = "./resources/detection_model/Widerface-RetinaFace.caffemodel"
        deploy = "./resources/detection_model/deploy.prototxt"
        self.detector = cv2.dnn.readNetFromCaffe(deploy, caffemodel)
        self.detector_confidence = 0.6

    def get_bbox(self, img):
        height, width = img.shape[0], img.shape[1]
        aspect_ratio = width / height
        if img.shape[1] * img.shape[0] >= 192 * 192:
            img = cv2.resize(img,
                             (int(192 * math.sqrt(aspect_ratio)),
                              int(192 / math.sqrt(aspect_ratio))), interpolation=cv2.INTER_LINEAR)

        blob = cv2.dnn.blobFromImage(img, 1, mean=(104, 117, 123))
        self.detector.setInput(blob, 'data')
        out = self.detector.forward('detection_out').squeeze()
        max_conf_index = np.argmax(out[:, 2])
        left, top, right, bottom = out[max_conf_index, 3]*width, out[max_conf_index, 4]*height, \
                                   out[max_conf_index, 5]*width, out[max_conf_index, 6]*height
        bbox = [int(left), int(top), int(right-left+1), int(bottom-top+1)]
        return bbox


class AntiSpoofPredict(Detection):
    def __init__(self, device_id):
        super(AntiSpoofPredict, self).__init__()
        self.device = torch.device("cuda:{}".format(device_id)
                                   if torch.cuda.is_available() else "cpu")

    # def _load_model(self, model_path):
    #     # define model
    #     model_name = os.path.basename(model_path)
    #     print("Loading model: {}".format(model_name))
    #     # 这里调用了解析模型名字的函数
    #     h_input, w_input, model_type, _ = parse_model_name(model_name)
    #     # 80 * 80的话，这里的kernel size是 80 + 15 // 16
    #     self.kernel_size = get_kernel(h_input, w_input,)
    #     # mapping model type的意义在于，将kernel size return 到一个具体的model身上
    #     self.model = MODEL_MAPPING[model_type](conv6_kernel=self.kernel_size).to(self.device)

    #     # load model weight
    #     state_dict = torch.load(model_path, map_location=self.device)
    #     keys = iter(state_dict)
    #     first_layer_name = keys.__next__()
    #     if first_layer_name.find('module.') >= 0:
    #         from collections import OrderedDict
    #         new_state_dict = OrderedDict()
    #         for key, value in state_dict.items():
    #             name_key = key[7:]
    #             new_state_dict[name_key] = value
    #         self.model.load_state_dict(new_state_dict)
    #     else:
    #         self.model.load_state_dict(state_dict)
    #     return None
    
    def _load_model(self, model_path):
        import os
        from collections import OrderedDict

        model_name = os.path.basename(model_path)
        print(f"Loading model: {model_name}")

        h_input, w_input, model_type, _ = parse_model_name(model_name)
        self.kernel_size = get_kernel(h_input, w_input)

        # === Step 1: 加载原始 state_dict ===
        raw_state_dict = torch.load(model_path, map_location=self.device)

        # === Step 2: 预判断结构类型（是否 MultiFTNet）===
        is_multi_ft = any(k.startswith("FTGenerator") or ".FTGenerator" in k for k in raw_state_dict)

        # === Step 3: 构建模型实例 ===
        if is_multi_ft:
            print("[INFO] Detected MultiFTNet structure.")
            # model = MultiFTNet(img_channel=self.input_channel,
            #                num_classes=self.num_classes,
            #                embedding_size=self.embedding_size,
            #                conv6_kernel=self.kernel_size).to(self.device)
            model = MultiFTNet(conv6_kernel=self.kernel_size).to(self.device)
        else:
            model_cls = MODEL_MAPPING[model_type]
            model = model_cls(conv6_kernel=self.kernel_size).to(self.device)

        # === Step 4: 统一清洗 key 前缀 ===
        clean_state_dict = OrderedDict()
        for k, v in raw_state_dict.items():
            if k.startswith("module.model."):
                new_k = k[len("module.model."):]
            elif k.startswith("model."):
                new_k = k[len("model."):]
            elif k.startswith("module."):
                new_k = k[len("module."):]
            else:
                new_k = k
            clean_state_dict[new_k] = v

        # === Step 5: 加载权重（可选择 strict=False）===
        try:
            model.load_state_dict(clean_state_dict, strict=True)
        except RuntimeError as e:
            print("[WARN] Exact loading failed, retrying with strict=False...")
            model.load_state_dict(clean_state_dict, strict=False)

        self.model = model
        print("[INFO] Model loaded successfully.")

    # 模型的 predict 函数，输入图片 + 模型的path
    def predict(self, img, model_path):
        test_transform = trans.Compose([
            trans.ToTensor(),
        ])
        # 先将 img 转化成为tensor
        img = test_transform(img)
        # 添加第0维度
        img = img.unsqueeze(0).to(self.device)
        # 加载模型
        self._load_model(model_path)
        self.model.eval()
        with torch.no_grad():
            # 执行模型的前向传播函数
            result = self.model.forward(img)
            # 将输出经过一个softmax函数得到result
            result = F.softmax(result).cpu().numpy()
        return result











