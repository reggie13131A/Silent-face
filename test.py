# -*- coding: utf-8 -*-
# @Time : 20-6-9 下午3:06
# @Author : zhuying
# @Company : Minivision
# @File : test.py
# @Software : PyCharm

import os
import cv2
import numpy as np
import argparse
import warnings
import time

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
warnings.filterwarnings('ignore')


SAMPLE_IMAGE_PATH = "/home/admin-ps/Documents/hatAndMask/Silent-Face-Anti-Spoofing-master/test/"


# 因为安卓端APK获取的视频流宽高比为3:4,为了与之一致，所以将宽高比限制为3:4
def check_image(image):
    height, width, channel = image.shape
    if width/height != 3/4:
        print("Image is not appropriate!!!\nHeight/Width should be 4/3.")
        return False
    else:
        return True


def resize_or_crop_image(image, target_width=3, target_height=4):
    """
    Adjust the image to have a 3:4 aspect ratio. The function either resizes or crops
    the image to match the target aspect ratio, ensuring the image fits correctly.

    :param image: The input image (numpy array)
    :param target_width: The target aspect ratio width (default 3)
    :param target_height: The target aspect ratio height (default 4)
    :return: The processed image (numpy array)
    """
    height, width, _ = image.shape
    aspect_ratio = width / height

    # Target aspect ratio
    target_aspect_ratio = target_width / target_height

    if aspect_ratio == target_aspect_ratio:
        # If the aspect ratio is already correct, no need to resize or crop
        return image
    elif aspect_ratio > target_aspect_ratio:
        # Image is wider than needed, crop from the left and right
        new_width = int(height * target_aspect_ratio)  # New width based on the target aspect ratio
        start_x = (width - new_width) // 2  # Calculate the cropping start point
        cropped_image = image[:, start_x:start_x + new_width]
        return cropped_image
    else:
        # Image is taller than needed, crop from top and bottom
        new_height = int(width / target_aspect_ratio)  # New height based on the target aspect ratio
        start_y = (height - new_height) // 2  # Calculate the cropping start point
        cropped_image = image[start_y:start_y + new_height, :]
        return cropped_image


def check_and_process_image(image):
    """
    Ensure the image has the 3:4 aspect ratio by resizing or cropping it if necessary.
    
    :param image: The input image (numpy array)
    :return: The processed image (numpy array)
    """
    height, width, _ = image.shape
    if width / height != 3 / 4:
        print("Image is not appropriate!!!\nHeight/Width should be 4/3.")
        processed_image = resize_or_crop_image(image)
    else:
        processed_image = image
    return processed_image


def test(image_name, model_dir, device_id):
    # 加载模型
    model_test = AntiSpoofPredict(device_id)
    image_cropper = CropImage()
    # 读取一张照片
    image = cv2.imread(SAMPLE_IMAGE_PATH + image_name)
    
    # Ensure the image meets the aspect ratio requirement
    processed_image = check_and_process_image(image)

    # Proceed with the rest of the testing process
    image_bbox = model_test.get_bbox(processed_image)
    # 初始化prediction，输出一个1行3列的target
    prediction = np.zeros((1, 3))
    test_speed = 0
    
    # modelDir下面有多个检测模型，这个是一种集成的模式
    for model_name in os.listdir(model_dir):
        h_input, w_input, model_type, scale = parse_model_name(model_name)
        # 上面的代码指出，模型接受什么样子的输入，就输出什么size的图片
        param = {
            "org_img": processed_image,
            "bbox": image_bbox,
            "scale": scale,
            "out_w": w_input,
            "out_h": h_input,
            "crop": True,
        }
        if scale is None:
            param["crop"] = False
        # 这个是用来裁剪图片的
        img = image_cropper.crop(**param)
        start = time.time()
        # 这里才是predict函数发挥作用，每一个model都进行一次预测
        prediction += model_test.predict(img, os.path.join(model_dir, model_name))
        test_speed += time.time()-start

    # 从原始输出中选择最大的那个
    label = np.argmax(prediction)
    value = prediction[0][label]/2
    if label == 1:
        print("Image '{}' is Real Face. Score: {:.2f}.".format(image_name, value))
        result_text = "RealFace Score: {:.2f}".format(value)
        color = (255, 0, 0)
    else:
        print("Image '{}' is Fake Face. Score: {:.2f}.".format(image_name, value))
        result_text = "FakeFace Score: {:.2f}".format(value)
        color = (0, 0, 255)
    print("Prediction cost {:.2f} s".format(test_speed))
    cv2.rectangle(
        processed_image,
        (image_bbox[0], image_bbox[1]),
        (image_bbox[0] + image_bbox[2], image_bbox[1] + image_bbox[3]),
        color, 2)
    cv2.putText(
        processed_image,
        result_text,
        (image_bbox[0], image_bbox[1] - 5),
        cv2.FONT_HERSHEY_COMPLEX, 0.5*image.shape[0]/1024, color)

    format_ = os.path.splitext(image_name)[-1]
    result_image_name = image_name.replace(format_, "_result" + format_)
    cv2.imwrite(SAMPLE_IMAGE_PATH + result_image_name, processed_image)

if __name__ == "__main__":
    desc = "test"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--device_id",
        type=int,
        default=0,
        help="which gpu id, [0/1/2/3]")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="/home/admin-ps/Documents/hatAndMask/Silent-Face-Anti-Spoofing-master/resources/anti_spoof_models/",
        help="model_lib used to test")
    parser.add_argument(
        "--image_name",
        type=str,
        default="5.jpg",
        help="image used to test")
    args = parser.parse_args()
    test(args.image_name, args.model_dir, args.device_id)
