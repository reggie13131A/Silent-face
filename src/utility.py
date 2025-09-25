# -*- coding: utf-8 -*-
# @Time : 20-6-4 下午2:13
# @Author : zhuying
# @Company : Minivision
# @File : utility.py
# @Software : PyCharm

from datetime import datetime
import os


def get_time():
    return (str(datetime.now())[:-10]).replace(' ', '-').replace(':', '-')


def get_kernel(height, width):
    kernel_size = ((height + 15) // 16, (width + 15) // 16)
    return kernel_size


def get_width_height(patch_info):
    w_input = int(patch_info.split('x')[-1])
    h_input = int(patch_info.split('x')[0].split('_')[-1])
    return w_input,h_input


def parse_model_name(model_name):
    info = model_name.split('_')[0:-1]
    h_input, w_input = info[-1].split('x')
    model_type = model_name.split('.pth')[0].split('_')[-1]

    if info[0] == "org":
        scale = None
    else:
        scale = float(info[0])
    return int(h_input), int(w_input), model_type, scale

def parse_model_name(model_name):
    """

    """
    # 模型的name很有讲究，在现有模型中第一个，MiniFASNetV2是type, ['4', '0', '0', '80x80']是信息
    info = model_name.split('_')[:-1]
    model_type = model_name.split('.pth')[0].split('_')[-1]
    print(f"model information: {info}, model_type: {model_type}")

    h_input, w_input = 80, 80  # 设置默认值
    scale = None

    # ['4', '0', '0', '80x80']是信息
    for part in info:
        if 'x' in part:
            try:
                h_input, w_input = map(int, part.split('x'))
            except:
                pass
        else:
            try:
                scale = float(part)
            except:
                pass
    
    # 这里可以得知return四个值，model_type说实在我不清楚要来干啥的
    return int(h_input), int(w_input), model_type, scale


def make_if_not_exist(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
