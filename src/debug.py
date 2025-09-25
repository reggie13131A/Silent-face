import os
import matplotlib.pyplot as plt
from PIL import Image
import torch
from data_io import transform as trans

# 替换为你的一张图片路径
img_path = "/home/admin-ps/Documents/hatAndMask/Silent-Face-Anti-Spoofing-master/datasets/1_80x80/0/01c9813ebe55258cfe23f57d10f2636.jpg"

# 加载原图
image = Image.open(img_path).convert("RGB").toTensor()

# 定义 transform（直接从 get_train_loader 拷贝）
train_transform = trans.Compose([
    trans.ToPILImage(),
    trans.RandomResizedCrop(size=(80, 80), scale=(0.9, 1.1)),
    trans.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    trans.RandomRotation(10),
    trans.RandomHorizontalFlip(),
    trans.ToTensor()
])

# 显示原图
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original")
plt.axis("off")

# 应用 transform
transformed = train_transform(image)
transformed_img = transformed.permute(1, 2, 0).numpy()
transformed_img = transformed_img.clip(0, 1)  # 避免颜色超出

# 显示变换后图
plt.subplot(1, 2, 2)
plt.imshow(transformed_img)
plt.title("Transformed")
plt.axis("off")

plt.suptitle("Data Augmentation Visualization")
plt.tight_layout()
plt.show()