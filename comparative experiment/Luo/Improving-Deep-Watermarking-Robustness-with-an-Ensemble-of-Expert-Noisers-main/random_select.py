import os
import random
import shutil
from tqdm import tqdm
from collections import defaultdict

# 设置路径
data_dir = '/home/wh/ywy/dataset/coco'  # 原始 COCO 数据集根目录
output_dir = '/home/wh/ywy/dataset/randomcoco10000'  # 随机采样后数据集的保存路径
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'val')
target_train_dir = os.path.join(output_dir, 'train')
target_val_dir = os.path.join(output_dir, 'val')

# 创建目标文件夹
os.makedirs(target_train_dir, exist_ok=True)
os.makedirs(target_val_dir, exist_ok=True)

# 每个类别的目标样本数量
train_target_count = 10000
val_target_count = 1000


# 函数：从文件夹中均匀采样指定数量的文件
def sample_images(src_dir, target_dir, total_samples):
    all_classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
    sampled_images = defaultdict(list)

    # 遍历所有类别，采样指定数量的图片
    for cls in all_classes:
        cls_dir = os.path.join(src_dir, cls)
        images = [img for img in os.listdir(cls_dir) if img.endswith(('.jpg', '.png', '.jpeg'))]
        random.shuffle(images)

        # 每个类别的目标数量尽量均匀分配
        target_count_per_class = total_samples // len(all_classes)
        sampled_images[cls] = images[:target_count_per_class]

    # 复制采样的图片到目标文件夹
    for cls, images in sampled_images.items():
        target_cls_dir = os.path.join(target_dir, cls)
        os.makedirs(target_cls_dir, exist_ok=True)

        for img in images:
            src_path = os.path.join(src_dir, cls, img)
            target_path = os.path.join(target_cls_dir, img)
            shutil.copy(src_path, target_path)


# 从 train 和 val 文件夹中均匀采样
print("Sampling from train set...")
sample_images(train_dir, target_train_dir, train_target_count)
print("Sampling from val set...")
sample_images(val_dir, target_val_dir, val_target_count)

print("Sampling completed. Data saved in", output_dir)
