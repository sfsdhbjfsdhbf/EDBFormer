import os
import shutil
from pycocotools.coco import COCO
from tqdm import tqdm
import cv2

# 设置路径
data_dir = '/home/wh/ywy/dataset/'  # COCO数据集根目录
ann_file = os.path.join(data_dir, '/home/wh/ywy/dataset/annotations/instances_val2014.json')  # 注释文件路径
images_dir = os.path.join(data_dir,'val2014')  # 图片文件夹路径
output_dir = '/home/wh/ywy/dataset/coco/val'  # 分类数据集保存路径

# 加载COCO数据集
coco = COCO(ann_file)

# 获取所有类别
categories = coco.loadCats(coco.getCatIds())
cat_names = [cat['name'] for cat in categories]
print("COCO Categories:", cat_names)

# 创建分类文件夹
for cat_name in cat_names:
    cat_dir = os.path.join(output_dir, cat_name)
    os.makedirs(cat_dir, exist_ok=True)

# 遍历每个类别，复制图片到对应文件夹
for cat in tqdm(categories, desc="Processing Categories"):
    cat_id = cat['id']
    cat_name = cat['name']

    # 获取属于该类别的所有图像ID
    img_ids = coco.getImgIds(catIds=[cat_id])

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(images_dir, img_info['file_name'])
        output_path = os.path.join(output_dir, cat_name, img_info['file_name'])

        # 复制图片到分类文件夹
        if not os.path.exists(output_path):
            shutil.copy(img_path, output_path)
