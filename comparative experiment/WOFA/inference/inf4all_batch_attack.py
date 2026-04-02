import torch
import os
import json
import random
import numpy as np
from Stage1_Model import MessageExtractor as Decoder
from torchvision.utils import save_image
from PIL import Image, ImageDraw, ImageFilter
from torchvision import transforms
import torch.distributed as dist
import torch.nn.functional as F

# ---------------------------------------------
COCO_IMG_DIR = '/home/wh/sms/datasets/coco2017/images/train2017'
COCO_ANN_FILE = '/home/wh/sms/datasets/coco2017/annotations/person_keypoints_train2017.json'
SAVE_DIR = "./mytest_batch"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------
def load_random_coco_image(idx_suffix):
    with open(COCO_ANN_FILE, 'r') as f:
        coco_data = json.load(f)
    images = coco_data['images']
    annotations = coco_data['annotations']

    img_info = random.choice(images)
    img_path = os.path.join(COCO_IMG_DIR, img_info['file_name'])
    img = Image.open(img_path).convert("RGB")

    img_ann = [ann for ann in annotations if ann['image_id'] == img_info['id']]

    mask = Image.new('L', (img_info['width'], img_info['height']), 0)
    draw = ImageDraw.Draw(mask)
    for ann in img_ann:
        segs = ann.get('segmentation', [])
        if isinstance(segs, list):
            for seg in segs:
                poly = [(seg[i], seg[i+1]) for i in range(0, len(seg), 2)]
                draw.polygon(poly, fill=255)

    img = img.resize((200, 200))
    mask = mask.resize((200, 200))

    img.save(os.path.join(SAVE_DIR, f"I_ori_{idx_suffix}.png"))
    mask.save(os.path.join(SAVE_DIR, f"I_mask_{idx_suffix}.png"))

    return img, mask

# ---------------------------------------------
def load_model(model_path):
    model = torch.load(model_path, map_location="cuda:0")
    model.eval()
    return model

def enc():
    bit_length = 30
    bit_array = np.random.randint(0, 2, size=bit_length)
    secret_input = torch.tensor(bit_array, dtype=torch.float32).cuda().unsqueeze(0)
    encoder = load_model("/home/wh/sms/watermark_one_for_all/inference/models/encoder.pth")
    with torch.no_grad():
        pattern = encoder(secret_input)
    return pattern, secret_input

def dec(pattern):
    decoder = Decoder().cuda()
    state_dict = torch.load("/home/wh/sms/watermark_one_for_all/inference/models/decoder.pth")
    new_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    decoder.load_state_dict(new_state)
    decoder.eval()
    with torch.no_grad():
        out = decoder(pattern)
    return torch.round(out)

# ---------------------------------------------
def embed(I_ori_tensor, idx_suffix):
    embedder = load_model("/home/wh/sms/watermark_one_for_all/inference/saved_models/embedder.pth")
    secret_pattern, secret_input = enc()
    with torch.no_grad():
        I_w = embedder((secret_pattern, I_ori_tensor)) + I_ori_tensor
    I_w = torch.clamp(I_w, 0, 1)
    save_image(I_w, os.path.join(SAVE_DIR, f"I_w_{idx_suffix}.png"))
    return secret_input, I_w

# ---------------------------------------------
# Image attacks
def jpeg_compress_tensor(I_tensor, quality=75):
    to_pil = transforms.ToPILImage()

    # 去除批次维度，只保留图片本身的维度 (channels, height, width)
    I_tensor = I_tensor.squeeze(0)  # 删除批次维度

    # 将张量转换为PIL图片
    I_pil = to_pil(I_tensor)
    I_pil.save("temp.jpg", "JPEG", quality=quality)  # 保存为JPEG格式
    I_pil = Image.open("temp.jpg")  # 读取保存的JPEG图片
    return transforms.ToTensor()(I_pil)  # 再次转换回张量

def crop_image(I_tensor, crop_percentage=0.30):
    # 去除批次维度，确保只有图片的维度 (channels, height, width)
    I_tensor = I_tensor.squeeze(0)  # 删除批次维度

    _, h, w = I_tensor.shape  # 现在可以正确解包 (channels, height, width)
    crop_h, crop_w = int(h * crop_percentage), int(w * crop_percentage)

    # 获取裁剪后的区域
    cropped_image = I_tensor[:, crop_h:h-crop_h, crop_w:w-crop_w]

    # 填充裁剪后缺失的部分（这里填充为0，可以根据需求修改为均值等其他方式）
    padding = (crop_w, crop_h, crop_w, crop_h)  # 对称填充
    padded_image = F.pad(cropped_image, padding, "constant", 0)  # 填充0值（黑色）

    return padded_image

def gaussian_blur(I_tensor, blur_radius=1):
    to_pil = transforms.ToPILImage()

    # 去除批次维度，只保留图片本身的维度 (channels, height, width)
    I_tensor = I_tensor.squeeze(0)  # 删除批次维度

    # 将张量转换为PIL图片
    I_pil = to_pil(I_tensor)
    I_pil = I_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 可视化输出检查
    I_pil.save(os.path.join(SAVE_DIR, "blurred_image.png"))

    return transforms.ToTensor()(I_pil)

def add_gaussian_noise(I_tensor, noise_std=0.02):
    to_pil = transforms.ToPILImage()

    # 去除批次维度，只保留图片本身的维度 (channels, height, width)
    I_tensor = I_tensor.squeeze(0)  # 删除批次维度
    
    # 将张量转换为PIL图片
    I_pil = to_pil(I_tensor)

    # 添加高斯噪声
    noise = torch.randn_like(I_tensor) * noise_std
    noisy_image = I_tensor + noise

    # 可视化输出检查
    noisy_image_pil = to_pil(noisy_image.squeeze(0))  # 转换为PIL图片查看噪声效果
    noisy_image_pil.save(os.path.join(SAVE_DIR, "noisy_image.png"))

    # 转换回张量并返回
    return noisy_image


def color_transform(I_tensor):
    to_pil = transforms.ToPILImage()

    # 去除批次维度，只保留图片本身的维度 (channels, height, width)
    I_tensor = I_tensor.squeeze(0)  # 删除批次维度

    # 将张量转换为PIL图片
    I_pil = to_pil(I_tensor)

    # 反转颜色通道
    I_pil = I_pil.transpose(Image.FLIP_LEFT_RIGHT)  # 颜色反转可以使用翻转图像

    # 可视化输出检查
    I_pil.save(os.path.join(SAVE_DIR, "color_transformed_image.png"))

    # 转换回张量并返回
    return transforms.ToTensor()(I_pil)

# ---------------------------------------------
# 解码攻击后的图像
def extract(idx_suffix, attacked_image):
    extractor = load_model("/home/wh/sms/watermark_one_for_all/inference/saved_models/extractor.pth")

    # 去除批次维度，确保只有 (channels, height, width)
    attacked_image = attacked_image.squeeze(0)  # 去除批次维度

    # 将攻击后的图像转换为PIL格式并转换为Tensor
    I_todecode = transforms.ToPILImage()(attacked_image)  # 转换为PIL图片
    I_todecode = transforms.ToTensor()(I_todecode).cuda().unsqueeze(0)  # 转换为Tensor并添加批次维度

    with torch.no_grad():
        pattern = extractor(I_todecode)

    return dec(pattern)

# ---------------------------------------------
if __name__ == "__main__":
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '19889'
    dist.init_process_group(backend='nccl', rank=0, world_size=1)
    print(torch.__version__)

    batch_size = 30  # 批量处理30张图片
    attack_results = {'JPEG': [], 'Crop': [], 'Blur': [], 'Noise': [], 'Color': []}

    for i in range(1, batch_size+1):
        print(f"\n--- 批次 {i} ---")
        I_ori_img, I_mask_img = load_random_coco_image(i)
        I_ori_tensor = transforms.ToTensor()(I_ori_img).cuda().unsqueeze(0)

        secret_input, I_w = embed(I_ori_tensor, i)

        # Apply attacks
        attacks = {
            'JPEG': jpeg_compress_tensor(I_w, quality=75),
            'Crop': crop_image(I_w, crop_percentage=0.30),
            'Blur': gaussian_blur(I_w, blur_radius=1),
            'Noise': add_gaussian_noise(I_w, noise_std=0.02),
            'Color': color_transform(I_w),
        }

        # Extract watermark and calculate accuracy for each attack
        for attack_name, attacked_image in attacks.items():
            attacked_image = attacked_image.cuda().unsqueeze(0)  # Add batch dimension

            # 使用攻击后的图像进行解码
            secret_output = extract(i, attacked_image)

            input_bits = secret_input.cpu().numpy().astype(int).flatten()
            output_bits = secret_output.cpu().numpy().astype(int).flatten()
            acc = (input_bits == output_bits).sum() / len(input_bits) * 100

            attack_results[attack_name].append(acc)

            print(f"{attack_name} 攻击 解码准确率: %.2f%%" % acc)

    # Print out the average accuracy for each attack
    for attack_name, accuracies in attack_results.items():
        avg_acc = np.mean(accuracies)
        print(f"\n{attack_name} 攻击的平均解码准确率: {avg_acc:.2f}%")