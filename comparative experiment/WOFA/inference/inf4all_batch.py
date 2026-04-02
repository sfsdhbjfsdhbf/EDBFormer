# -*- coding: utf-8 -*-
import torch
import os
import json
import random
import numpy as np
from Stage1_Model import MessageExtractor as Decoder
from torchvision.utils import save_image
from PIL import Image, ImageDraw
from torchvision import transforms
import torch.distributed as dist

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

    # 随机选择图片
    img_info = random.choice(images)
    img_path = os.path.join(COCO_IMG_DIR, img_info['file_name'])
    img = Image.open(img_path).convert("RGB")

    # 找到它的 annotations
    img_ann = [ann for ann in annotations if ann['image_id'] == img_info['id']]

    # 生成掩码
    mask = Image.new('L', (img_info['width'], img_info['height']), 0)
    draw = ImageDraw.Draw(mask)
    for ann in img_ann:
        segs = ann.get('segmentation', [])
        if isinstance(segs, list):
            for seg in segs:
                poly = [(seg[i], seg[i+1]) for i in range(0, len(seg), 2)]
                draw.polygon(poly, fill=255)

    # resize
    img = img.resize((200, 200))
    mask = mask.resize((200, 200))

    # 保存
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
    encoder = load_model("inference/models/encoder.pth")
    with torch.no_grad():
        pattern = encoder(secret_input)
    return pattern, secret_input

def dec(pattern):
    decoder = Decoder().cuda()
    state_dict = torch.load("inference/models/decoder.pth")
    new_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
    decoder.load_state_dict(new_state)
    decoder.eval()
    with torch.no_grad():
        out = decoder(pattern)
    return torch.round(out)

# ---------------------------------------------
def embed(I_ori_tensor, idx_suffix):
    embedder = load_model("inference/saved_models/embedder.pth")
    secret_pattern, secret_input = enc()
    with torch.no_grad():
        I_w = embedder((secret_pattern, I_ori_tensor)) + I_ori_tensor
    I_w = torch.clamp(I_w, 0, 1)
    save_image(I_w, os.path.join(SAVE_DIR, f"I_w_{idx_suffix}.png"))
    return secret_input, I_w

def partial_theft(I_w, mask, idx_suffix):
    I_w_np = (I_w.squeeze().permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    mask_np = np.array(mask)

    # 随机背景
    with open(COCO_ANN_FILE, 'r') as f:
        coco_data = json.load(f)
    images = coco_data['images']
    bg_info = random.choice(images)
    bg_path = os.path.join(COCO_IMG_DIR, bg_info['file_name'])
    I_bg_img = Image.open(bg_path).convert("RGB").resize((200,200))
    I_bg_np = np.array(I_bg_img)
    I_bg_img.save(os.path.join(SAVE_DIR, f"I_bg_{idx_suffix}.png"))

    mask_norm = mask_np.astype(np.float32) / 255.0
    mask_norm = np.expand_dims(mask_norm, axis=2)

    I_compo = mask_norm * I_w_np + (1 - mask_norm) * I_bg_np
    I_compo = I_compo.astype(np.uint8)
    Image.fromarray(I_compo).save(os.path.join(SAVE_DIR, f"I_compo_{idx_suffix}.png"))
    return I_compo

def extract(idx_suffix):
    extractor = load_model("inference/saved_models/extractor.pth")
    I_todecode = Image.open(os.path.join(SAVE_DIR, f"I_w_{idx_suffix}.png")).convert("RGB")
    I_todecode = transforms.ToTensor()(I_todecode).cuda().unsqueeze(0)
    with torch.no_grad():
        pattern = extractor(I_todecode)
    return dec(pattern)

# ---------------------------------------------
if __name__ == "__main__":
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '19889'
    dist.init_process_group(backend='nccl', rank=0, world_size=1)
    print(torch.__version__)

    batch_size = 30  # 例如批量处理5张
    for i in range(1, batch_size+1):
        print(f"\n--- 批次 {i} ---")
        I_ori_img, I_mask_img = load_random_coco_image(i)
        I_ori_tensor = transforms.ToTensor()(I_ori_img).cuda().unsqueeze(0)

        secret_input, I_w = embed(I_ori_tensor, i)
        #partial_theft(I_w, I_mask_img, i)
        secret_output = extract(i)

        input_bits = secret_input.cpu().numpy().astype(int).flatten()
        output_bits = secret_output.cpu().numpy().astype(int).flatten()
        acc = (input_bits == output_bits).sum() / len(input_bits) * 100

        print("原始密文:", input_bits)
        print("提取密文:", output_bits)
        print("准确率: %.2f%%" % acc)
