import torch
import numpy as np
import argparse

from torchvision.transforms import transforms

import utils as u
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import os
from datetime import datetime
import torch
from easydict import EasyDict
import yaml
import model
from torchvision.utils import save_image
with open('./cfg/setting_double.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
device = torch.device('cuda')
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)

if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)
def save_encoded_images_with_numbers(encoded_images, base_dir, prefix):
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # Formatting timestamp for consistent file naming across a batch
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    for i, img in enumerate(encoded_images):
        # Include a sequential number in the filename
        file_name = f"{prefix}_{timestamp}_{i+1}.png"  # 'i+1' makes the numbering start from 1
        save_path = os.path.join(base_dir, file_name)
        # Save image
        save_image(img, save_path)
        print(f"Saved: {save_path}")
def get_secret_acc(secret_true, secret_pred):
    secret_pred = secret_pred.cpu()
    secret_true = secret_true.cpu()
    secret_pred = torch.round(secret_pred)
    correct_pred = torch.sum((secret_pred - secret_true) == 0, dim=1)
    str_acc = 1.0 - torch.sum((correct_pred - secret_pred.size()[1]) != 0).numpy() / correct_pred.size()[0]
    bit_acc = torch.sum(correct_pred).numpy() / secret_pred.numel()
    return 1.0 - bit_acc.item(), 1.0 - str_acc.item()
def main():

    # 固定随机数种子
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # encoder = torch.load('./saved_models/encoder_epoch_140.pth')
    # encoder = encoder.to(device)
    decoder = torch.load('./saved_models/1/decoder_epoch_70.pth')
    decoder = decoder.to(device)
    encoded_img = Image.open(os.path.join('saved_encoded_images_1.10','encoded_0.png'))
    encoded_img_1 = Image.open(os.path.join('sd','encoded_0_23123.png')).convert('RGB')
    image = ImageOps.fit(encoded_img, (400,400))
    image2 = ImageOps.fit(encoded_img_1, (400,400))
    data_transforms = transforms.Compose([
        transforms.Resize((400,400)),
        transforms.ToTensor(),
    ])
    ori_image = data_transforms(image)
    ori_image.unsqueeze_(0)
    ori_image_2 = data_transforms(image2)
    # ori_image_2 = ori_image_2[:3,:,:]
    # transform from [0, 1] to [-1, 1]
    ori_image_2.unsqueeze_(0)
    ori_image = ori_image.to(device)
    ori_image_2 = ori_image_2.to(device)
    accs = []
    decoded_messages, = model.decode(decoder,ori_image,args,2.0)
    decoded_messages_2 = model.decode(decoder,ori_image_2,args,2.0)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_messages_2.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_rounded_2[0]
    # decoded_rounded = decoded_rounded[0]
    ok_num = 0
    sum_num = len(decoded_rounded)
    for i in range(sum_num):
        if int(decoded_rounded[i]) == int(decoded_rounded_2[i]):
            ok_num += 1
        else:
            pass
    acc = ok_num / sum_num
    accs.append(acc)

    print(decoded_rounded)
    print(decoded_rounded_2)
    print("正确率：" + str(acc))
if __name__=='__main__':
    main()
