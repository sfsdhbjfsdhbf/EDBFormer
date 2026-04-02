import torch
import numpy as np
import argparse

import yaml
from easydict import EasyDict
from torchvision.transforms import transforms

import utils as u
from model.hidden_2 import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import os
from datetime import datetime
import torch
from torchvision.utils import save_image
with open('./model/setting.yaml', 'r') as f:
    argss = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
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

    parser = argparse.ArgumentParser(description='Test trained models')

    parser.add_argument('--options-file', '-o', default='/usr/ywy/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/runs/ours400 2025.04.01--00-14-13/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', default='/usr/ywy/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/runs/ours400 2025.04.01--00-14-13/checkpoints/ours400--epoch-35.pyt', type=str, help='Model checkpoint file')
    # parser.add_argument('--source-image', '-s', required=True, type=str,
    #                     help='The image watermark')
    parser.add_argument('--need-sift', '-n', default='0', type=str,
                        help='if need sift operation')
    args = parser.parse_args()

    train_options, hidden_config, noise_config = u.load_options(args.options_file)
    noiser = Noiser(noise_config, device)

    checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    u.model_from_checkpoint(hidden_net, checkpoint)


    files = os.listdir('testatt')
    # print(files)
    # filess = []
    #
    # for i in range(len(files)):
    #     name = os.path.basename(files[i]).split('.')[0]
    #     if len(name.split('_')) == 6:
    #         filess.append(files[i])
    # # print(filess)

    accs = []
    psnrs = []
    ssims = []
    lpipses = []
    # name = os.path.basename(f).split('.')[0]
    # name_splits = name.split('_')
    # # name_splits.pop(-1)
    # name = '_'.join(name_splits)
    # name_mesg = name.split('_')[-1]*/
    #
    # psnr_str = name_splits[1]
    # ssim_str = name_splits[2]
    # lpips_str = name_splits[3]
    # psnrs.append(float(psnr_str.replace('#', '.')))
    # ssims.append(float(ssim_str.replace('#', '.')))
    # lpipses.append(float(lpips_str.replace('#', '.')))

    # print(name)
    # image_pil = Image.open(os.path.join(ff,f))

    encoded_img = Image.open(os.path.join('saved_encoded_images__1','encoded_0.png'))
    encoded_img_1 = Image.open(os.path.join('saved_encoded_images__1','imgs_aug_6_Crop.png')).convert('RGB')
    data_transforms = transforms.Compose([
        transforms.Resize((400,400)),
        transforms.ToTensor(),
    ])
    # transform from [0, 1] to [-1, 1]

    # transform from [0, 1] to [-1, 1]
    ori_image = data_transforms(encoded_img)
    ori_image_2 = data_transforms(encoded_img_1)
    ori_image.unsqueeze_(0)
    ori_image = ori_image.to(device)
    ori_image_2 = ori_image_2.to(device)
    ori_image_2.unsqueeze_(0)
    # # transform from [0, 1] to [-1, 1]
    decoded_messages = hidden_net.encoder_decoder.decode_on_photo(ori_image,args=argss)
    decoded_messages_2= hidden_net.encoder_decoder.decode_on_photo(ori_image_2,args=argss)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_messages_2.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_rounded_2[0]
    decoded_rounded = decoded_rounded[0]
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
