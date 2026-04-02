import torch
import numpy as np
import argparse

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
import torch
import numpy as np
import argparse
import utils as u
from model.hidden_2 import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import os

def save_message_with_number(message, number, file_path):
    message = message.cpu()
    with open(file_path, 'a') as file:  # 使用 'a' 模式保证每次调用都是在文件末尾添加内容
        # 将消息转换成字符串形式，并加上编号
        message_str = f"{number}:{message.numpy().tolist()}\n"
        file.write(message_str)
def save_encoded_images_with_numbers(encoded_images, base_dir, prefix,number):
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # Formatting timestamp for consistent file naming across a batch
    for i, img in enumerate(encoded_images):
        # Include a sequential number in the filename
        file_name = f"{prefix}_{number}.png"  # 'i+1' makes the numbering start from 1
        save_path = os.path.join(base_dir, file_name)
        # Save image
        save_image(img, save_path)
        print(f"Saved: {save_path}")
def main():
    # 固定随机数种子
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    parser = argparse.ArgumentParser(description='Test trained models')
    parser.add_argument('--options-file', '-o', default='/media/wh/MyDist/ywy/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/runs/ours400 2025.04.01--00-14-13/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', default='/media/wh/MyDist/ywy/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/HiDDeN-ytd_dct_A2B2C2D1E2F1_combinenoise/runs/ours400 2025.04.01--00-14-13/checkpoints/ours400--epoch-35.pyt', type=str, help='Model checkpoint file')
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

    image_path = '/media/wh/MyDist/image/ori'
    files = os.listdir(image_path)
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
    number = 0
    for f in files:
        # name = os.path.basename(f).split('.')[0]
        # name_splits = name.split('_')
        # # name_splits.pop(-1)
        # name = '_'.join(name_splits)
        # name_mesg = name.split('_')[-1]
        #
        # psnr_str = name_splits[1]
        # ssim_str = name_splits[2]
        # lpips_str = name_splits[3]
        # psnrs.append(float(psnr_str.replace('#', '.')))
        # ssims.append(float(ssim_str.replace('#', '.')))
        # lpipses.append(float(lpips_str.replace('#', '.')))

        # print(name)
        # image_pil = Image.open(os.path.join(ff,f))
        image_pil = Image.open(os.path.join(image_path,f))
        data_transforms = transforms.Compose([
            transforms.Resize((400,400)),
            transforms.ToTensor()
        ])
        ori_image = data_transforms(image_pil)
        ori_image.unsqueeze_(0)
        ori_image = ori_image.to(device)
        message = torch.Tensor(np.random.choice([0, 1], (ori_image.shape[0], 63))).to(device)
        encoded_images=hidden_net.encode_on_images([ori_image,message])
        save_encoded_images_with_numbers(encoded_images, 'saved_encoded_images__1', 'encoded',number)
        save_message_with_number(message, number, 'messages.txt')  # 保存message到文件
        number+=1
        print(message)
if __name__=='__main__':
    main()
