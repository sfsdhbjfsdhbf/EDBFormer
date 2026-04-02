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
from torchvision.utils import save_image
import torch
import numpy as np
import argparse
import utils as u
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import os
import model
import yaml
from easydict import EasyDict
with open('./cfg/setting_double.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)
import utils
if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)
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
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 固定随机数种子
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')


    encoder = torch.load('./saved_models/1/encoder_epoch_70.pth')
    encoder = encoder.to(device)
    decoder = torch.load('./saved_models/1/decoder_epoch_70.pth')
    decoder = decoder.to(device)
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
        global_step = 0
        width = 400
        # print(name)
        # image_pil = Image.open(os.path.join(ff,f))
        image_pil = Image.open(os.path.join(image_path,f))
        image = ImageOps.fit(image_pil, (400,400))
        data_transforms = transforms.Compose([
            transforms.Resize((400, 400)),
            transforms.ToTensor(),
        ])
        ori_image = data_transforms(image)
        # ori_image.unsqueeze_(0)
        ori_image = ori_image.to(device)
        # transform from [0, 1] to [-1, 1]
        ori_image.unsqueeze_(0)
        rnd_tran = min(args.rnd_trans * global_step / args.rnd_trans_ramp, args.rnd_trans)
        rnd_tran = np.random.uniform() * rnd_tran
        Ms = utils.get_rand_transform_matrix(width, np.floor(width * rnd_tran), args.batch_size)
        Ms = Ms.cuda()
        message = torch.Tensor(np.random.choice([0, 1], (ori_image.shape[0], 60))).to(device)
        message = message.to(device)
        encoded_images=model.validation2(encoder,message,ori_image,args.borders,Ms)
        # decode_msg = model.decode(decoder,encoded_images,args,global_step)
        # decoded_rounded = decode_msg.detach().cpu().numpy().round().clip(0, 1)
        save_encoded_images_with_numbers(encoded_images, '/media/wh/MyDist/image/stegastamp', 'encoded',number)
        save_message_with_number(message, number, 'messages.txt')  # 保存message到文件
        number+=1
        # print(message)
        # print(decoded_rounded)
if __name__=='__main__':
    main()
