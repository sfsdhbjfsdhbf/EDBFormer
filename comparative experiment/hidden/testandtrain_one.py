import os.path
import time
from random import random

import numpy as np
import torch.nn
import argparse


from utils import load_options
from model.hidden import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
from torchvision import datasets, transforms
def get_data_loaders(hidden_config: HiDDenConfiguration, path):
    """ Get torch data loaders for training and validation. The data loaders take a crop of the image,
    transform it into tensor, and normalize it."""
    batch_size = 16
    data_transforms = {
        'train': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.Resize((192, 192)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder(os.path.join(path,'train'), data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size, shuffle=True,
                                               num_workers=4)

    validation_images = datasets.ImageFolder(os.path.join(path,'val'), data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size,
                                                    shuffle=True, num_workers=4)

    return train_loader, validation_loader
def main():
    # cuda(1)无竞争
    device = torch.device('cuda',0)
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    parser = argparse.ArgumentParser(description='Test trained models')
    options_file = 'runs/options-and-config.pickle'

    args = parser.parse_args()
    train_options, hidden_config, noise_config = load_options(options_file)
    noiser = Noiser(noise_config, device)
    hidden_config.H=192
    hidden_config.W=192
    # checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    encode_decoder = hidden_net.encoder_decoder
    # model_from_checkpoint(hidden_net, checkpoint)
    path  = '/home/wh/ywy/HiDDen_vit/mirflickr'
    train_data, val_data = get_data_loaders(hidden_config, path)

    encode_decoder.eval()  # 切换到评估模式
    encode_decoder.to(device)
    print(encode_decoder)
    # 跑20次取平均值
    # 开始测量推理速度
    #GPU-WARM-UP
    # 跑20次取平均值
    # 开始测量推理速度
    # 创建 CUDA 事件
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    repetitions = 10
    timings = np.zeros((repetitions, 1))
    # GPU预热
    for _ in range(2):
        print("预热开始")
        for image, _ in val_data:
            image = image.to(device)
            message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)
            _ = encode_decoder(image, message)

    # 测量推理速度
    with torch.no_grad():
        for rep in range(repetitions):
            print('------------start test--------------------------------rep:',rep)
            total_time = 0
            batches =0
            for image, _ in val_data:
                image = image.to(device)
                message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)
                starter.record()
                _ = encode_decoder(image, message)
                ender.record()
                # 等待GPU同步
                torch.cuda.synchronize()
                curr_time = starter.elapsed_time(ender)
                total_time += curr_time
                batches+=1
            inference_speed = total_time / batches
            timings[rep] = inference_speed

    mean_inference_speed = np.sum(timings)/repetitions
    print("平均推理速度:", mean_inference_speed)

if __name__ == '__main__':
    main()