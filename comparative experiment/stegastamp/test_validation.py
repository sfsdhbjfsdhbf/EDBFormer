import os.path

from torch.utils.tensorboard import SummaryWriter

import model_double_branch
import torch.nn as nn
import argparse
import numpy as np
from easydict import EasyDict
import yaml
from torchvision import datasets, transforms
import lpips
import torch
from utils import *
with open('./cfg/setting_double.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)
import utils
if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)
def main():
    writer = SummaryWriter('./')
    # cuda(1)无竞争
    device = torch.device('cuda')
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    lpips_alex = lpips.LPIPS(net="alex", verbose=False)
    lpips_alex = lpips_alex.cuda()
    encoder = model_double_branch.StegaStampEncoder()
    encoder = encoder.to(device)
    decoder = model_double_branch.StegaStampDecoder(secret_size=args.secret_size)
    decoder = decoder.to(device)
    encoder.eval()
    decoder.eval()
    global_step = 0
    width = 192
    rnd_tran = min(args.rnd_trans * global_step / args.rnd_trans_ramp, args.rnd_trans)
    rnd_tran = np.random.uniform() * rnd_tran
    Ms = utils.get_rand_transform_matrix(width, np.floor(width * rnd_tran), args.batch_size)
    Ms = Ms.cuda()
    train_folder='/root/Ltransformer/mirflickr/train'
    val_folder='/root/Ltransformer/mirflickr/val'
    train_data, val_data = utils.get_data_loaders(train_folder, val_folder,args.batch_size)
    # GPU预热
    print("预热")
    for img,_ in val_data:
        secret_input = torch.Tensor(np.random.choice([0, 1], (args.batch_size, args.secret_size)))
        if args.cuda:
            img = img.cuda()
            secret_input = secret_input.cuda()
            encoded_img,decoded_mes = model_double_branch.validation(encoder, decoder,  secret_input, img,
                                                                     args.borders, Ms,  args, global_step, )
        psnr_value = utils.computePSNRForMultiFrame(img, encoded_img)
        ssim_value = utils.computeSSIMForMultiFrame(img, encoded_img)
        lpips_loss = torch.mean(lpips_alex(img, encoded_img))
        bitwise_avg_err, _ = utils.get_secret_acc(secret_true=secret_input, secret_pred=decoded_mes)
    # 测量推理速度
    repetitions = 3
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings = np.zeros((repetitions, 1))
    with torch.no_grad():
        for rep in range(repetitions):
            print('------------start test--------------------------------rep:',rep)
            total_time = 0
            batches =0
            for image_input, _ in val_data:
                secret_input = torch.Tensor(np.random.choice([0, 1], (args.batch_size, args.secret_size)))
                if args.cuda:
                    image_input = image_input.cuda()
                    secret_input = secret_input.cuda()
                starter.record()
                encoded_img,decoded_mes = model_double_branch.validation(encoder, decoder,  secret_input, img,
                                                                     args.borders, Ms,  args, global_step, )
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