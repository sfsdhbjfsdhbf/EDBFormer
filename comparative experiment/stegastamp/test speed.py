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
    # 测量训练速度
    from torch import optim
    g_vars = [{'params': encoder.parameters()},
              {'params': decoder.parameters()}]
    optimize_loss = optim.Adam(g_vars, lr=args.lr)
    optimize_secret_loss = optim.Adam(g_vars, lr=args.lr)
    discriminator = model_double_branch.Discriminator()
    discriminator.to(device)
    d_vars = discriminator.parameters()
    optimize_dis = optim.RMSprop(d_vars, lr=0.00001)
    repetitions = 3
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings = np.zeros((repetitions, 1))
    for rep in range(repetitions):
        print('_________________________train__________________________________')
        total_time=0
        step = 0
        for image_input, _ in val_data:
            secret_input = torch.Tensor(np.random.choice([0, 1], (args.batch_size, args.secret_size)))
            if args.cuda:
                image_input = image_input.cuda()
                secret_input = secret_input.cuda()
            starter.record()
            no_im_loss = global_step < args.no_im_loss_steps
            l2_loss_scale = min(args.l2_loss_scale * global_step / args.l2_loss_ramp, args.l2_loss_scale)
            lpips_loss_scale = min(args.lpips_loss_scale * global_step / args.lpips_loss_ramp, args.lpips_loss_scale)
            secret_loss_scale = min(args.secret_loss_scale * global_step / args.secret_loss_ramp,
                                    args.secret_loss_scale)
            JND_loss_scale = min(args.JND_loss_scale * global_step / args.JND_loss_ramp, args.JND_loss_scale)
            G_loss_scale = min(args.G_loss_scale * global_step / args.G_loss_ramp, args.G_loss_scale)
            l2_edge_gain = 0
            if global_step > args.l2_edge_delay:
                l2_edge_gain = min(args.l2_edge_gain * (global_step - args.l2_edge_delay) / args.l2_edge_ramp,
                                   args.l2_edge_gain)

            rnd_tran = min(args.rnd_trans * global_step / args.rnd_trans_ramp, args.rnd_trans)
            rnd_tran = np.random.uniform() * rnd_tran

            global_step += 1
            Ms = utils.get_rand_transform_matrix(width, np.floor(width * rnd_tran), args.batch_size)
            if args.cuda:
                Ms = Ms.cuda()

            loss_scales = [l2_loss_scale, lpips_loss_scale, secret_loss_scale, G_loss_scale,JND_loss_scale]
            yuv_scales = [args.y_scale, args.u_scale, args.v_scale]
            loss, secret_loss, D_loss, bit_acc, str_acc = model_double_branch.build_model(encoder, decoder, discriminator, lpips_alex,
                                                                                          secret_input, image_input,
                                                                                          args.l2_edge_gain, args.borders,
                                                                                          args.secret_size, Ms, loss_scales,
                                                                                          yuv_scales, args, global_step, writer)
            if no_im_loss:
                optimize_secret_loss.zero_grad()
                secret_loss.backward()
                optimize_secret_loss.step()
            else:
                optimize_loss.zero_grad()
                loss.backward()
                optimize_loss.step()
                if not args.no_gan:
                    optimize_dis.zero_grad()
                    optimize_dis.step()
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)/1000
            step+=1
            total_time+=curr_time
        step_time = step/total_time
        timings[rep] = step_time
    mean_step_train= np.sum(timings)/repetitions
    print("平均每秒多少步:", mean_step_train)




if __name__ == '__main__':
    main()