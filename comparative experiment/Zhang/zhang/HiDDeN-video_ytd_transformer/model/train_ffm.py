from email import utils
import numpy as np
# from sympy import N
import torch
import torch.nn as nn

import os
import sys
sys.path.append(os.path.join(os.path.abspath(__file__).split('HiDDeN')[0], 'HiDDeN'))

from model.vit_encoder_decoder import VitEncoderDecoder

import lpips
from torchvision.transforms import functional as FF
import utils as u
from noise_layers.noiser import Noiser
from model.hidden import *

from torchvision import datasets, transforms
import time
import logging
from average_meter import AverageMeter
from collections import defaultdict
import re
from einops.layers.torch import Rearrange

from model.dct_ycbcr import rgb2ycbcr_batch, ycbcr2rgb_batch

import torchvision.utils

import torch.nn.functional as F

logging.getLogger().setLevel(logging.INFO)

import math

import math
from statistics import mean

import cv2
from model.stn import SpatialTransformerNetworkVit
import random

import torchgeometry
from model.vit import ViT
from model.train_stn import StnVit
from model.transform_net import transform_net_for_vit


class TrainFFM:
    def __init__(self):
       
        super(TrainFFM, self).__init__()

        self.ffm = ViT(
            dim = 90,
            depth = 4,
            heads = 8,
            mlp_dim = 512,
            dropout = 0.1,
            emb_dropout = 0.1
        ).cuda()
        
        self.ffm_optimizer = torch.optim.Adam(self.ffm.parameters(), lr=1e-5)

        self.cross_entropy = nn.BCELoss().to(device)

        train_options, hidden_config, noise_config = u.load_options("/home/wwh/zzw/HiDDeN/runs/video_ytd_dct_multinoise_ch512_b50_m90_s128 2023.01.28--18-19-24/options-and-config.pickle")
        checkpoint = torch.load("/home/wwh/zzw/HiDDeN/runs/video_ytd_dct_multinoise_ch512_b50_m90_s128 2023.01.28--18-19-24/checkpoints/video_ytd_dct_multinoise_ch512_b50_m90_s128--epoch-6501.pyt")
        
        noiser = Noiser(noise_config, device)
        self.hidden_net = Hidden(hidden_config, device, noiser, None)
        u.model_from_checkpoint(self.hidden_net, checkpoint)


    def train_on_batch(self, batch: list, args=None):
       
        images, message = batch

        batch_size = images.shape[0]

      
        self.ffm.train()
        with torch.enable_grad():

            encoded_images, middle_images, (y_dct, y_dct_cnn) = self.hidden_net.encode_on_images([image_en, message])
            
            

            self.ffm_optimizer.zero_grad()

            de_vit_loss = self.nll_loss(atten_score_de, gt_map)

          
            
            g_loss = de_vit_loss

            g_loss.backward()
            self.ffm_optimizer.step()

        losses = {
            'loss': g_loss.item(),
            'de_vit_loss' : de_vit_loss.item(),
         
        }
        return losses

    def validate_on_batch(self, batch: list, args=None):
       
        images, pos_index = batch

        batch_size = images.shape[0]


        gt_map = torch.zeros(images.shape[0], 12, 12)
        for i in range(images.shape[0]):
            hang = pos_index[i]//9
            lie = pos_index[i]%9
            hang_center = (hang + 1.5).cpu()
            lie_center = (lie + 1.5).cpu()
            for j in range(12):
                for k in range(12):
                    dis = max(0.0, np.sqrt(np.square(j-hang_center) + np.square(k-lie_center))-2.15)
                    gt_map[i:i+1,j,k] = getZhengTaiFenBu(x=dis)
            # gt_map[i:i+1,hang:hang+8,lie:lie+8]=1.0
        gt_map = gt_map.cuda() 


        self.de_vit.eval()
        with torch.no_grad():

            image_en = torch.ones(images.shape[0], images.shape[1], 128, 128).cuda()
            for i in range(images.shape[0]):
                hang = (pos_index[i]//9)*32
                lie = (pos_index[i]%9)*32
                image_en[i:i+1,:,:,:] = images[i:i+1,:,hang:hang+128,lie:lie+128]

            message = torch.Tensor(np.random.choice([0, 1], (images.shape[0], 50))).cuda()
            encoded_images, middle_images, (y_dct, y_dct_cnn) = self.hidden_net.encode_on_images([image_en, message])
            
            for i in range(images.shape[0]):
                hang = (pos_index[i]//9)*32
                lie = (pos_index[i]%9)*32
                images[i:i+1,:,hang:hang+128,lie:lie+128] = encoded_images[i:i+1,:,:,:]


            # if random.random() > 0.5:
            #攻击
            images = transform_net_for_vit(images, args=args)

            # 正面拍照
            # M = self.get_rand_transform_matrix(image_size=images.shape[-1],d=np.floor(images.shape[-1] * 0.05),batch_size=images.shape[0]).cuda()
            # wrap_images = torchgeometry.warp_perspective(images, M[:, 1, :, :], dsize=(images.shape[-1], images.shape[-1]), flags='bilinear')

            # self.stn_vit.eval()
            # with torch.no_grad():
            #     stn_wrap_images = self.stn_vit(wrap_images)

            wrap_images = images
            stn_wrap_images = images
            # image_now_ycbcr = rgb2ycbcr_batch(images=stn_wrap_images, cuda=True)
            atten_score_de = self.de_vit(stn_wrap_images)
            # max_score_index_de = torch.argmax(atten_score_de, dim=1)
            # image_de = torch.ones(images.shape[0], images.shape[1], 128, 128).cuda()
            # for i in range(images.shape[0]):
            #     hang = max_score_index_de[i]//3
            #     lie = max_score_index_de[i] - 3*hang
            #     image_de[i:i+1,:,:,:] = stn_wrap_images[i:i+1,:,hang*128:hang*128+128,lie*128:lie*128+128]

            # decoded_messages = self.hidden_net.decode_on_images(image_de)
            # bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)

            de_vit_loss = self.nll_loss(atten_score_de, gt_map)


            # correct_pred = torch.sum((torch.argmax(atten_score_de, dim=1) - pos_index) == 0, dim=0)
            # vit_acc = correct_pred / atten_score_de.shape[0]

            # en_top1 = pos_index
            # de_top2 = (torch.topk(atten_score_de, 2)).indices
            # ok_nums = 0
            # for i in range(en_top1.shape[0]):
            #     if en_top1[i] in de_top2[i]:
            #         ok_nums += 1
            # top2_acc = ok_nums / en_top1.shape[0]

            # de_top3 = (torch.topk(atten_score_de, 3)).indices
            # ok_nums3 = 0
            # for i in range(en_top1.shape[0]):
            #     if en_top1[i] in de_top3[i]:
            #         ok_nums3 += 1
            # top3_acc = ok_nums3 / en_top1.shape[0]

            
            g_loss = de_vit_loss

        losses = {
            'loss': g_loss.item(),
            'de_vit_loss' : de_vit_loss.item(),
            # 'bitwise_avg_err': bitwise_avg_err,
            # 'vit_acc' : vit_acc.item(),
            # 'top2_acc' : top2_acc,
            # 'top3_acc' : top3_acc,
           
        }
        return losses, images, wrap_images, stn_wrap_images, atten_score_de, gt_map
   
    def get_rand_transform_matrix(self, image_size, d, batch_size):
        d = 10
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(0, d)     # Top left corner, top
            tl_y = random.uniform(0, d)    # Top left corner, left
            bl_x = random.uniform(0, d)   # Bot left corner, bot
            bl_y = random.uniform(-d, 0)    # Bot left corner, left
            tr_x = random.uniform(-d, 0)     # Top right corner, top
            tr_y = random.uniform(0, d)   # Top right corner, right
            br_x = random.uniform(-d, 0)  # Bot right corner, bot
            br_y = random.uniform(-d, 0)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")
            
            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms
    


    def to_stirng(self):
        return '{}\n{}'.format(str(self.stn_vit), str(self.stn_vit))
    
    def getDeVit(self):
        return self.de_vit




batch_size = 40

experiment_name = 'frame_vit_wrapstnfixed_ytd_dwt_blur_A2B2C2D1E2F1G1_fenkuai32_vitnostnnocnn_blurnoisecolor' 


if torch.cuda.is_available():
    device = torch.device('cuda') 
else:
    device = torch.device('cpu')

def get_data_loaders_vit():
   
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomCrop((384, 384), pad_if_needed=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder("../flickr/train/", data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size, shuffle=True,
                                               num_workers=4)

    validation_images = datasets.ImageFolder("../flickr/val/", data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size,
                                                    shuffle=True, num_workers=4)

    return train_loader, validation_loader

def save_checkpoint(model: DeVit, experiment_name: str, epoch: int, checkpoint_folder: str):
    """ Saves a checkpoint at the end of an epoch. """
    if not os.path.exists(checkpoint_folder):
        os.makedirs(checkpoint_folder)

    checkpoint_filename = f'{experiment_name}--epoch-{epoch}.pyt'
    checkpoint_filename = os.path.join(checkpoint_folder, checkpoint_filename)
    logging.info('Saving checkpoint to {}'.format(checkpoint_filename))
    checkpoint = {
        'de-vit-model': model.de_vit.state_dict(),
        'de-vit-optim': model.de_vit_optimizer.state_dict(),
        'epoch': epoch
    }
    torch.save(checkpoint, checkpoint_filename)
    logging.info('Saving checkpoint done.')

def model_from_checkpoint(hidden_net: DeVit, checkpoint):
    """ Restores the hidden_net object from a checkpoint object """
    hidden_net.de_vit.load_state_dict(checkpoint['de-vit-model'])
    hidden_net.de_vit_optimizer.load_state_dict(checkpoint['de-vit-optim'])


from easydict import EasyDict
import yaml
args = None
with open('./model/setting.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

def continue_train(model:DeVit):
    print('start')
    logging.info('start continue training !')
    train_data, val_data = get_data_loaders_vit()
    file_count = len(train_data.dataset)
    if file_count % batch_size == 0:
        steps_in_epoch = file_count // batch_size
    else:
        steps_in_epoch = file_count // batch_size + 1

    print_each = 10
    epochs_to_save = 2
    images_to_save = 8
    saved_images_size = (384, 384)

    last_checkpoint_file = "runs/"+experiment_name+"/checkpoints/"+experiment_name+"--epoch-132.pyt"   
    checkpoint = torch.load(last_checkpoint_file)
    start_epoch = checkpoint['epoch'] + 1
    model_from_checkpoint(model, checkpoint=checkpoint)

    for epoch in range(start_epoch, 50000):
        training_losses = defaultdict(AverageMeter)
        epoch_start = time.time()
        global_step = None
        step = 1
        for image, _ in train_data:
            image = image.to(device)
            pos_index = torch.randint(0, 9*9, size=(image.shape[0],)).cuda()
            losses, new_images, max_atten_score_de, atten_score_de, gt_map = model.train_on_batch([image, pos_index], args)

            for name, loss in losses.items():
                training_losses[name].update(loss)
            if step % print_each == 0 or step == steps_in_epoch:
                # print(losses)
                logging.info(
                    'Epoch: {}/{} Step: {}/{}'.format(epoch, 50000, step, steps_in_epoch))
                u.log_progress(training_losses)
                if step == 20:
                    save_images_with_middle(original_images=image[:images_to_save, :, :, :].cpu(),
                                wrap_image = new_images[:images_to_save, :, :, :].cpu(),
                                stn_wrap_image = new_images[:images_to_save, :, :, :].cpu(),
                                gt_heatmap=gt_map[:images_to_save, :, :],
                                de_heatmap=atten_score_de[:images_to_save, :, :],
                                epoch=str(epoch)+"_train",
                                folder="runs/"+experiment_name+"/images/",
                                resize_to=saved_images_size)
                    logging.info(str(gt_map[0]))
                    logging.info(str(atten_score_de[0]))
                logging.info('-' * 40)
            step += 1
        if epoch % epochs_to_save == 0:
            save_checkpoint(model, experiment_name, epoch, os.path.join('runs', experiment_name, 'checkpoints'))

        train_duration = time.time() - epoch_start
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))
        logging.info('-' * 40)

        validation_losses = defaultdict(AverageMeter)
        logging.info('Running validation for epoch {}/{}'.format(epoch, 5000))
        for image, _ in val_data:
            image = image.to(device)
            pos_index = torch.randint(0, 9*9, size=(image.shape[0],)).cuda()
            losses, images, wrap_images, stn_wrap_images, atten_score_de, gt_map = model.validate_on_batch([image, pos_index], args)

            for name, loss in losses.items():
                validation_losses[name].update(loss)
            
            save_images_with_middle(original_images=image[:images_to_save, :, :, :].cpu(),
                                wrap_image = images[:images_to_save, :, :, :].cpu(),
                                stn_wrap_image = images[:images_to_save, :, :, :].cpu(),
                                gt_heatmap=gt_map[:images_to_save, :, :],
                                de_heatmap=atten_score_de[:images_to_save, :, :],
                                epoch=str(epoch),
                                folder="runs/"+experiment_name+"/images/",
                                resize_to=saved_images_size)
        u.log_progress(validation_losses)
        logging.info('-' * 40)




def train(model: DeVit):
    print('start')
    logging.info('start training !')
    train_data, val_data = get_data_loaders_vit()
    file_count = len(train_data.dataset)
    if file_count % batch_size == 0:
        steps_in_epoch = file_count // batch_size
    else:
        steps_in_epoch = file_count // batch_size + 1

    print_each = 10
    epochs_to_save = 2
    images_to_save = 8
    saved_images_size = (384, 384)

    save_checkpoint(model, experiment_name, 0, os.path.join('runs', experiment_name, 'checkpoints'))
    if not os.path.exists("runs/"+experiment_name+"/images/"):
        os.makedirs("runs/"+experiment_name+"/images/")

    for epoch in range(1, 50000):
        training_losses = defaultdict(AverageMeter)
        epoch_start = time.time()
        global_step = None
        step = 1
        for image, _ in train_data:
            image = image.to(device)
            pos_index = torch.randint(0, 9*9, size=(image.shape[0],)).cuda()
            losses, new_images, max_atten_score_de, atten_score_de, gt_map = model.train_on_batch([image, pos_index], args)

            for name, loss in losses.items():
                training_losses[name].update(loss)
            if step % print_each == 0 or step == steps_in_epoch:
                # print(losses)
                logging.info(
                    'Epoch: {}/{} Step: {}/{}'.format(epoch, 50000, step, steps_in_epoch))
                u.log_progress(training_losses)
                if step == 20:
                    save_images_with_middle(original_images=image[:images_to_save, :, :, :].cpu(),
                                wrap_image = new_images[:images_to_save, :, :, :].cpu(),
                                stn_wrap_image = new_images[:images_to_save, :, :, :].cpu(),
                                gt_heatmap=gt_map[:images_to_save, :, :],
                                de_heatmap=atten_score_de[:images_to_save, :, :],
                                epoch=str(epoch)+"_train",
                                folder="runs/"+experiment_name+"/images/",
                                resize_to=saved_images_size)
                    logging.info(str(gt_map[0]))
                    logging.info(str(atten_score_de[0]))
                logging.info('-' * 40)
            step += 1
        if epoch % epochs_to_save == 0:
            save_checkpoint(model, experiment_name, epoch, os.path.join('runs', experiment_name, 'checkpoints'))

        train_duration = time.time() - epoch_start
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))
        logging.info('-' * 40)

        validation_losses = defaultdict(AverageMeter)
        logging.info('Running validation for epoch {}/{}'.format(epoch, 5000))
        for image, _ in val_data:
            image = image.to(device)
            pos_index = torch.randint(0, 9*9, size=(image.shape[0],)).cuda()
            losses, images, wrap_images, stn_wrap_images, atten_score_de, gt_map = model.validate_on_batch([image, pos_index], args)

            for name, loss in losses.items():
                validation_losses[name].update(loss)
            
            save_images_with_middle(original_images=image[:images_to_save, :, :, :].cpu(),
                                wrap_image = images[:images_to_save, :, :, :].cpu(),
                                stn_wrap_image = images[:images_to_save, :, :, :].cpu(),
                                gt_heatmap=gt_map[:images_to_save, :, :],
                                de_heatmap=atten_score_de[:images_to_save, :, :],
                                epoch=str(epoch),
                                folder="runs/"+experiment_name+"/images/",
                                resize_to=saved_images_size)
        u.log_progress(validation_losses)
        logging.info('-' * 40)


if __name__ == '__main__':
    model = DeVit()
    # train(model)
    continue_train(model) 