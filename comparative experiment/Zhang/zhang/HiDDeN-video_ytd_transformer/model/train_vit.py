from email import utils
import numpy as np
# from sympy import N
import torch
import torch.nn as nn

import os
import sys
sys.path.append(os.path.join(os.path.abspath(__file__).split('HiDDeN')[0], 'HiDDeN'))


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

import random

import torchgeometry
from model.vit import ViT_Encoder, ViT_Decoder

from model.transform_net import transform_net

from einops import rearrange, repeat

from typing import Union, Optional, List, Tuple, Text, BinaryIO
import math

from PIL import Image, ImageOps

@torch.no_grad()
def make_grid(
    tensor: Union[torch.Tensor, List[torch.Tensor]],
    nrow: int = 8,
    padding: int = 2,
    normalize: bool = False,
    value_range: Optional[Tuple[int, int]] = None,
    scale_each: bool = False,
    pad_value: int = 0,
    **kwargs
) -> torch.Tensor:
    """Make a grid of images.

    Args:
        tensor (Tensor or list): 4D mini-batch Tensor of shape (B x C x H x W)
            or a list of images all of the same size.
        nrow (int, optional): Number of images displayed in each row of the grid.
            The final grid size is ``(B / nrow, nrow)``. Default: ``8``.
        padding (int, optional): amount of padding. Default: ``2``.
        normalize (bool, optional): If True, shift the image to the range (0, 1),
            by the min and max values specified by :attr:`range`. Default: ``False``.
        value_range (tuple, optional): tuple (min, max) where min and max are numbers,
            then these numbers are used to normalize the image. By default, min and max
            are computed from the tensor.
        scale_each (bool, optional): If ``True``, scale each image in the batch of
            images separately rather than the (min, max) over all images. Default: ``False``.
        pad_value (float, optional): Value for the padded pixels. Default: ``0``.

    Example:
        See this notebook `here <https://gist.github.com/anonymous/bf16430f7750c023141c562f3e9f2a91>`_

    """
    if not (torch.is_tensor(tensor) or
            (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(f'tensor or list of tensors expected, got {type(tensor)}')

    if "range" in kwargs.keys():
        warning = "range will be deprecated, please use value_range instead."
        # warnings.warn(warning)
        value_range = kwargs["range"]

    # if list of tensors, convert to a 4D mini-batch Tensor
    if isinstance(tensor, list):
        tensor = torch.stack(tensor, dim=0)

    if tensor.dim() == 2:  # single image H x W
        tensor = tensor.unsqueeze(0)
    if tensor.dim() == 3:  # single image
        if tensor.size(0) == 1:  # if single-channel, convert to 3-channel
            tensor = torch.cat((tensor, tensor, tensor), 0)
        tensor = tensor.unsqueeze(0)

    if tensor.dim() == 4 and tensor.size(1) == 1:  # single-channel images
        tensor = torch.cat((tensor, tensor, tensor), 1)

    if normalize is True:
        tensor = tensor.clone()  # avoid modifying tensor in-place
        if value_range is not None:
            assert isinstance(value_range, tuple), \
                "value_range has to be a tuple (min, max) if specified. min and max are numbers"

        def norm_ip(img, low, high):
            img.clamp_(min=low, max=high)
            img.sub_(low).div_(max(high - low, 1e-5))

        def norm_range(t, value_range):
            if value_range is not None:
                norm_ip(t, value_range[0], value_range[1])
            else:
                norm_ip(t, float(t.min()), float(t.max()))

        if scale_each is True:
            for t in tensor:  # loop over mini-batch dimension
                norm_range(t, value_range)
        else:
            norm_range(tensor, value_range)

    if tensor.size(0) == 1:
        return tensor.squeeze(0)

    # make the mini-batch of images into a grid
    nmaps = tensor.size(0)
    xmaps = min(nrow, nmaps)
    ymaps = int(math.ceil(float(nmaps) / xmaps))
    height, width = int(tensor.size(2) + padding), int(tensor.size(3) + padding)
    num_channels = tensor.size(1)
    grid = tensor.new_full((num_channels, height * ymaps + padding, width * xmaps + padding), pad_value)
    k = 0
    for y in range(ymaps):
        for x in range(xmaps):
            if k >= nmaps:
                break
            # Tensor.copy_() is a valid method but seems to be missing from the stubs
            # https://pytorch.org/docs/stable/tensors.html#torch.Tensor.copy_
            grid.narrow(1, y * height + padding, height - padding).narrow(  # type: ignore[attr-defined]
                2, x * width + padding, width - padding
            ).copy_(tensor[k])
            k = k + 1
    return grid

def save_images_with_middle(images, encoded_images, noised_images, epoch, folder, resize_to=None):
    
    images = images[:, :, :, :].cpu()
    encoded_images = encoded_images[:, :, :, :].cpu()
    noised_images = noised_images[:, :, :, :].cpu()
    
    images = (images + 1) / 2
    encoded_images = (encoded_images + 1) / 2
    noised_images = (noised_images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)
        encoded_images = F.interpolate(encoded_images, size=resize_to)
        noised_images = F.interpolate(noised_images, size=resize_to)
    
    stacked_images = torch.cat([images, encoded_images, noised_images], dim=0)
    filename = os.path.join(folder, 'epoch-{}.png'.format(epoch))
    # torchvision.utils.save_image(stacked_images, filename, images.shape[0], normalize=False)

    grid = make_grid(stacked_images)
    # Add 0.5 after unnormalizing to [0, 255] to round to nearest integer
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    im = Image.fromarray(ndarr)
    im.save(filename)


from easydict import EasyDict
import yaml
args = None
with open('./model/setting.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

class VITEncoderDecoder(nn.Module):
   
    def __init__(self):

        super(VITEncoderDecoder, self).__init__()
        self.encoder = ViT_Encoder(
            image_size = 128,
            message_len=100,
            t=10,
            patch_size = 8,
            dim = None,
            depth = 6,
            heads = 16,
            mlp_dim = None,
            dropout = 0.1,
            emb_dropout = 0.1
        )

        self.decoder = ViT_Decoder(
            image_size = 128,
            message_len=100,
            t=10,
            patch_size = 8,
            dim = None,
            depth = 6,
            heads = 16,
            mlp_dim = None,
            dropout = 0.1,
            emb_dropout = 0.1
        )

        self.tn = transform_net

    def forward(self, image, message, args = None, global_step = 1111):
        encoded_image = self.encoder(image, message)
    
        noised_image = encoded_image
        times = noised_image.shape[1]

        noised_image = rearrange(noised_image, 'b t c h w -> (b t) c h w')
        noised_image = self.tn(encoded_image=noised_image, args=args, global_step=global_step)
        noised_image = rearrange(noised_image, '(b t) c h w -> b t c h w', t=times)
       
        decoded_message = self.decoder(noised_image)
        return encoded_image, noised_image, decoded_message


class TrainVITEncoderDecoder:
    def __init__(self, device):
       
        super(TrainVITEncoderDecoder, self).__init__()

        self.vit_encoder_decoder = VITEncoderDecoder().to(device)
        
        self.vit_encoder_decoder_optimizer = torch.optim.Adam(self.vit_encoder_decoder.parameters(), lr=1e-6)

        self.nll_loss = nn.NLLLoss()

        self.mse_loss = nn.MSELoss().to(device)

        self.cross_entropy = nn.BCELoss().to(device)

        self.lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)

    def train_on_batch(self, batch: list, args=None):
       
        images, messages = batch
      
        b = images.shape[0]

        self.vit_encoder_decoder.train()
        with torch.enable_grad():

            encoded_images, noised_images, decoded_messages = self.vit_encoder_decoder(images, messages, args=args)
          
            self.vit_encoder_decoder_optimizer.zero_grad()

            images = rearrange(images, 'b t c h w -> (b t) c h w')
            encoded_images = rearrange(encoded_images, 'b t c h w -> (b t) c h w')
            lpips_loss = torch.mean(self.lpips_alex(images, encoded_images))
            mse_loss = self.mse_loss(images, encoded_images)
            encoded_images = rearrange(encoded_images, '(b t) c h w -> b t c h w', b=b)
            

            dec_loss = self.cross_entropy(decoded_messages, messages)

            g_loss = 4.0*lpips_loss + 2.0*mse_loss + 2.0*dec_loss

            g_loss.backward()
            self.vit_encoder_decoder_optimizer.step()

        bitwise_err, _ = get_secret_acc(secret_true=messages, secret_pred=decoded_messages)

        losses = {
            'loss': g_loss.item(),
            'mse_loss' : mse_loss.item(),
            'lpips_loss': lpips_loss.item(),
            'dec_loss' : dec_loss.item(),
            'bitwise_err' : bitwise_err,
        }
        return losses, encoded_images, noised_images
    

    def to_stirng(self):
        return '{}\n{}'.format(str(self.stn_vit), str(self.stn_vit))





batch_size = 40
times = 10
message_len = 100


if torch.cuda.is_available():
    device = torch.device('cuda:1') 
else:
    device = torch.device('cpu')

def get_data_loaders_vit():
   
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomCrop((128, 128), pad_if_needed=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.CenterCrop((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder("../flickr/train/", data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size*times, shuffle=True,
                                               num_workers=4)

    validation_images = datasets.ImageFolder("../flickr/val/", data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size*times,
                                                    shuffle=True, num_workers=4)

    return train_loader, validation_loader

def save_checkpoint(model: TrainVITEncoderDecoder, experiment_name: str, epoch: int, checkpoint_folder: str):
    """ Saves a checkpoint at the end of an epoch. """
    if not os.path.exists(checkpoint_folder):
        os.makedirs(checkpoint_folder)

    checkpoint_filename = f'{experiment_name}--epoch-{epoch}.pyt'
    checkpoint_filename = os.path.join(checkpoint_folder, checkpoint_filename)
    logging.info('Saving checkpoint to {}'.format(checkpoint_filename))
    checkpoint = {
        'vit-encoder-decoder-model': model.vit_encoder_decoder.state_dict(),
        'vit-encoder-decoder-optim': model.vit_encoder_decoder_optimizer.state_dict(),
        'epoch': epoch
    }
    torch.save(checkpoint, checkpoint_filename)
    logging.info('Saving checkpoint done.')

    epoch_todelete = epoch - 2
    checkpoint_filename_todelete = f'{experiment_name}--epoch-{epoch_todelete}.pyt'
    checkpoint_filename_todelete = os.path.join(checkpoint_folder, checkpoint_filename_todelete)
    if os.path.exists(checkpoint_filename_todelete):
        os.remove(checkpoint_filename_todelete)

def model_from_checkpoint(net: TrainVITEncoderDecoder, checkpoint):
    """ Restores the hidden_net object from a checkpoint object """
    net.vit_encoder_decoder.load_state_dict(checkpoint['vit-encoder-decoder-model'])
    net.vit_encoder_decoder_optimizer.load_state_dict(checkpoint['vit-encoder-decoder-optim'])


def train(model: TrainVITEncoderDecoder, last_checkpoint_file=None, experiment_name=None):
    print('start')
    logging.info('start training !')
    train_data, val_data = get_data_loaders_vit()
    file_count = len(train_data.dataset)
    if file_count % batch_size == 0:
        steps_in_epoch = file_count // batch_size
    else:
        steps_in_epoch = file_count // batch_size + 1

    print_each = 10
    # epochs_to_save = 5
    images_to_save = 8
    saved_images_size = (128, 128)

    start_epoch = 1
    if last_checkpoint_file != None:
        checkpoint = torch.load(last_checkpoint_file)
        start_epoch = checkpoint['epoch'] + 1
        model_from_checkpoint(model, checkpoint=checkpoint)
    else:
        pass

    if not os.path.exists("runs/"+experiment_name+"/images/"):
        os.makedirs("runs/"+experiment_name+"/images/")


    for epoch in range(start_epoch, 50000):
        training_losses = defaultdict(AverageMeter)
        epoch_start = time.time()
        global_step = None
        step = 1
        for image, _ in train_data:
            image = image.to(device)
            image = rearrange(image, '(b t) c h w -> b t c h w', t=times)
            messages = torch.Tensor(np.random.choice([0, 0, 1, 1], (image.shape[0], message_len))).to(device)
            
            losses, encoded_images, noised_images = model.train_on_batch([image, messages], args)

            for name, loss in losses.items():
                training_losses[name].update(loss)

            if epoch%5==0:
                save_images_with_middle(image.cpu()[0, :images_to_save, :, :, :],
                                  encoded_images[0, :images_to_save, :, :, :].cpu(),
                                  noised_images[0, :images_to_save, :, :, :].cpu(),
                                  epoch,
                                  os.path.join('runs', experiment_name, 'images'), resize_to=saved_images_size)

            if step % print_each == 0 or step == steps_in_epoch:
                # print(losses)
                logging.info(
                    'Epoch: {}/{} Step: {}/{}'.format(epoch, 50000, step, steps_in_epoch))
                u.log_progress(training_losses)
                logging.info('-' * 40)
            step += 1
   
        save_checkpoint(model, experiment_name, epoch, os.path.join('runs', experiment_name, 'checkpoints'))
        
        train_duration = time.time() - epoch_start
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))
        logging.info('-' * 40)


if __name__ == '__main__':
    model = TrainVITEncoderDecoder(device=device)

    experiment_name = 'video_ytd_transformer_b40_m100_t10_withnoise'
    last_checkpoint_file = "runs/"+experiment_name+"/checkpoints/"+experiment_name+"--epoch-1502.pyt"

    train(model, last_checkpoint_file=last_checkpoint_file, experiment_name=experiment_name)