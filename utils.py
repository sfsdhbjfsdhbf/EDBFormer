from matplotlib import image
import numpy as np
import os
import re
import csv
import time
import pickle
import logging
import cv2

import torch
from torchvision import datasets, transforms
import torchvision.utils
from torch.utils import data
import torch.nn.functional as F

import seaborn as sns
import matplotlib.pyplot as plt

from einops import rearrange, repeat


from options import HiDDenConfiguration, TrainingOptions
from model.hidden import Hidden

from PIL import Image, ImageOps


def image_to_tensor(image):
    """
    Transforms a numpy-image into torch tensor
    :param image: (batch_size x height x width x channels) uint8 array
    :return: (batch_size x channels x height x width) torch tensor in range [-1.0, 1.0]
    """
    image_tensor = torch.Tensor(image)
    image_tensor.unsqueeze_(0)
    image_tensor = image_tensor.permute(0, 3, 1, 2)
    image_tensor = image_tensor / 127.5 - 1
    return image_tensor


def tensor_to_image(tensor):
    """
    Transforms a torch tensor into numpy uint8 array (image)
    :param tensor: (batch_size x channels x height x width) torch tensor in range [-1.0, 1.0]
    :return: (batch_size x height x width x channels) uint8 array
    """
    image = tensor.permute(0, 2, 3, 1).cpu().numpy()
    image = (image + 1) * 127.5
    return np.clip(image, 0, 255).astype(np.uint8)



def save_images_nolyone(original_images, epoch, folder, resize_to=None):
    images = original_images[:original_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)

    stacked_images = torch.cat([images], dim=0)
    filename = os.path.join(folder, '{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)

def save_images_for_encode(original_images, encoded_images, epoch, folder, resize_to=None):
    images = original_images[:original_images.shape[0], :, :, :].cpu()
    encoded_images = encoded_images[:encoded_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2
    encoded_images = (encoded_images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)
        encoded_images = F.interpolate(encoded_images, size=resize_to)

    stacked_images = torch.cat([(encoded_images - images) * 10.0], dim=0)
    filename = os.path.join(folder, '{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)


import os
import torch
import torchvision
import torch.nn.functional as F

def save_images(original_images, watermarked_images, epoch, folder, resize_to=None):
    # 确保文件夹存在
    if not os.path.exists(folder):
        os.makedirs(folder)

    # 将图像移至 CPU
    original_images = original_images.cpu()
    watermarked_images = watermarked_images.cpu()

    # 如果需要，调整图像大小
    if resize_to is not None:
        original_images = F.interpolate(original_images, size=resize_to)
        watermarked_images = F.interpolate(watermarked_images, size=resize_to)

    # 获取批次中的第一张图像
    orig_img = original_images[0:1]
    watermarked_img = watermarked_images[0:1]

    # 生成文件名
    orig_filename = os.path.join(folder, f'epoch-{epoch}_batch-1_original.png')
    watermarked_filename = os.path.join(folder, f'epoch-{epoch}_batch-1_watermarked.png')

    # 保存原始图像
    torchvision.utils.save_image(orig_img, orig_filename, nrow=1, normalize=False)

    # 保存水印图像
    torchvision.utils.save_image(watermarked_img, watermarked_filename, nrow=1, normalize=False)


def save_images_with_middle(original_images, watermarked_images, middle_images, noised_images, w_image_temp, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w, epoch, folder, resize_to=None):

    images = original_images[:original_images.shape[0], :, :, :].cpu()
    watermarked_images = watermarked_images[:watermarked_images.shape[0], :, :, :].cpu()
    middle_images = middle_images[:middle_images.shape[0], :, :, :].cpu()
    noised_images = noised_images[:noised_images.shape[0], :, :, :].cpu()
    if w_image_temp != None:
        w_image_temp = w_image_temp[:w_image_temp.shape[0], :, :, :].cpu()
    wrap_noised_image = wrap_noised_image[:wrap_noised_image.shape[0], :, :, :].cpu()
    stn_wrap_noised_image = stn_wrap_noised_image[:stn_wrap_noised_image.shape[0], :, :, :].cpu()

    y_dct_atten_w = y_dct_atten_w.squeeze(-1).squeeze(-1)
    y_dct_atten_w = rearrange(y_dct_atten_w, 'b (h w) -> b h w', h=8, w=8)
    y_dct_atten_w = y_dct_atten_w.unsqueeze(1)
    y_dct_atten_w = y_dct_atten_w.expand(y_dct_atten_w.shape[0], 3, y_dct_atten_w.shape[2], y_dct_atten_w.shape[3])


    images = (images + 1) / 2
    watermarked_images = (watermarked_images + 1) / 2
    middle_images = (middle_images + 1) / 2
    noised_images = (noised_images + 1) / 2
    wrap_noised_image = (wrap_noised_image + 1) / 2
    stn_wrap_noised_image = (stn_wrap_noised_image + 1) / 2

    if resize_to is not None:

        images = F.interpolate(images, size=resize_to)
        watermarked_images = F.interpolate(watermarked_images, size=resize_to)
        middle_images = F.interpolate(middle_images, size=resize_to)
        noised_images = F.interpolate(noised_images, size=resize_to)
        if w_image_temp != None:
            w_image_temp = F.interpolate(w_image_temp, size=resize_to)
        wrap_noised_image = F.interpolate(wrap_noised_image, size=resize_to)
        stn_wrap_noised_image = F.interpolate(stn_wrap_noised_image, size=resize_to)

        y_dct_atten_w = F.interpolate(y_dct_atten_w, size=resize_to)

    if w_image_temp != None:
        stacked_images = torch.cat([images, middle_images, w_image_temp, watermarked_images, 10.0 * (watermarked_images - images),
                                    noised_images, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w], dim=0)
    else:
        stacked_images = torch.cat([images, middle_images, watermarked_images, 10.0 * (watermarked_images - images),
                                    noised_images, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w], dim=0)
        # stacked_images = torch.cat([images], dim=0)
    filename = os.path.join(folder, 'epoch-{}.png'.format(epoch))
    # print(stacked_images.shape)

    grid = make_grid(stacked_images)
    # Add 0.5 after unnormalizing to [0, 255] to round to nearest integer
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    im = Image.fromarray(ndarr)
    im.save(filename)
   


def sorted_nicely(l):
    """ Sort the given iterable in the way that humans expect."""
    convert = lambda text: int(text) if text.isdigit() else text
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)


def last_checkpoint_from_folder(folder: str):
    last_file = sorted_nicely(os.listdir(folder))[-1]
    last_file = os.path.join(folder, last_file)
    return last_file


def save_checkpoint(model: Hidden, experiment_name: str, epoch: int, checkpoint_folder: str):
    """ Saves a checkpoint at the end of an epoch. """
    if not os.path.exists(checkpoint_folder):
        os.makedirs(checkpoint_folder)

    checkpoint_filename = f'{experiment_name}--epoch-{epoch}.pyt'
    checkpoint_filename = os.path.join(checkpoint_folder, checkpoint_filename)
    logging.info('Saving checkpoint to {}'.format(checkpoint_filename))
    checkpoint = {
        'enc-dec-model': model.encoder_decoder.state_dict(),
        'enc-dec-optim': model.optimizer_enc_dec.state_dict(),
        'discrim-model': model.discriminator.state_dict(),
        'discrim-optim': model.optimizer_discrim.state_dict(),
        'epoch': epoch
    }
    torch.save(checkpoint, checkpoint_filename)
    logging.info('Saving checkpoint done.')

    epoch_todelete = epoch - 10
    checkpoint_filename_todelete = f'{experiment_name}--epoch-{epoch_todelete}.pyt'
    checkpoint_filename_todelete = os.path.join(checkpoint_folder, checkpoint_filename_todelete)
    if os.path.exists(checkpoint_filename_todelete):
        os.remove(checkpoint_filename_todelete)


# def load_checkpoint(hidden_net: Hidden, options: Options, this_run_folder: str):
def load_last_checkpoint(checkpoint_folder):
    """ Load the last checkpoint from the given folder """
    last_checkpoint_file = last_checkpoint_from_folder(checkpoint_folder)
    checkpoint = torch.load(last_checkpoint_file)

    return checkpoint, last_checkpoint_file


def model_from_checkpoint(hidden_net, checkpoint):
    """ Restores the hidden_net object from a checkpoint object """
    hidden_net.encoder_decoder.load_state_dict(checkpoint['enc-dec-model'])
    hidden_net.optimizer_enc_dec.load_state_dict(checkpoint['enc-dec-optim'])
    hidden_net.discriminator.load_state_dict(checkpoint['discrim-model'])
    hidden_net.optimizer_discrim.load_state_dict(checkpoint['discrim-optim'])


def load_options(options_file_name) -> (TrainingOptions, HiDDenConfiguration, dict):
    """ Loads the training, model, and noise configurations from the given folder """
    with open(os.path.join(options_file_name), 'rb') as f:
        train_options = pickle.load(f)
        noise_config = pickle.load(f)
        hidden_config = pickle.load(f)
        # for backward-capability. Some models were trained and saved before .enable_fp16 was added
        if not hasattr(hidden_config, 'enable_fp16'):
            setattr(hidden_config, 'enable_fp16', False)

    return train_options, hidden_config, noise_config


def get_data_loaders(hidden_config: HiDDenConfiguration, train_options: TrainingOptions):
    """ Get torch data loaders for training and validation. The data loaders take a crop of the image,
    transform it into tensor, and normalize it."""
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomCrop((hidden_config.H, hidden_config.W), pad_if_needed=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.CenterCrop((hidden_config.H, hidden_config.W)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder(train_options.train_folder, data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=train_options.batch_size, shuffle=True,num_workers=4
                                               )

    validation_images = datasets.ImageFolder(train_options.validation_folder, data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=train_options.batch_size,num_workers=4,shuffle=True
                                                    )

    return train_loader, validation_loader


def log_progress(losses_accu):
    log_print_helper(losses_accu, logging.info)


def print_progress(losses_accu):
    log_print_helper(losses_accu, print)


def log_print_helper(losses_accu, log_or_print_func):
    max_len = max([len(loss_name) for loss_name in losses_accu])
    for loss_name, loss_value in losses_accu.items():
        log_or_print_func(loss_name.ljust(max_len + 4) + '{:.4f}'.format(loss_value.avg))


def create_folder_for_run(runs_folder, experiment_name):
    if not os.path.exists(runs_folder):
        os.makedirs(runs_folder)

    this_run_folder = os.path.join(runs_folder, f'{experiment_name} {time.strftime("%Y.%m.%d--%H-%M-%S")}')

    os.makedirs(this_run_folder)
    os.makedirs(os.path.join(this_run_folder, 'checkpoints'))
    os.makedirs(os.path.join(this_run_folder, 'images'))

    return this_run_folder


def write_losses(file_name, losses_accu, epoch, duration):
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if epoch == 1:
            row_to_write = ['epoch'] + [loss_name.strip() for loss_name in losses_accu.keys()] + ['duration']
            writer.writerow(row_to_write)
        row_to_write = [epoch] + ['{:.4f}'.format(loss_avg.avg) for loss_avg in losses_accu.values()] + [
            '{:.0f}'.format(duration)]
        writer.writerow(row_to_write)

from typing import Union, Optional, List, Tuple, Text, BinaryIO
import math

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