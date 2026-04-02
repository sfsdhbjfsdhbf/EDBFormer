import os
import random
from contextlib import contextmanager
import torch
import numpy as np
import torchvision
import torch.nn.functional as F

from torchvision import datasets, transforms




import torch
from torchvision import transforms
from PIL import Image
import random


def random_dynamic_crop_rect_tensor(batch_tensor, min_width, max_width, min_height, max_height):
    """
    对 batch 的 Tensor 图像进行随机矩形裁剪，整个 batch 使用相同的裁剪尺寸
    Args:
        batch_tensor (torch.Tensor): 输入图像的 batch，形状为 [B, C, H, W]
        min_width (int): 裁剪区域的最小宽度
        max_width (int): 裁剪区域的最大宽度
        min_height (int): 裁剪区域的最小高度
        max_height (int): 裁剪区域的最大高度
    Returns:
        torch.Tensor: 裁剪后的 Tensor 图像，形状为 [B, C, crop_height, crop_width]
    """
    batch_size, channels, height, width = batch_tensor.shape

    # 随机生成一个统一的裁剪宽度和高度
    crop_width = random.randint(min_width, max_width)
    crop_height = random.randint(min_height, max_height)

    # 确保裁剪区域大小不超过原图的大小
    crop_width = min(crop_width, width)
    crop_height = min(crop_height, height)

    # 随机生成一个统一的左上角裁剪起点 (top, left)，对整个 batch 使用相同起点
    top = random.randint(0, height - crop_height)
    left = random.randint(0, width - crop_width)

    # 对整个 batch 使用相同的裁剪区域
    cropped_batch = batch_tensor[:, :, top:top + crop_height, left:left + crop_width]

    return cropped_batch



def get_data_loaders(train_folder,val_folder, batch_size):
    """ Get torch data loaders for training and validation. The data loaders take a crop of the image,
    transform it into tensor, and normalize it."""
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomCrop((128,128), pad_if_needed=True),
            transforms.ToTensor(),
        ]),
    'test': transforms.Compose([
        transforms.CenterCrop((128,128)),
        transforms.ToTensor(),
    ])
    }

    train_images = datasets.ImageFolder(train_folder, data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size, shuffle=True,
                                               num_workers=4,drop_last=True)

    validation_images = datasets.ImageFolder(val_folder, data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size,
                                                    shuffle=True, num_workers=4,drop_last=True)

    return train_loader,validation_loader




def save_images(original_images, watermarked_images, epoch, folder, resize_to=None, imgtype="enc"):
    images = original_images[:original_images.shape[0], :, :, :].cpu()
    watermarked_images = watermarked_images[:watermarked_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2
    watermarked_images = (watermarked_images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)
        watermarked_images = F.interpolate(watermarked_images, size=resize_to)

    stacked_images = torch.cat([images, watermarked_images], dim=0)
    filename = os.path.join(folder, 'epoch-{}-{}.png'.format(epoch, imgtype))
    torchvision.utils.save_image(stacked_images, filename)

def infiniteloop(dataloader, message_length ,device):
    while True:
        for x, _ in iter(dataloader):
            message = torch.Tensor(np.random.choice([0, 1], (x.shape[0], message_length))).to(device)
            x = x.to(device)
            yield x, message

@contextmanager
def module_no_grad(m: torch.nn.Module):
    requires_grad_dict = dict()
    for name, param in m.named_parameters():
        requires_grad_dict[name] = param.requires_grad
        param.requires_grad_(False)
    yield m
    for name, param in m.named_parameters():
        param.requires_grad_(requires_grad_dict[name])

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def ema(source, target, decay):
    source_dict = source.state_dict()
    target_dict = target.state_dict()
    for key in source_dict.keys():
        target_dict[key].data.copy_(
            target_dict[key].data * decay +
            source_dict[key].data * (1 - decay))