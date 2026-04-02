from matplotlib import image
import numpy as np
import os
import re
import csv
import time
import pickle
import logging
from PIL import Image, ImageOps
import torch
from torchvision import datasets, transforms
import torchvision.utils
from torch.utils import data
import torch.nn.functional as F
import torchvision.transforms.functional as TF






import cv2
import itertools
import numpy as np
import random
import torch
import torch.nn.functional as F
import torch.nn as nn

from PIL import Image, ImageOps
import matplotlib.pyplot as plt


def random_blur_kernel(probs, N_blur, sigrange_gauss, sigrange_line, wmin_line):
    N = N_blur
    coords = torch.from_numpy(np.stack(np.meshgrid(range(N_blur), range(N_blur), indexing='ij'), axis=-1)) - (
                0.5 * (N - 1))  # （7,7,2)
    manhat = torch.sum(torch.abs(coords), dim=-1)  # (7, 7)

    # nothing, default
    vals_nothing = (manhat < 0.5).float()  # (7, 7)

    # gauss
    sig_gauss = torch.rand(1)[0] * (sigrange_gauss[1] - sigrange_gauss[0]) + sigrange_gauss[0]
    vals_gauss = torch.exp(-torch.sum(coords ** 2, dim=-1) / 2. / sig_gauss ** 2)

    # line
    theta = torch.rand(1)[0] * 2. * np.pi
    v = torch.FloatTensor([torch.cos(theta), torch.sin(theta)])  # (2)
    dists = torch.sum(coords * v, dim=-1)  # (7, 7)

    sig_line = torch.rand(1)[0] * (sigrange_line[1] - sigrange_line[0]) + sigrange_line[0]
    w_line = torch.rand(1)[0] * (0.5 * (N - 1) + 0.1 - wmin_line) + wmin_line

    vals_line = torch.exp(-dists ** 2 / 2. / sig_line ** 2) * (manhat < w_line)  # (7, 7)

    # t = torch.rand(1)[0]
    # vals = vals_nothing
    # if t < (probs[0] + probs[1]):
    #     vals = vals_line
    # else:
    #     vals = vals
    # if t < probs[0]:
    #     vals = vals_gauss
    # else:
    #     vals = vals

    vals = vals_gauss

    v = vals / torch.sum(vals)  # 归一化 (7, 7)
    z = torch.zeros_like(v)
    f = torch.stack([v, z, z, z, v, z, z, z, v], dim=0).reshape([3, 3, N, N])
    return f


def get_rand_transform_matrix(image_size, d, batch_size):
    Ms = np.zeros((batch_size, 2, 3, 3))
    for i in range(batch_size):
        tl_x = random.uniform(-d, d)  # Top left corner, top
        tl_y = random.uniform(-d, d)  # Top left corner, left
        bl_x = random.uniform(-d, d)  # Bot left corner, bot
        bl_y = random.uniform(-d, d)  # Bot left corner, left
        tr_x = random.uniform(-d, d)  # Top right corner, top
        tr_y = random.uniform(-d, d)  # Top right corner, right
        br_x = random.uniform(-d, d)  # Bot right corner, bot
        br_y = random.uniform(-d, d)  # Bot right corner, right

        rect = np.array([
            [tl_x, tl_y],
            [tr_x + image_size, tr_y],
            [br_x + image_size, br_y + image_size],
            [bl_x, bl_y + image_size]], dtype="float32")

        dst = np.array([
            [0, 0],
            [image_size, 0],
            [image_size, image_size],
            [0, image_size]], dtype="float32")

        M = cv2.getPerspectiveTransform(rect, dst)
        M_inv = np.linalg.inv(M)
        Ms[i, 0, :, :] = M_inv
        Ms[i, 1, :, :] = M
    Ms = torch.from_numpy(Ms).float()

    return Ms


def get_rnd_brightness_torch(rnd_bri, rnd_hue, batch_size):
    rnd_hue = torch.FloatTensor(batch_size, 3, 1, 1).uniform_(-rnd_hue, rnd_hue)
    rnd_brightness = torch.FloatTensor(batch_size, 1, 1, 1).uniform_(-rnd_bri, rnd_bri)
    return rnd_hue + rnd_brightness


# reference: https://github.com/mlomnitz/DiffJPEG.git
y_table = np.array(
    [[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60,
                                        55], [14, 13, 16, 24, 40, 57, 69, 56],
     [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103,
                                        77], [24, 35, 55, 64, 81, 104, 113, 92],
     [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]],
    dtype=np.float32).T

y_table = nn.Parameter(torch.from_numpy(y_table))
c_table = np.empty((8, 8), dtype=np.float32)
c_table.fill(99)
c_table[:4, :4] = np.array([[17, 18, 24, 47], [18, 21, 26, 66],
                            [24, 26, 56, 99], [47, 66, 99, 99]]).T
c_table = nn.Parameter(torch.from_numpy(c_table))


# 1. RGB -> YCbCr
class rgb_to_ycbcr_jpeg(nn.Module):
    """ Converts RGB image to YCbCr
    Input:
        image(tensor): batch x 3 x height x width
    Outpput:
        result(tensor): batch x height x width x 3
    """

    def __init__(self):
        super(rgb_to_ycbcr_jpeg, self).__init__()
        matrix = np.array(
            [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5],
             [0.5, -0.418688, -0.081312]], dtype=np.float32).T
        self.shift = nn.Parameter(torch.tensor([0., 128., 128.]))
        self.matrix = nn.Parameter(torch.from_numpy(matrix))

    def forward(self, image):
        image = image.permute(0, 2, 3, 1)
        result = torch.tensordot(image, self.matrix, dims=1) + self.shift
        result.view(image.shape)
        return result


# 2. Chroma subsampling
class chroma_subsampling(nn.Module):
    """ Chroma subsampling on CbCv channels
    Input:
        image(tensor): batch x height x width x 3
    Output:
        y(tensor): batch x height x width
        cb(tensor): batch x height/2 x width/2
        cr(tensor): batch x height/2 x width/2
    """

    def __init__(self):
        super(chroma_subsampling, self).__init__()

    def forward(self, image):
        image_2 = image.permute(0, 3, 1, 2).clone()
        avg_pool = nn.AvgPool2d(kernel_size=2, stride=(2, 2),
                                count_include_pad=False)
        cb = avg_pool(image_2[:, 1, :, :].unsqueeze(1))
        cr = avg_pool(image_2[:, 2, :, :].unsqueeze(1))
        cb = cb.permute(0, 2, 3, 1)
        cr = cr.permute(0, 2, 3, 1)
        return image[:, :, :, 0], cb.squeeze(3), cr.squeeze(3)


# 3. Block splitting
class block_splitting(nn.Module):
    """ Splitting image into patches
    Input:
        image(tensor): batch x height x width
    Output:
        patch(tensor):  batch x h*w/64 x h x w
    """

    def __init__(self):
        super(block_splitting, self).__init__()
        self.k = 8

    def forward(self, image):
        height, width = image.shape[1:3]
        batch_size = image.shape[0]
        image_reshaped = image.view(batch_size, height // self.k, self.k, -1, self.k)
        image_transposed = image_reshaped.permute(0, 1, 3, 2, 4)
        return image_transposed.contiguous().view(batch_size, -1, self.k, self.k)


# 4. DCT
class dct_8x8(nn.Module):
    """ Discrete Cosine Transformation
    Input:
        image(tensor): batch x height x width
    Output:
        dcp(tensor): batch x height x width
    """

    def __init__(self):
        super(dct_8x8, self).__init__()
        tensor = np.zeros((8, 8, 8, 8), dtype=np.float32)
        for x, y, u, v in itertools.product(range(8), repeat=4):
            tensor[x, y, u, v] = np.cos((2 * x + 1) * u * np.pi / 16) * np.cos(
                (2 * y + 1) * v * np.pi / 16)
        alpha = np.array([1. / np.sqrt(2)] + [1] * 7)
        #
        self.tensor = nn.Parameter(torch.from_numpy(tensor).float())
        self.scale = nn.Parameter(torch.from_numpy(np.outer(alpha, alpha) * 0.25).float())

    def forward(self, image):
        image = image - 128
        result = self.scale * torch.tensordot(image, self.tensor, dims=2)
        result.view(image.shape)
        return result


# 5. Quantization
class y_quantize(nn.Module):
    """ JPEG Quantization for Y channel
    Input:
        image(tensor): batch x height x width
        rounding(function): rounding function to use
        factor(float): Degree of compression
    Output:
        image(tensor): batch x height x width
    """

    def __init__(self, rounding, factor=1):
        super(y_quantize, self).__init__()
        self.rounding = rounding
        self.factor = factor
        self.y_table = y_table

    def forward(self, image):
        image = image.float() / (self.y_table * self.factor)
        image = self.rounding(image)
        return image


class c_quantize(nn.Module):
    """ JPEG Quantization for CrCb channels
    Input:
        image(tensor): batch x height x width
        rounding(function): rounding function to use
        factor(float): Degree of compression
    Output:
        image(tensor): batch x height x width
    """

    def __init__(self, rounding, factor=1):
        super(c_quantize, self).__init__()
        self.rounding = rounding
        self.factor = factor
        self.c_table = c_table

    def forward(self, image):
        image = image.float() / (self.c_table * self.factor)
        image = self.rounding(image)
        return image


class compress_jpeg(nn.Module):
    """ Full JPEG compression algortihm
    Input:
        imgs(tensor): batch x 3 x height x width
        rounding(function): rounding function to use
        factor(float): Compression factor
    Ouput:
        compressed(dict(tensor)): batch x h*w/64 x 8 x 8
    """

    def __init__(self, rounding=torch.round, factor=1):
        super(compress_jpeg, self).__init__()
        self.l1 = nn.Sequential(
            rgb_to_ycbcr_jpeg(),
            chroma_subsampling()
        )
        self.l2 = nn.Sequential(
            block_splitting(),
            dct_8x8()
        )
        self.c_quantize = c_quantize(rounding=rounding, factor=factor)
        self.y_quantize = y_quantize(rounding=rounding, factor=factor)

    def forward(self, image):
        y, cb, cr = self.l1(image * 255)
        components = {'y': y, 'cb': cb, 'cr': cr}
        for k in components.keys():
            comp = self.l2(components[k])
            if k in ('cb', 'cr'):
                comp = self.c_quantize(comp)
            else:
                comp = self.y_quantize(comp)

            components[k] = comp

        return components['y'], components['cb'], components['cr']


# -5. Dequantization
class y_dequantize(nn.Module):
    """ Dequantize Y channel
    Inputs:
        image(tensor): batch x height x width
        factor(float): compression factor
    Outputs:
        image(tensor): batch x height x width
    """

    def __init__(self, factor=1):
        super(y_dequantize, self).__init__()
        self.y_table = y_table
        self.factor = factor

    def forward(self, image):
        return image * (self.y_table * self.factor)


class c_dequantize(nn.Module):
    """ Dequantize CbCr channel
    Inputs:
        image(tensor): batch x height x width
        factor(float): compression factor
    Outputs:
        image(tensor): batch x height x width
    """

    def __init__(self, factor=1):
        super(c_dequantize, self).__init__()
        self.factor = factor
        self.c_table = c_table

    def forward(self, image):
        return image * (self.c_table * self.factor)


# -4. Inverse DCT
class idct_8x8(nn.Module):
    """ Inverse discrete Cosine Transformation
    Input:
        dcp(tensor): batch x height x width
    Output:
        image(tensor): batch x height x width
    """

    def __init__(self):
        super(idct_8x8, self).__init__()
        alpha = np.array([1. / np.sqrt(2)] + [1] * 7)
        self.alpha = nn.Parameter(torch.from_numpy(np.outer(alpha, alpha)).float())
        tensor = np.zeros((8, 8, 8, 8), dtype=np.float32)
        for x, y, u, v in itertools.product(range(8), repeat=4):
            tensor[x, y, u, v] = np.cos((2 * u + 1) * x * np.pi / 16) * np.cos(
                (2 * v + 1) * y * np.pi / 16)
        self.tensor = nn.Parameter(torch.from_numpy(tensor).float())

    def forward(self, image):
        image = image * self.alpha
        result = 0.25 * torch.tensordot(image, self.tensor, dims=2) + 128
        result.view(image.shape)
        return result


# -3. Block joining
class block_merging(nn.Module):
    """ Merge pathces into image
    Inputs:
        patches(tensor) batch x height*width/64, height x width
        height(int)
        width(int)
    Output:
        image(tensor): batch x height x width
    """

    def __init__(self):
        super(block_merging, self).__init__()

    def forward(self, patches, height, width):
        k = 8
        batch_size = patches.shape[0]
        image_reshaped = patches.view(batch_size, height // k, width // k, k, k)
        image_transposed = image_reshaped.permute(0, 1, 3, 2, 4)
        return image_transposed.contiguous().view(batch_size, height, width)


# -2. Chroma upsampling
class chroma_upsampling(nn.Module):
    """ Upsample chroma layers
    Input:
        y(tensor): y channel image
        cb(tensor): cb channel
        cr(tensor): cr channel
    Ouput:
        image(tensor): batch x height x width x 3
    """

    def __init__(self):
        super(chroma_upsampling, self).__init__()

    def forward(self, y, cb, cr):
        def repeat(x, k=2):
            height, width = x.shape[1:3]
            x = x.unsqueeze(-1)
            x = x.repeat(1, 1, k, k)
            x = x.view(-1, height * k, width * k)
            return x

        cb = repeat(cb)
        cr = repeat(cr)

        return torch.cat([y.unsqueeze(3), cb.unsqueeze(3), cr.unsqueeze(3)], dim=3)


# -1: YCbCr -> RGB
class ycbcr_to_rgb_jpeg(nn.Module):
    """ Converts YCbCr image to RGB JPEG
    Input:
        image(tensor): batch x height x width x 3
    Outpput:
        result(tensor): batch x 3 x height x width
    """

    def __init__(self):
        super(ycbcr_to_rgb_jpeg, self).__init__()

        matrix = np.array(
            [[1., 0., 1.402], [1, -0.344136, -0.714136], [1, 1.772, 0]],
            dtype=np.float32).T
        self.shift = nn.Parameter(torch.tensor([0, -128., -128.]))
        self.matrix = nn.Parameter(torch.from_numpy(matrix))

    def forward(self, image):
        result = torch.tensordot(image + self.shift, self.matrix, dims=1)
        result.view(image.shape)
        return result.permute(0, 3, 1, 2)


class decompress_jpeg(nn.Module):
    """ Full JPEG decompression algortihm
    Input:
        compressed(dict(tensor)): batch x h*w/64 x 8 x 8
        rounding(function): rounding function to use
        factor(float): Compression factor
    Ouput:
        image(tensor): batch x 3 x height x width
    """

    def __init__(self, height, width, rounding=torch.round, factor=1):
        super(decompress_jpeg, self).__init__()
        self.c_dequantize = c_dequantize(factor=factor)
        self.y_dequantize = y_dequantize(factor=factor)
        self.idct = idct_8x8()
        self.merging = block_merging()
        self.chroma = chroma_upsampling()
        self.colors = ycbcr_to_rgb_jpeg()

        self.height, self.width = height, width

    def forward(self, y, cb, cr):
        components = {'y': y, 'cb': cb, 'cr': cr}
        for k in components.keys():
            if k in ('cb', 'cr'):
                comp = self.c_dequantize(components[k])
                height, width = int(self.height / 2), int(self.width / 2)
            else:
                comp = self.y_dequantize(components[k])
                height, width = self.height, self.width
            comp = self.idct(comp)
            components[k] = self.merging(comp, height, width)
            #
        image = self.chroma(components['y'], components['cb'], components['cr'])
        image = self.colors(image)

        image = torch.min(255 * torch.ones_like(image),
                          torch.max(torch.zeros_like(image), image))
        return image / 255


def diff_round(x):
    """ Differentiable rounding function
    Input:
        x(tensor)
    Output:
        x(tensor)
    """
    return torch.round(x) + (x - torch.round(x)) ** 3


def round_only_at_0(x):
    cond = (torch.abs(x) < 0.5).float()
    return cond * (x ** 3) + (1 - cond) * x


def quality_to_factor(quality):
    """ Calculate factor corresponding to quality
    Input:
        quality(float): Quality for jpeg compression
    Output:
        factor(float): Compression factor
    """
    if quality < 50:
        quality = 5000. / quality
    else:
        quality = 200. - quality * 2
    return quality / 100.


def jpeg_compress_decompress(image,
                             #  downsample_c=True,
                             rounding=round_only_at_0,
                             quality=None):
    # image_r = image * 255
    height, width = image.shape[2:4]
    # orig_height, orig_width = height, width
    # if height % 16 != 0 or width % 16 != 0:
    #     # Round up to next multiple of 16
    #     height = ((height - 1) // 16 + 1) * 16
    #     width = ((width - 1) // 16 + 1) * 16

    #     vpad = height - orig_height
    #     wpad = width - orig_width
    #     top = vpad // 2
    #     bottom = vpad - top
    #     left = wpad // 2
    #     right = wpad - left
    # #image = tf.pad(image, [[0, 0], [top, bottom], [left, right], [0, 0]], 'SYMMETRIC')
    # image = torch.pad(image, [[0, 0], [0, vpad], [0, wpad], [0, 0]], 'reflect')

    factor = quality_to_factor(quality)

    compress = compress_jpeg(rounding=rounding, factor=factor)
    decompress = decompress_jpeg(height, width, rounding=rounding, factor=factor)

    y, cb, cr = compress(image)
    recovered = decompress(y, cb, cr)

    return recovered


import torch
import numpy as np
import torch.nn.functional as F
from easydict import EasyDict
import yaml

def transform_net(encoded_image, args=None, global_step=1111, operation_type='blur'):
    # if not args:
    #     print("no args error !")
    #     return encoded_image
    # with open('setting.yaml', 'r') as f:
    #     args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    sh = encoded_image.size()
    h = encoded_image.shape[2]
    w = encoded_image.shape[3]
    args.batch_size = sh[0]
    ramp_fn = lambda ramp: np.min([global_step / ramp, 1.])

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = get_rnd_brightness_torch(rnd_bri, rnd_hue, args.batch_size)  # [batch_size, 3, 1, 1]
    # jpeg_quality = 100. - torch.rand(1)[0] * ramp_fn(args.jpeg_quality_ramp) * (100. - args.jpeg_quality)
    jpeg_quality = 75.
    
    # rnd_noise = torch.rand(1)[0] * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise
    # if rnd_noise <= 0.0:
    rnd_noise = 0.02

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.rand(1)[0] * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    if operation_type == 'blur':
        N_blur = 5
        f = random_blur_kernel(probs=[.25, .25], N_blur=N_blur, sigrange_gauss=[1., 3.], sigrange_line=[.25, 1.],
                                    wmin_line=3)
        if args.cuda:
            f = f.cuda()
  
        # print("encoded_image", encoded_image)
        encoded_image = F.conv2d(encoded_image, f, bias=None, padding=int((N_blur - 1) / 2))
        # print("encoded_image2", encoded_image)

    # noise
    if operation_type == 'noise':
        noise = torch.normal(mean=0, std=rnd_noise, size=encoded_image.size(), dtype=torch.float32)
        if args.cuda:
            noise = noise.cuda()
        encoded_image = encoded_image + noise

    # contrast & brightness
    contrast_scale = torch.Tensor(encoded_image.size()[0]).uniform_(contrast_params[0], contrast_params[1])
    contrast_scale = contrast_scale.reshape(encoded_image.size()[0], 1, 1, 1)
    if args.cuda:
        contrast_scale = contrast_scale.cuda()
        rnd_brightness = rnd_brightness.cuda()
    if operation_type == 'color':
        encoded_image = encoded_image * contrast_scale
    
    if operation_type == 'color':
        encoded_image = encoded_image + rnd_brightness

    # saturation
    if operation_type == 'color':
        sat_weight = torch.FloatTensor([.2, .3, .1]).reshape(1, 3, 1, 1)
        if args.cuda:
            sat_weight = sat_weight.cuda()
        encoded_image_lum = torch.mean(encoded_image * sat_weight, dim=1).unsqueeze_(1)
        encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum

    # jpeg
    if operation_type == 'jpeg':
        print("jpeg_quality: ", jpeg_quality)
        encoded_image = encoded_image.cpu()
        encoded_image = encoded_image.reshape([-1, 3, h, w])
        encoded_image = jpeg_compress_decompress(encoded_image, rounding=round_only_at_0,
                                                        quality=jpeg_quality)
    return encoded_image


def dropout(encoded_image, cover_image):
    mask_percent = 0.8
    mask = np.random.choice([0.0, 1.0], encoded_image.shape[2:], p=[1 - mask_percent, mask_percent])
    mask_tensor = torch.tensor(mask, device=encoded_image.device, dtype=torch.float)
    # mask_tensor.unsqueeze_(0) 
    # mask_tensor.unsqueeze_(0)
    mask_tensor = mask_tensor.expand_as(encoded_image)
    noised_image = encoded_image * mask_tensor + cover_image * (1-mask_tensor)

    return noised_image

def random_float(min, max):
    """
    Return a random number
    :param min:
    :param max:
    :return:
    """
    return np.random.rand() * (max - min) + min

def get_random_rectangle_inside(image, height_ratio_range, width_ratio_range):
    """
    Returns a random rectangle inside the image, where the size is random and is controlled by height_ratio_range and width_ratio_range.
    This is analogous to a random crop. For example, if height_ratio_range is (0.7, 0.9), then a random number in that range will be chosen
    (say it is 0.75 for illustration), and the image will be cropped such that the remaining height equals 0.75. In fact,
    a random 'starting' position rs will be chosen from (0, 0.25), and the crop will start at rs and end at rs + 0.75. This ensures
    that we crop from top/bottom with equal probability.
    The same logic applies to the width of the image, where width_ratio_range controls the width crop range.
    :param image: The image we want to crop
    :param height_ratio_range: The range of remaining height ratio
    :param width_ratio_range:  The range of remaining width ratio.
    :return: "Cropped" rectange with width and height drawn randomly height_ratio_range and width_ratio_range
    """
    image_height = image.shape[2]
    image_width = image.shape[3]

    remaining_height = int(np.rint(random_float(height_ratio_range[0], height_ratio_range[1]) * image_height))
    remaining_width = int(np.rint(random_float(width_ratio_range[0], width_ratio_range[0]) * image_width))

    if remaining_height == image_height:
        height_start = 0
    else:
        height_start = np.random.randint(0, image_height - remaining_height)

    if remaining_width == image_width:
        width_start = 0
    else:
        width_start = np.random.randint(0, image_width - remaining_width)

    return height_start, height_start+remaining_height, width_start, width_start+remaining_width

def cropout(encoded_image, cover_image):

    cropout_mask = torch.zeros_like(encoded_image)
    h_start, h_end, w_start, w_end = get_random_rectangle_inside(image=encoded_image,
                                                                    height_ratio_range=(0.1, 0.1),
                                                                    width_ratio_range=(0.1, 0.1))
    cropout_mask[:, :, h_start:h_end, w_start:w_end] = 1

    encoded_image = encoded_image * cropout_mask + cover_image * (1-cropout_mask)

    return encoded_image


def cropout(encoded_image, cover_image):

    cropout_mask = torch.zeros_like(encoded_image)
    h_start, h_end, w_start, w_end = get_random_rectangle_inside(image=encoded_image,
                                                                 height_ratio_range=(0.7, 0.7),
                                                                 width_ratio_range=(0.7, 0.7))
    cropout_mask[:, :, h_start:h_end, w_start:w_end] = 1

    encoded_image = encoded_image * cropout_mask + cover_image * (1-cropout_mask)

    return encoded_image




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

    stacked_images = torch.cat([(encoded_images - images) * 20.0], dim=0)
    filename = os.path.join(folder, '{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)


# image_pil = Image.open("/media/whhh/My Passport/workplaceOfZZW/HiDDeN/see/noise_operation/im2_0#3551_0#9621_encoded_000100101000110000000100011000.png")
# image_pil = image_pil.convert("RGB")
# imag = ImageOps.fit(image_pil, (128,128))
# image_tensor = TF.to_tensor(imag)
# image_tensor = image_tensor * 2 - 1 
# image_tensor = image_tensor.unsqueeze(0).cuda()


# image_pil1 = Image.open("/media/whhh/My Passport/workplaceOfZZW/HiDDeN/see/noise_operation/im2.jpg")
# image_pil1 = image_pil1.convert("RGB")
# image1 = ImageOps.fit(image_pil1, (128,128))
# image_tensor1 = TF.to_tensor(image1)
# image_tensor1 = image_tensor1 * 2 - 1 
# image_tensor1 = image_tensor1.unsqueeze(0).cuda()


from easydict import EasyDict
import yaml

with open('setting.yaml', 'r') as f:
    argss = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))



# def main_test():
#     img = transform_net(encoded_image=image_tensor, args=argss, operation_type='jpeg')
#     # img = cropout(image_tensor, image_tensor1)
#     save_images_nolyone(img, "jpeg", './see/noise_operation', resize_to=(128,128))
#     save_images_for_encode(image_tensor, img, "yasuo_diff", './see/noise_operation', resize_to=(128,128))



































import torch.nn
import argparse
import utils as u
from model.hidden import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
# import torch.nn.functional as F   
# import torchvision.utils


def randomCrop(img, height, width):
    assert img.shape[0] >= height
    assert img.shape[1] >= width
    x = np.random.randint(0, img.shape[1] - width)
    y = np.random.randint(0, img.shape[0] - height)
    img = img[y:y+height, x:x+width]
    return img

import cv2

def sift_kp(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(image, None)
    kp_image = cv2.drawKeypoints(gray_image, kp, None)
    return kp_image, kp, des


def get_good_match(des1, des2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


def siftImageAlignment(img1, img2):
    _, kp1, des1 = sift_kp(img1)
    _, kp2, des2 = sift_kp(img2)
    goodMatch = get_good_match(des1, des2)
    if len(goodMatch) > 4:
        ptsA = np.float32([kp1[m.queryIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ptsB = np.float32([kp2[m.trainIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ransacReprojThreshold = 4
        H, status = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, ransacReprojThreshold)
        imgOut = cv2.warpPerspective(img2, H, (img1.shape[1], img1.shape[0]),
                                     flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return imgOut, H, status


def pad_black(img1, img2): # 填充黑色在右下方
    img_r = img1.shape[0] - img2.shape[0]  # 第0个维度填充到img1的像素点个数
    img_b = img1.shape[1] - img2.shape[1]  # 第1个维度填充到img1的像素点个数
    img2 = np.pad(img2, ((0, img_r), (0, img_b), (0, 0)), 'constant', constant_values=0)
    return img2


def my_sift(name):
    img1 = cv2.imread('./see/' + name + '.jpg')
    img2 = cv2.imread('./see/' + name + '_noised' + '.jpg')
    # print(img1.shape)
    # img2 = pad_black(img1, img2)# 填充黑色在右下方
    # cv2.imwrite('./img/222222.jpg', img2)
    # print(img2.shape)
    result, _, _ = siftImageAlignment(img1, img2)

    # 缩放
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(result, None)
    # print(kp[0].pt)
    # print(kp[1].pt)
    # print(kp[2].pt)

    # print(des)
    p = './see/' + name + '_noised' + '_sifted' + '.jpg'
    cv2.imwrite(p, result)

    return p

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

    parser = argparse.ArgumentParser(description='Test trained models')
    parser.add_argument('--options-file', '-o', default='runs/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', default='runs/111--epoch-100.pyt', type=str, help='Model checkpoint file')
    # parser.add_argument('--source-image', '-s', required=True, type=str,
    #                     help='The image watermark')
    parser.add_argument('--need-sift', '-n', default='0', type=str,
                        help='if need sift operation')
    parser.add_argument('--noise-type', '-nt', required=True, type=str,
                        help='noise type')
    args = parser.parse_args()

    train_options, hidden_config, noise_config = u.load_options(args.options_file)
    noiser = Noiser(noise_config, device)
    checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    u.model_from_checkpoint(hidden_net, checkpoint)
    

    files = os.listdir('mirflickr/val')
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
    for path in files:
        ff = os.path.join('mirflickr/val',path)
        file_path = os.listdir(ff)
        for f in file_path:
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
        #     image_pil = Image.open(os.path.join(ff,f))
            image_pil = Image.open(os.path.join('img.png'))
            image_pil = image_pil.convert('RGB')
            image = ImageOps.fit(image_pil, (128,128))
            ori_image = TF.to_tensor(image).to(device)
            # transform from [0, 1] to [-1, 1]
            ori_image = ori_image * 2 - 1
            ori_image.unsqueeze_(0)

            # image_pil1 = Image.open(os.path.join(args.source_image, name_splits[0] + '.jpg'))
            # image1 = ImageOps.fit(image_pil1, (128,128))
            # image_tensor1 = TF.to_tensor(image1).to(device)
            # # transform from [0, 1] to [-1, 1]
            # image_tensor1 = image_tensor1 * 2 - 1
            # image_tensor1.unsqueeze_(0)
            message = torch.Tensor(np.random.choice([0, 1], (ori_image.shape[0], 50))).to(device)
            message = message.to(device)
            encoded_images, _,_=hidden_net.encode_on_images([ori_image,message])

            if args.noise_type == 'dropout':
                trans_img = dropout(encoded_image=encoded_images, cover_image=ori_image)
            elif args.noise_type == 'cropout':
                trans_img = cropout(encoded_image=encoded_images, cover_image=ori_image)
            else:
                trans_img = transform_net(encoded_image=encoded_images, args=argss, operation_type=args.noise_type).cuda()
            # torchvision.utils.save_image(trans_img,  'trans_img.png')
            # decoded_messages= hidden_net.decode_on_images(trans_img)
            decoded_messages= hidden_net.decode_on_images(trans_img)
            decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
            print('decoded: {}'.format(decoded_rounded))
            message = message.detach().cpu().numpy()
            message = message[0]
            print('origin: ' , message)
            msg_decode = decoded_rounded[0]
            ok_num = 0
            sum_num = len(message)
            for i in range(sum_num):
                if int(msg_decode[i]) == int(message[i]):
                    ok_num += 1
                else:
                    pass
            acc = ok_num / sum_num
            accs.append(acc)
            print("正确率：" + str(acc))

            # image.save(os.path.join(args.source_image, name.split('_')[0] + "_" + str(acc) + "_cal" + args.noise_type + ".png"))

    sum = 0.
    for a in accs:
        sum += a

    sum_psnr = 0.
    for a in psnrs:
        sum_psnr += a

    sum_ssims = 0.
    for a in ssims:
        sum_ssims += a

    sum_lpipses = 0.
    for a in lpipses:
        sum_lpipses += a


    print("平均正确率：", sum / len(accs))
    print("平均psnr: ", sum_psnr / len(accs))
    print("平均ssim: ", sum_ssims / len(accs))
    print("平均lpips: ", sum_lpipses / len(accs))
    #

    
    

if __name__ == '__main__':
    main()
    # main_test()
