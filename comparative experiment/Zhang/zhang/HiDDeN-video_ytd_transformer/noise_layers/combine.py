from noise_layers.identity import Identity
import torch
import torch.nn as nn
import numpy as np
import random
import torch.nn.functional as F
from noise_layers.dropout import Dropout
from noise_layers.cropout import Cropout
from noise_layers.jpeg_compression import JpegCompression
from noise_layers.quantization import Quantization
from noise_layers.crop_resize import CropResize
# from model.transform_net import transform_net
# from easydict import EasyDict
# import yaml

class Combine(nn.Module):
    """
    combine noise layer
    """
    def __init__(self, device):
        super(Combine, self).__init__()
        self.jpegCompression = JpegCompression(device)
        self.quantization = Quantization(device)
        self.cropout = Cropout((0.8, 0.85), (0.8, 0.85))
        self.dropout = Dropout((0.75, 0.8))
        self.cropResize = CropResize((0.85, 0.9), (0.85, 0.9))
        self.identify = Identity()
        self.noisers = [self.identify] 


    def forward(self, noised_and_cover):

        noised_image = noised_and_cover[0]
        cover_image = noised_and_cover[1]

        # zzw random noiser
        # random_noise = np.random.choice(self.noisers, 1)[0]
        # return_images = random_noise([noised_image, cover_image])
        # noised_image = return_images[0]
        # cover_image = return_images[1]
        # print("random_noise", random_noise)
       
        return [noised_image, cover_image]


