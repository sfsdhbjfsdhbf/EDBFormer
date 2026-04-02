import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from noise_layers.crop import get_random_rectangle_inside

class CropResize(nn.Module):
    """
    Randomly crops the image from top/bottom and left/right. The amount to crop is controlled by parameters
    heigth_ratio_range and width_ratio_range
    resize to origin size
    """
    def __init__(self, height_ratio_range, width_ratio_range):
        """
        :param height_ratio_range:
        :param width_ratio_range:
        """
        super(CropResize, self).__init__()
        self.height_ratio_range = height_ratio_range
        self.width_ratio_range = width_ratio_range


    def forward(self, noised_and_cover):
        noised_image = noised_and_cover[0]
        h_start, h_end, w_start, w_end = get_random_rectangle_inside(noised_image, self.height_ratio_range, self.width_ratio_range)

        noised_and_cover[0] = noised_image[
               :,
               :,
               h_start: h_end,
               w_start: w_end].clone()

        noised_image = noised_and_cover[0]
        cover_image = noised_and_cover[1]
        # resize
        noised_image = F.interpolate(noised_image, 
                    size=(cover_image.shape[2], cover_image.shape[3]))

        return [noised_image, cover_image]