import numpy as np
import torch.nn as nn
from noise_layers.identity import Identity
from noise_layers.jpeg_compression import JpegCompression
from noise_layers.quantization import Quantization
from noise_layers.cropout import Cropout
from noise_layers.crop import Crop
from noise_layers.identity import Identity
from noise_layers.dropout import Dropout
from noise_layers.combine import Combine
from noise_layers.crop_resize import CropResize
from noise_layers.jpeg import JPEG
class Noiser(nn.Module):
    """
    This module allows to combine different noise layers into a sequential noise module. The
    configuration and the sequence of the noise layers is controlled by the noise_config parameter.
    """
    def __init__(self, noise_layers: list, device):
        super(Noiser, self).__init__()
        self.noise_layers = [Identity(),Cropout((0.8, 0.85), (0.8, 0.85)),
                             Dropout((0.75, 0.8)),CropResize((0.85, 0.9), (0.85, 0.9))
                             ]
    def forward(self, encoded_and_cover):
        # self.noise_layers[1] = self.identify
        # self.noise_layers.append(Cropout((0.65, 0.7), (0.65, 0.7)))
        # self.noise_layers.append(Dropout((0.55, 0.6)))
        random_noise_layer = np.random.choice(self.noise_layers, 1)[0]
        # print("random_noise_layer", random_noise_layer)
        a = random_noise_layer(encoded_and_cover)
      
        return random_noise_layer(encoded_and_cover)

