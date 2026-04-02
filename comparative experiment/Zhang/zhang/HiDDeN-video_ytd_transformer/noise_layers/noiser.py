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


class Noiser(nn.Module):
    """
    This module allows to combine different noise layers into a sequential noise module. The
    configuration and the sequence of the noise layers is controlled by the noise_config parameter.
    """
    def __init__(self, noise_layers: list, device):
        super(Noiser, self).__init__()
        self.noise_layers = [Identity()]
        # self.identify = Identity()
        # self.jpegCompression = JpegCompression(device)
        # self.quantization = Quantization(device)
        # self.noise_layers = [Identity()]
        # for layer in noise_layers:
        #     if type(layer) is str:
        #         if layer == 'JpegPlaceholder':
        #             self.noise_layers.append(JpegCompression(device))
        #         elif layer == 'QuantizationPlaceholder':
        #             self.noise_layers.append(Quantization(device))
        #         else:
        #             raise ValueError(f'Wrong layer placeholder string in Noiser.__init__().'
        #                              f' Expected "JpegPlaceholder" or "QuantizationPlaceholder" but got {layer} instead')
        #     else:
        #         self.noise_layers.append(layer)
        # self.noise_layers = nn.Sequential(*noise_layers)

    def forward(self, encoded_and_cover):
        # self.noise_layers[1] = self.identify
        # self.noise_layers.append(Cropout((0.65, 0.7), (0.65, 0.7)))
        # self.noise_layers.append(Dropout((0.55, 0.6)))
        random_noise_layer = np.random.choice(self.noise_layers, 1)[0]
        # print("random_noise_layer", random_noise_layer)
      
        return random_noise_layer(encoded_and_cover)

