import torch.nn as nn
import torch
from options import HiDDenConfiguration
from model.conv_bn_relu import ConvBNRelu
from model.dct_ycbcr import dct_batch, idct_batch, rgb2ycbcr_batch, ycbcr2rgb_batch


class Decoder(nn.Module):
    """
    Decoder module. Receives a watermarked image and extracts the watermark.
    The input image may have various kinds of noise applied to it,
    such as Crop, JpegCompression, and so on. See Noise layers for more.
    """
    def __init__(self, config: HiDDenConfiguration):

        super(Decoder, self).__init__()
        self.channels = config.decoder_channels

        layers = [ConvBNRelu(3, self.channels)]
        for _ in range(config.decoder_blocks - 1):
            layers.append(ConvBNRelu(self.channels, self.channels))

        # layers.append(block_builder(self.channels, config.message_length))
        layers.append(ConvBNRelu(self.channels, config.message_length))

        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))
        self.layers = nn.Sequential(*layers)

        self.linear = nn.Linear(config.message_length, config.message_length)

        zzw_layers = [ConvBNRelu(3, self.channels),
                        ConvBNRelu(self.channels, 3)]
        self.zzw = nn.Sequential(*zzw_layers)

    def forward(self, image_with_wm):
        # zzw modify
        iamge_ycbcr = rgb2ycbcr_batch(images=image_with_wm, cuda=True)/255.
        iamge_ycbcr_dct = dct_batch(iamge_ycbcr)

        # concat1 = torch.cat([image_with_wm, iamge_ycbcr_dct], dim=1)
        image_with_wm = self.zzw(iamge_ycbcr_dct)


        x = self.layers(image_with_wm)
        # the output is of shape b x c x 1 x 1, and we want to squeeze out the last two dummy dimensions and make
        # the tensor of shape b x c. If we just call squeeze_() it will also squeeze the batch dimension when b=1.
        x.squeeze_(3).squeeze_(2)
        x = self.linear(x)
        return x
