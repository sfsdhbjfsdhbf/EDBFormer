from numpy.core.fromnumeric import cumprod, shape
from model.dct_ycbcr import dct_batch, idct_batch, rgb2ycbcr_batch, ycbcr2rgb_batch
import torch
import torch.nn as nn
from options import HiDDenConfiguration
from model.conv_bn_relu import ConvBNRelu


class Encoder(nn.Module):
    """
    Inserts a watermark into an image.
    """
    def __init__(self, config: HiDDenConfiguration):
        super(Encoder, self).__init__()
        self.H = config.H
        self.W = config.W
        self.conv_channels = config.encoder_channels
        self.num_blocks = config.encoder_blocks

        layers = [ConvBNRelu(3, self.conv_channels)]

        for _ in range(config.encoder_blocks-1):
            layer = ConvBNRelu(self.conv_channels, self.conv_channels)
            layers.append(layer)

        self.conv_layers = nn.Sequential(*layers)
        self.after_concat_layer = ConvBNRelu(self.conv_channels,
                                             self.conv_channels)

        self.final_layer = nn.Conv2d(self.conv_channels, 3, kernel_size=1)


        zzw_layers = [  ConvBNRelu(3 + config.message_length, self.conv_channels),
                        ConvBNRelu(self.conv_channels, self.conv_channels),
                        ConvBNRelu(self.conv_channels, self.conv_channels),
                        ConvBNRelu(self.conv_channels, self.conv_channels),
                        ConvBNRelu(self.conv_channels, self.conv_channels),
                        ConvBNRelu(self.conv_channels, self.conv_channels),
                        ConvBNRelu(self.conv_channels, 3)]
        self.zzw = nn.Sequential(*zzw_layers)

    def forward(self, image, message):

        # First, add two dummy dimensions in the end of the message.
        # This is required for the .expand to work correctly

        # print("old_image_max: ", torch.max(image))    
        expanded_message = message.unsqueeze(-1)
        expanded_message.unsqueeze_(-1)          # [12, 30, 1, 1]
   
        expanded_message = expanded_message.expand(-1,-1, self.H, self.W)    # [12, 30, 128, 128]
    


        # zzw modify
        iamge_ycbcr = rgb2ycbcr_batch(images=image, cuda=True)/255.
        image_ycbcr_dct = dct_batch(iamge_ycbcr)
        concat1 = torch.cat([expanded_message, image_ycbcr_dct], dim=1)
        image1 = self.zzw(concat1)
        # image1 = idct_batch(image1)*255.
        # iamge1 = ycbcr2rgb_batch(image1, cuda=True)
        # print("image1_max", torch.max(image1))

        # image [12, 3, 128, 128]
        encoded_image = self.conv_layers(image1)    # [12, 64, 128, 128]
        # print("encoded_image", torch.max(encoded_image), torch.min(encoded_image))   # 60 ~ 0
        # print("expanded_message", torch.max(expanded_message), torch.min(expanded_message))   # 1 ~ 0
        # print("image", torch.max(image), torch.min(image))   # 1 ~ -1

        # concatenate expanded message and image
        # concat = torch.cat([expanded_message, encoded_image, image], dim=1)    # [12, 97, 128, 128]

     
        im_w = self.after_concat_layer(encoded_image)
        im_w = self.final_layer(im_w)     # [12, 3, 128, 128]

        im_w = idct_batch(im_w)*255.
        im_w = ycbcr2rgb_batch(im_w, cuda=True)

        # print("im_w", torch.max(im_w), torch.min(im_w))  # 2 ~ -2

        return im_w
