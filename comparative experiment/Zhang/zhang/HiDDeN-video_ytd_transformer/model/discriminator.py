import torch.nn as nn
import torch
from options import HiDDenConfiguration
from model.conv_bn_relu import ConvBNRelu
from model.dct_ycbcr import rgb2ycbcr_batch, ycbcr2rgb_batch


class Discriminator(nn.Module):
    """
    Discriminator network. Receives an image and has to figure out whether it has a watermark inserted into it, or not.
    """
    def __init__(self, config: HiDDenConfiguration):
        super(Discriminator, self).__init__()

        self.before_linear = nn.Sequential(
            ConvBNRelu(3, 32),
            ConvBNRelu(32, 32),
            ConvBNRelu(32, 64),
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        )
        self.linear = nn.Linear(64, 1)

    def forward(self, image):
        # zzw modify
        # iamge_ycbcr = rgb2ycbcr_batch(images=image, cuda=True)/255.
        # image = dct_batch(iamge_ycbcr)

        X = self.before_linear(image)
        # the output is of shape b x c x 1 x 1, and we want to squeeze out the last two dummy dimensions and make
        # the tensor of shape b x c. If we just call squeeze_() it will also squeeze the batch dimension when b=1.
        X.squeeze_(3).squeeze_(2)
        X = self.linear(X)
        X = torch.sigmoid(X)
        return X