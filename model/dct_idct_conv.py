

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# 二维离散余弦变换（DCT）或逆离散余弦变换（IDCT）的滤波器
def gen_filters(size_x: int, size_y: int, dct_or_idct_fun: callable) -> np.ndarray:
    tile_size_x = 8
    filters = np.zeros((size_x * size_y, size_x, size_y))
    for k_y in range(size_y):
        for k_x in range(size_x):
            for n_y in range(size_y):
                for n_x in range(size_x):
                    filters[k_y * tile_size_x + k_x, n_y, n_x] = dct_or_idct_fun(n_y, k_y, size_y) * dct_or_idct_fun(n_x,
                                                                                                                     k_x,
                                                                                                                     size_x)
    return filters

# def zigzag_indices(shape: (int, int), count):
#     x_range, y_range = shape
#     index_order = sorted(((x, y) for x in range(x_range) for y in range(y_range)),
#                          key=lambda p: (p[0] + p[1], -p[1] if (p[0] + p[1]) % 2 else p[1]))
#
#     mask = np.zeros(shape)
#     for r, c in index_order[:count]:
#         mask[r,c] = 1
#
#     return mask
# 生成用于JPEG压缩的YUV颜色空间的滤波器掩码。掩码的选择基于对YUV通道的加权和
def get_jpeg_yuv_filter_mask(image_shape: tuple, window_size: int, keep_count: int):
    mask = np.zeros((window_size, window_size), dtype=np.uint8)
    # 创建一个排序后的坐标列表 index_order，按照规则 (x + y, -y) 或y 模拟zigzag扫描
    index_order = sorted(((x, y) for x in range(window_size) for y in range(window_size)),
                         key=lambda p: (p[0] + p[1], -p[1] if (p[0] + p[1]) % 2 else p[1]))

    for i, j in index_order[0:keep_count]:
        mask[i, j] = 1

    return np.tile(mask, (int(np.ceil(image_shape[0] / window_size)),
                          int(np.ceil(image_shape[1] / window_size))))[0: image_shape[0], 0: image_shape[1]]

# 计算dct的系数函数
def dct_coeff(n, k, N):
    return np.cos(np.pi / N * (n + 1. / 2.) * k)

# 计算逆dct的系数
def idct_coeff(n, k, N):
    return (int(0 == n) * (- 1 / 2) + np.cos(
        np.pi / N * (k + 1. / 2.) * n)) * np.sqrt(1 / (2. * N))

# rgb转换为yuv空间
def rgb2yuv(image_rgb, image_yuv_out):
    """ Transform the image from rgb to yuv """
    image_yuv_out[:, 0, :, :] = 0.299 * image_rgb[:, 0, :, :].clone() + 0.587 * image_rgb[:, 1, :, :].clone() + 0.114 * image_rgb[:, 2, :, :].clone()
    image_yuv_out[:, 1, :, :] = -0.14713 * image_rgb[:, 0, :, :].clone() + -0.28886 * image_rgb[:, 1, :, :].clone() + 0.436 * image_rgb[:, 2, :, :].clone()
    image_yuv_out[:, 2, :, :] = 0.615 * image_rgb[:, 0, :, :].clone() + -0.51499 * image_rgb[:, 1, :, :].clone() + -0.10001 * image_rgb[:, 2, :, :].clone()



def yuv2rgb(image_yuv, image_rgb_out):
    """ Transform the image from yuv to rgb """
    image_rgb_out[:, 0, :, :] = image_yuv[:, 0, :, :].clone() + 1.13983 * image_yuv[:, 2, :, :].clone()
    image_rgb_out[:, 1, :, :] = image_yuv[:, 0, :, :].clone() + -0.39465 * image_yuv[:, 1, :, :].clone() + -0.58060 * image_yuv[:, 2, :, :].clone()
    image_rgb_out[:, 2, :, :] = image_yuv[:, 0, :, :].clone() + 2.03211 * image_yuv[:, 1, :, :].clone()


class DctIDctModule(nn.Module):
    '''
    将图像填充为8的整数
    从rgb转换为yuv
    将生成的dct系数变为dct卷积核并dct变换
    jpeg mask + zigzag模拟量化
    逆dct
    从yuv转换为rgb
    '''
    def __init__(self, device, type,yuv_keep_weights = (25, 9, 9),):

        super(DctIDctModule, self).__init__()
        self.device = device
        # dct变换卷积滤波
        self.dct_conv_weights = torch.tensor(gen_filters(8, 8, dct_coeff), dtype=torch.float32).to(self.device)
        self.dct_conv_weights.unsqueeze_(1)
        #逆dct变换卷积滤波
        self.idct_conv_weights = torch.tensor(gen_filters(8, 8, idct_coeff), dtype=torch.float32).to(self.device)
        self.idct_conv_weights.unsqueeze_(1)
        # （yuv_weights）图片在yuv三通道空间的权重
        self.yuv_keep_weighs = yuv_keep_weights
        assert type=='dct' or type=='idct'
        self.type = type
    def apply_conv(self, image, filter_type: str):

        if filter_type == 'dct':
            filters = self.dct_conv_weights
        elif filter_type == 'idct':
            filters = self.idct_conv_weights
        else:
            raise('Unknown filter_type value.')

        image_conv_channels = []
        for channel in range(image.shape[1]):
            image_yuv_ch = image[:, channel, :, :].unsqueeze_(1)
            image_conv = F.conv2d(image_yuv_ch, filters, stride=8)
            image_conv = image_conv.permute(0, 2, 3, 1)
            image_conv = image_conv.view(image_conv.shape[0], image_conv.shape[1], image_conv.shape[2], 8, 8)
            image_conv = image_conv.permute(0, 1, 3, 2, 4)
            image_conv = image_conv.contiguous().view(image_conv.shape[0],
                                                      image_conv.shape[1]*image_conv.shape[2],
                                                      image_conv.shape[3]*image_conv.shape[4])

            image_conv.unsqueeze_(1)

            # image_conv = F.conv2d()
            image_conv_channels.append(image_conv)

        image_conv_stacked = torch.cat(image_conv_channels, dim=1)

        return image_conv_stacked


    def forward(self, image):

        # pad the image so that we can do dct on 8x8 blocks
        pad_height = (8 - image.shape[2] % 8) % 8
        pad_width = (8 - image.shape[3] % 8) % 8
        padding_image = nn.ZeroPad2d((0, pad_width, 0, pad_height))(image)
        if self.type=='dct':
            # convert to yuv
            image_yuv = torch.empty_like(padding_image)
            rgb2yuv(padding_image, image_yuv)
            assert image_yuv.shape[2] % 8 == 0
            assert image_yuv.shape[3] % 8 == 0
            # apply dct
            image_dct = self.apply_conv(image_yuv, 'dct')
            return image_dct,image_yuv
        if self.type=='idct':
            image_idct = self.apply_conv(padding_image, 'idct')
            #从yuv转成rgb
            image_ret_padded = torch.empty_like(image_idct)
            yuv2rgb(image_idct, image_ret_padded)
            #去掉pad
            image_unpad = image_ret_padded[:, :, :image_ret_padded.shape[2]-pad_height, :image_ret_padded.shape[3]-pad_width].clone()
            return image_unpad
if __name__ == '__main__':
    device =torch.device('cuda') if torch.cuda().is_available() else torch.device('cpu')
    dct = DctIDctModule(device=device,type='dct')
    idct = DctIDctModule(device=device,type='idct')
    image = torch.randn(1,3,128,128)
    image_dct = dct(image)
    image_idct = idct(image_dct)


