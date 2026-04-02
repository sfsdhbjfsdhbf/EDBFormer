import numpy
import numpy as np
from numpy.core.fromnumeric import shape
import torch
import torch_dct as dct
from PIL import Image, ImageOps
import time


def ycbcr2rgb(input_im, cuda=False):
   
    im_flat = input_im.contiguous().view(-1, 3).float()
   
    y = torch.tensor([219, 224, 224])
    bias = torch.tensor([16.0, 128.0, 128.0])
    mat = torch.tensor([
        [1.00000000e00, -1.21889419e-06, 1.40199959e00],
        [1.00000000e00, -3.44135678e-01, -7.14136156e-01],
        [1.00000000e00, 1.77200007e00, 4.06298063e-07],
    ])
    if cuda:
        y = y.cuda()
        bias = bias.cuda()
        mat = mat.cuda()
    im_flat = im_flat - bias
    im_flat = im_flat / y
    temp = im_flat.mm(torch.transpose(mat, 0, 1))
    out = temp.view(3, list(input_im.size())[1], list(input_im.size())[2])
    return out


def rgb2ycbcr(input_im, cuda=False):
    im_flat = input_im.contiguous().view(-1, 3).float()
    mat = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312],
        ])
    y = torch.tensor([219, 224, 224])
    bias = torch.tensor([16.0, 128.0, 128.0])
    if cuda:
        mat = mat.cuda()
        y = y.cuda()
        bias = bias.cuda()
    temp = im_flat.mm(torch.transpose(mat, 0, 1))
    temp = temp * y
    temp = temp + bias
    out = temp.view(3, input_im.shape[1], input_im.shape[2])
    return out

def rgb2ycbcr_batch(images, cuda=False):
    temp = torch.zeros_like(images)
    for i in range(images.shape[0]):
        temp[i] = rgb2ycbcr(images[i], cuda=cuda)
        # temp[i] = images[i]
    return temp

def ycbcr2rgb_batch(images, cuda=False):
    temp = torch.zeros_like(images)
    for i in range(images.shape[0]):
        temp[i] = ycbcr2rgb(images[i], cuda=cuda)
        # temp[i] = images[i]
    return temp

def dct_3d_88(img):
    '''
        img 为输入图片 (C,H,W) Tensor
        返回值为经过8*8 dct变换的img (C,H,W) Tensor
    '''
    n = 8
    for i in range(16):
       for j in range(16):
           img[:, i * n:i * n + n, j * n:j * n + n] = dct.dct_3d(img[:, i*n:i*n+n, j*n:j*n+n])
    return img
    # return dct.dct_3d(img)

    # temp = torch.zeros_like(img)
    # for i in range(img.shape[0]):
    #     temp[i] = img[i]
    # return temp

    # return img + 1
    

def idct_3d_88(img):
    '''
        img 为输入图片 (C,H,W) Tensor
        返回值为经过8*8 idct变换的img (C,H,W) Tensor
    '''
    n = 8
    for i in range(16):
        for j in range(16):
            img[:, i * n:i * n + n, j * n:j * n + n] = dct.idct_3d(img[:, i * n:i * n + n, j * n:j * n + n])
    return img
    # return dct.idct_3d(img)

    # temp = torch.zeros_like(img)
    # for i in range(img.shape[0]):
    #     temp[i] = img[i]
    # return temp

    # return img - 1

def dct_batch(imgs):
    '''
        imgs 为输入图片 (B,C,H,W) Tensor
        返回值为经过8*8 dct变换的img (B,C,H,W) Tensor
    '''
    B = imgs.shape[0]
    for i in range(B):
        imgs[i] = dct_3d_88(imgs[i])
        # imgs[i] = imgs[i]
    return imgs


def idct_batch(imgs):
    '''
        imgs 为输入图片 (B,C,H,W) Tensor
        返回值为经过8*8 idct变换的img (B,C,H,W) Tensor
    '''
    B = imgs.shape[0]
    for i in range(B):
        imgs[i] = idct_3d_88(imgs[i])
        # imgs[i] = imgs[i]
    return imgs



if __name__ == '__main__':
    img_cover = Image.open('/media/whh/My Passport/workplaceOfZZW/StegaStamp_pytorch/data/img/test/im2.jpg').convert("RGB")
    img_cover = ImageOps.fit(img_cover, (400, 400))
    img_cover = np.array(img_cover, dtype=np.float32)/255.
    img_cover = np.transpose(img_cover, (2, 0, 1))

    # img_cover = torch.from_numpy(img_cover)
    # print("img", img_cover)
    #
    # img = dct_3d_88(img_cover)
    # print("img_dct", img)
    #
    # img_rgb = idct_3d_88(img)
    # print("img_rgb", img_rgb)

    # img_rgb = dct.idct_3d(img)
    # print("img_rgb", img_rgb)


    img = numpy.expand_dims(img_cover, axis=0)
    img1 = numpy.concatenate([img, img], axis=0)
    img1 = torch.from_numpy(img1)
    print("img", img1)

    img_batch = rgb2ycbcr_batch(img1) / 255.
    print("img_ycbcr", img_batch)
    print("img_ycbcr_max", torch.max(img_batch))
    print("img_ycbcr_min", torch.min(img_batch))

    img_batch = dct_batch(img_batch)
    print("img_ycbcr_dct", img_batch)

    img_batch = idct_batch(img_batch)
    print("img_ycbcr_dct_idct", img_batch)

    img_batch = img_batch * 255.
    img = ycbcr2rgb_batch(img_batch)
    print("img_ycbcr_dct_idct_iycbcr", img)

    # img = img.numpy()
    # img = img[0]
    # img = img.transpose(1,2,0)
    # print("img_size", img.shape)

    # im = Image.fromarray(img.astype(np.uint8))
    # im.save("save4.jpg")

