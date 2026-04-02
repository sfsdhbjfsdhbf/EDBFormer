import torch
import numpy as np
import torch.nn.functional as F
from .transform_net_utils import *
from easydict import EasyDict
import yaml
from model.jpeg import jpeg_compress_decompress

def transform_net(encoded_image, args=None, global_step=1111):
    if not args:
        print("no args error !")
        return encoded_image
    device_id = encoded_image.get_device()
    # if torch.rand(1)[0] < 0.1:
    #     return encoded_image

    # with open('setting.yaml', 'r') as f:
    #     args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    sh = encoded_image.size()
    args.batch_size = sh[0]
    ramp_fn = lambda ramp: np.min([global_step / ramp, 1.])

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = get_rnd_brightness_torch(rnd_bri, rnd_hue, args.batch_size)  # [batch_size, 3, 1, 1]
    
    
    ramp_fn_jpeg = lambda ramp: np.min([np.max([global_step-args.jpeg_quality_delay, 0.]) / ramp, 1.])
    jpeg_quality = 100. - torch.rand(1)[0] * ramp_fn_jpeg(args.jpeg_quality_ramp) * (100. - args.jpeg_quality)
    if jpeg_quality < 50.:
        jpeg_factor = 5000. / jpeg_quality
    else:
        jpeg_factor = 200. - jpeg_quality * 2
    jpeg_factor = jpeg_factor / 100. + .0001


    
    rnd_noise = torch.rand(1)[0] * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise
    if rnd_noise <= 0.0:
        rnd_noise = 0.01

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.rand(1)[0] * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    # if torch.rand(1)[0] > 0.1:
    N_blur = 7
    f = (random_blur_kernel(probs=[.25, .25], N_blur=N_blur, sigrange_gauss=[1., 3.], sigrange_line=[.25, 1.],
                                wmin_line=3)).to(device_id)
    encoded_image = F.conv2d(encoded_image, f, bias=None, padding=int((N_blur - 1) / 2))
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # noise
    # if torch.rand(1)[0] > 0.1:
    noise = (torch.normal(mean=0, std=rnd_noise, size=encoded_image.size(), dtype=torch.float32)).to(device_id)
    encoded_image = encoded_image + noise
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # if torch.rand(1)[0] > 0.1:
    #     # contrast & brightness
    #     contrast_scale = torch.Tensor(encoded_image.size()[0]).uniform_(contrast_params[0], contrast_params[1])
    #     contrast_scale = contrast_scale.reshape(encoded_image.size()[0], 1, 1, 1)
    #     if args.cuda:
    #         contrast_scale = contrast_scale.cuda()
    #         rnd_brightness = rnd_brightness.cuda()
    #     encoded_image = encoded_image * contrast_scale
    #     encoded_image = encoded_image + rnd_brightness
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    #     # saturation
    #     sat_weight = torch.FloatTensor([.2, .3, .1]).reshape(1, 3, 1, 1)
    #     if args.cuda:
    #         sat_weight = sat_weight.cuda()
    #     encoded_image_lum = torch.mean(encoded_image * sat_weight, dim=1).unsqueeze_(1)
    #     encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # jpeg
    # encoded_image = encoded_image.reshape([-1, 3, 128, 128])
    # if torch.rand(1)[0] > 0.1:
        # fact = 0.001 + 0.015*torch.rand(1)[0]
    # if global_step > args.jpeg_quality_delay:
    encoded_image = (encoded_image + 1.) / 2.
    encoded_image = jpeg_compress_decompress(encoded_image.cpu(), factor=jpeg_factor)
    encoded_image = encoded_image * 2. - 1.
    encoded_image = torch.clamp(encoded_image.to(device_id), -1.0, 1.0)
    
    return encoded_image


def transform_net_blur(encoded_image, args=None, global_step=1111):
    if not args:
        print("no args error !")
        return encoded_image
    device_id = encoded_image.get_device()
    # if torch.rand(1)[0] < 0.1:
    #     return encoded_image

    # with open('setting.yaml', 'r') as f:
    #     args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    sh = encoded_image.size()
    args.batch_size = sh[0]
    ramp_fn = lambda ramp: np.min([global_step / ramp, 1.])

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = get_rnd_brightness_torch(rnd_bri, rnd_hue, args.batch_size)  # [batch_size, 3, 1, 1]
    
    
    ramp_fn_jpeg = lambda ramp: np.min([np.max([global_step-args.jpeg_quality_delay, 0.]) / ramp, 1.])
    jpeg_quality = 100. - torch.rand(1)[0] * ramp_fn_jpeg(args.jpeg_quality_ramp) * (100. - args.jpeg_quality)
    if jpeg_quality < 50.:
        jpeg_factor = 5000. / jpeg_quality
    else:
        jpeg_factor = 200. - jpeg_quality * 2
    jpeg_factor = jpeg_factor / 100. + .0001


    
    rnd_noise = torch.rand(1)[0] * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise
    if rnd_noise <= 0.0:
        rnd_noise = 0.01

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.rand(1)[0] * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    # if torch.rand(1)[0] > 0.1:
    N_blur = 7
    f = (random_blur_kernel(probs=[.25, .25], N_blur=N_blur, sigrange_gauss=[1., 3.], sigrange_line=[.25, 1.],
                                wmin_line=3)).to(device_id)
    encoded_image = F.conv2d(encoded_image, f, bias=None, padding=int((N_blur - 1) / 2))
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # noise
    # if torch.rand(1)[0] > 0.1:
    # noise = (torch.normal(mean=0, std=rnd_noise, size=encoded_image.size(), dtype=torch.float32)).to(device_id)
    # encoded_image = encoded_image + noise
    # encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # if torch.rand(1)[0] > 0.1:
    #     # contrast & brightness
    #     contrast_scale = torch.Tensor(encoded_image.size()[0]).uniform_(contrast_params[0], contrast_params[1])
    #     contrast_scale = contrast_scale.reshape(encoded_image.size()[0], 1, 1, 1)
    #     if args.cuda:
    #         contrast_scale = contrast_scale.cuda()
    #         rnd_brightness = rnd_brightness.cuda()
    #     encoded_image = encoded_image * contrast_scale
    #     encoded_image = encoded_image + rnd_brightness
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    #     # saturation
    #     sat_weight = torch.FloatTensor([.2, .3, .1]).reshape(1, 3, 1, 1)
    #     if args.cuda:
    #         sat_weight = sat_weight.cuda()
    #     encoded_image_lum = torch.mean(encoded_image * sat_weight, dim=1).unsqueeze_(1)
    #     encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # jpeg
    # encoded_image = encoded_image.reshape([-1, 3, 128, 128])
    # if torch.rand(1)[0] > 0.1:
        # fact = 0.001 + 0.015*torch.rand(1)[0]
    # if global_step > args.jpeg_quality_delay:
    # encoded_image = (encoded_image + 1.) / 2.
    # encoded_image = jpeg_compress_decompress(encoded_image.cpu(), factor=jpeg_factor)
    # encoded_image = encoded_image * 2. - 1.
    # encoded_image = torch.clamp(encoded_image.to(device_id), -1.0, 1.0)
    
    return encoded_image

def transform_net_noise(encoded_image, args=None, global_step=1111):
    if not args:
        print("no args error !")
        return encoded_image
    device_id = encoded_image.get_device()
    # if torch.rand(1)[0] < 0.1:
    #     return encoded_image

    # with open('setting.yaml', 'r') as f:
    #     args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    sh = encoded_image.size()
    args.batch_size = sh[0]
    ramp_fn = lambda ramp: np.min([global_step / ramp, 1.])

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = get_rnd_brightness_torch(rnd_bri, rnd_hue, args.batch_size)  # [batch_size, 3, 1, 1]
    
    
    ramp_fn_jpeg = lambda ramp: np.min([np.max([global_step-args.jpeg_quality_delay, 0.]) / ramp, 1.])
    jpeg_quality = 100. - torch.rand(1)[0] * ramp_fn_jpeg(args.jpeg_quality_ramp) * (100. - args.jpeg_quality)
    if jpeg_quality < 50.:
        jpeg_factor = 5000. / jpeg_quality
    else:
        jpeg_factor = 200. - jpeg_quality * 2
    jpeg_factor = jpeg_factor / 100. + .0001


    
    rnd_noise = torch.rand(1)[0] * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise
    if rnd_noise <= 0.0:
        rnd_noise = 0.01

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.rand(1)[0] * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    # if torch.rand(1)[0] > 0.1:
    # N_blur = 7
    # f = (random_blur_kernel(probs=[.25, .25], N_blur=N_blur, sigrange_gauss=[1., 3.], sigrange_line=[.25, 1.],
    #                             wmin_line=3)).to(device_id)
    # encoded_image = F.conv2d(encoded_image, f, bias=None, padding=int((N_blur - 1) / 2))
    # encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # noise
    # if torch.rand(1)[0] > 0.1:
    noise = (torch.normal(mean=0, std=rnd_noise, size=encoded_image.size(), dtype=torch.float32)).to(device_id)
    encoded_image = encoded_image + noise
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # if torch.rand(1)[0] > 0.1:
    #     # contrast & brightness
    #     contrast_scale = torch.Tensor(encoded_image.size()[0]).uniform_(contrast_params[0], contrast_params[1])
    #     contrast_scale = contrast_scale.reshape(encoded_image.size()[0], 1, 1, 1)
    #     if args.cuda:
    #         contrast_scale = contrast_scale.cuda()
    #         rnd_brightness = rnd_brightness.cuda()
    #     encoded_image = encoded_image * contrast_scale
    #     encoded_image = encoded_image + rnd_brightness
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    #     # saturation
    #     sat_weight = torch.FloatTensor([.2, .3, .1]).reshape(1, 3, 1, 1)
    #     if args.cuda:
    #         sat_weight = sat_weight.cuda()
    #     encoded_image_lum = torch.mean(encoded_image * sat_weight, dim=1).unsqueeze_(1)
    #     encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum
    #     encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # jpeg
    # encoded_image = encoded_image.reshape([-1, 3, 128, 128])
    # if torch.rand(1)[0] > 0.1:
        # fact = 0.001 + 0.015*torch.rand(1)[0]
    # if global_step > args.jpeg_quality_delay:
    # encoded_image = (encoded_image + 1.) / 2.
    # encoded_image = jpeg_compress_decompress(encoded_image.cpu(), factor=jpeg_factor)
    # encoded_image = encoded_image * 2. - 1.
    # encoded_image = torch.clamp(encoded_image.to(device_id), -1.0, 1.0)
    
    return encoded_image


def transform_net_hue(encoded_image, args=None, global_step=1111):
    if not args:
        print("no args error !")
        return encoded_image
    device_id = encoded_image.get_device()
    # if torch.rand(1)[0] < 0.1:
    #     return encoded_image

    # with open('setting.yaml', 'r') as f:
    #     args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    sh = encoded_image.size()
    args.batch_size = sh[0]
    ramp_fn = lambda ramp: np.min([global_step / ramp, 1.])

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = get_rnd_brightness_torch(rnd_bri, rnd_hue, args.batch_size)  # [batch_size, 3, 1, 1]
    
    
    ramp_fn_jpeg = lambda ramp: np.min([np.max([global_step-args.jpeg_quality_delay, 0.]) / ramp, 1.])
    jpeg_quality = 100. - torch.rand(1)[0] * ramp_fn_jpeg(args.jpeg_quality_ramp) * (100. - args.jpeg_quality)
    if jpeg_quality < 50.:
        jpeg_factor = 5000. / jpeg_quality
    else:
        jpeg_factor = 200. - jpeg_quality * 2
    jpeg_factor = jpeg_factor / 100. + .0001


    
    rnd_noise = torch.rand(1)[0] * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise
    if rnd_noise <= 0.0:
        rnd_noise = 0.01

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.rand(1)[0] * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    # if torch.rand(1)[0] > 0.1:
    # N_blur = 7
    # f = (random_blur_kernel(probs=[.25, .25], N_blur=N_blur, sigrange_gauss=[1., 3.], sigrange_line=[.25, 1.],
    #                             wmin_line=3)).to(device_id)
    # encoded_image = F.conv2d(encoded_image, f, bias=None, padding=int((N_blur - 1) / 2))
    # encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # noise
    # if torch.rand(1)[0] > 0.1:
    # noise = (torch.normal(mean=0, std=rnd_noise, size=encoded_image.size(), dtype=torch.float32)).to(device_id)
    # encoded_image = encoded_image + noise
    # encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # if torch.rand(1)[0] > 0.1:
        # contrast & brightness
    contrast_scale = torch.Tensor(encoded_image.size()[0]).uniform_(contrast_params[0], contrast_params[1])
    contrast_scale = contrast_scale.reshape(encoded_image.size()[0], 1, 1, 1)
    if args.cuda:
        contrast_scale = contrast_scale.cuda()
        rnd_brightness = rnd_brightness.cuda()
    encoded_image = encoded_image * contrast_scale
    encoded_image = encoded_image + rnd_brightness
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # saturation
    sat_weight = torch.FloatTensor([.2, .3, .1]).reshape(1, 3, 1, 1)
    if args.cuda:
        sat_weight = sat_weight.cuda()
    encoded_image_lum = torch.mean(encoded_image * sat_weight, dim=1).unsqueeze_(1)
    encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum
    encoded_image = torch.clamp(encoded_image, -1.0, 1.0)

    # jpeg
    # encoded_image = encoded_image.reshape([-1, 3, 128, 128])
    # if torch.rand(1)[0] > 0.1:
        # fact = 0.001 + 0.015*torch.rand(1)[0]
    # if global_step > args.jpeg_quality_delay:
    # encoded_image = (encoded_image + 1.) / 2.
    # encoded_image = jpeg_compress_decompress(encoded_image.cpu(), factor=jpeg_factor)
    # encoded_image = encoded_image * 2. - 1.
    # encoded_image = torch.clamp(encoded_image.to(device_id), -1.0, 1.0)
    
    return encoded_image