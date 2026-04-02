import torch
import torch.nn
import argparse
import os
import numpy as np
from options import HiDDenConfiguration 
import lpips
import utils as u
from model.hidden import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import torchvision.utils

import random

import math
def computePSNR(origin,pred):
    origin = (origin.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(origin, 0, 255)

    pred = (pred.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(pred, 0, 255)

    origin = np.array(origin)
    origin = origin.astype(np.float32)
    pred = np.array(pred)
    pred = pred.astype(np.float32)
    mse = np.mean((origin/1.0 - pred/1.0) ** 2 )
    ans = None
    if mse < 1.0e-10:
        ans = 100
    else:
        ans = 10 * math.log10(255.0**2/mse)
    return ans * 0.01

import cv2

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2):
    
    img1 = (img1[0].cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(img1, 0, 255)

    img2 = (img2[0].cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(img2, 0, 255)

    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[0] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[i], img2[i]))
            return np.array(ssims).mean()
        elif img1.shape[0] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')



def randomCrop(img, height, width):
    assert img.shape[0] >= height
    assert img.shape[1] >= width
    x = np.random.randint(0, img.shape[1] - width)
    y = np.random.randint(0, img.shape[0] - height)
    img = img[y:y+height, x:x+width]
    return img

# keep low & high frequency mask
mask = torch.ones((1, 128, 128))
for i in range(128):
    for j in range(128):
        if 70 - i <= j and j <= 156 - i:
            mask[0,i,j] = 0.
        else:
            pass

# keep middle frequency mask
mask_mid = torch.ones((1, 128, 128))
for i in range(128):
    for j in range(128):
        if 70 - i <= j and j <= 156 - i:
            pass
        else:
            mask_mid[0,i,j] = 0.

# keep middle frequency mask for 8*8 dct
mask_mid_88 = torch.ones((1, 128, 128))
mask_item = torch.ones((1, 8, 8))
for i in range(8):
    for j in range(8):
        if 4 - i <= j and j <= 10 - i:
            pass
        else:
            mask_item[0,i,j] = 0.
for i in range(16):
    for j in range(16):
        mask_mid_88[:,i*8:i*8+8,j*8:j*8+8] = mask_item


def save_images_nolyone(original_images, epoch, folder, resize_to=None):
    images = original_images[:original_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)

    stacked_images = torch.cat([images], dim=0)
    filename = os.path.join(folder, '{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)

def save_images_for_encode(original_images, encoded_images, epoch, folder, resize_to=None):
    images = original_images[:original_images.shape[0], :, :, :].cpu()
    encoded_images = encoded_images[:encoded_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2
    encoded_images = (encoded_images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)
        encoded_images = F.interpolate(encoded_images, size=resize_to)

    stacked_images = torch.cat([(encoded_images - images) * 10.0], dim=0)
    filename = os.path.join(folder, '{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)

def main():
    if torch.cuda().is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    parser = argparse.ArgumentParser(description='Test trained models')
    parser.add_argument('--options-file', '-o', default='/media/whhh/My Passport/workplaceOfZZW/HiDDeN/runs/ytd_dwt_wrapstn_nolydropout_img128_m40 2022.07.18--19-26-40/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', default='/media/whhh/My Passport/workplaceOfZZW/HiDDeN/runs/ytd_dwt_wrapstn_nolydropout_img128_m40 2022.07.18--19-26-40/checkpoints/ytd_dwt_wrapstn_nolydropout_img128_m40--epoch-35.pyt', type=str, help='Model checkpoint file')
    parser.add_argument('--source-image', '-s', required=True, type=str,
                        help='The image to watermark')
    parser.add_argument('--msg', '-m', required=False, type=str,
                        help='The watermark message')
    args = parser.parse_args()

    train_options, hidden_config, noise_config = u.load_options(args.options_file)
    noiser = Noiser(noise_config, device)

    checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    u.model_from_checkpoint(hidden_net, checkpoint)
    
    
    name = os.path.basename(str(args.source_image)).split('.')[0]
    pathh = os.path.dirname(str(args.source_image))
    image_pil = Image.open(args.source_image)
    image = ImageOps.fit(image_pil, (128,128))
    image.save(os.path.join(pathh, name + "_origin.png"))
    
    
    # image = randomCrop(np.array(image_pil), hidden_config.H, hidden_config.W)
    image_tensor = TF.to_tensor(image).to(device)

    # transform from [0, 1] to [-1, 1]
    image_tensor = image_tensor * 2 - 1  
    image_tensor.unsqueeze_(0)

    args.msg = ''
    for i in range(hidden_config.message_length):
        if random.random() > 0.5:
            args.msg = args.msg + '1'
        else:
            args.msg = args.msg + '0'
    print("args.msg: ", args.msg)

    msg = list(str(args.msg).strip())
    for i in range(len(msg)):
        msg[i] = int(msg[i])
    msg = np.expand_dims(msg, 0)

    message = torch.Tensor(msg).to(device)
    encoded_images, middle_images, (y_dct, y_dct_cnn) = hidden_net.encode_on_images([image_tensor, message])
    
    
    
    # zzw add dct diff
    # y_dct1 = Image.fromarray((y_dct.squeeze(0).squeeze(0)).cpu().numpy())
    # y_dct1 = y_dct1.convert('L')
    # y_dct1.save(os.path.join(pathh, name + "_origin_dct.png"))
   

    # y_dct_cnn1 = Image.fromarray((y_dct_cnn.squeeze(0).squeeze(0)).cpu().numpy())
    # y_dct_cnn1 = y_dct_cnn1.convert('L')
    # y_dct_cnn1.save(os.path.join(pathh, name + "_cnn_dct.png"))
    


    # dct_diff = torch.abs(y_dct_cnn - y_dct)
    # minn = torch.min(dct_diff)
    # maxx = torch.max(dct_diff)
    # print(minn, maxx)
    # dct_diff = dct_diff / torch.abs(y_dct)

    # dct_diff = dct_diff * 20.

    
    # dct_diff = Image.fromarray((dct_diff.squeeze(0).squeeze(0)).cpu().numpy())
    # dct_diff = dct_diff.convert('L')
    # dct_diff.save(os.path.join(pathh, name + "_dct_diff.png"))



    save_images_for_encode(image_tensor, encoded_images, name + "_rgb_diff", pathh, resize_to=(128, 128))

    
    psnr = computePSNR(image_tensor, encoded_images)
    psnr = round(psnr, 4)
    ssim = calculate_ssim(image_tensor, encoded_images)
    ssim = round(ssim, 4)
    
    # zzw add lpips
    lpips_alex = lpips.LPIPS(net="alex", verbose=False)
    lpips_alex.to(device)
    lp = torch.mean(lpips_alex(image_tensor, encoded_images))
    lp = lp.item()
    lp = round(lp, 6)
    
    psnr_ssim_str = "_" + str(psnr) + "_" + str(ssim) + "_" + str(lp)
    psnr_ssim_str = psnr_ssim_str.replace('.', '#')
    save_images_nolyone(encoded_images.cpu(), name + psnr_ssim_str + "_encoded_" + args.msg, pathh, resize_to=(128, 128))
    message_detached = message.detach().cpu().numpy()
    print('original: {}'.format(message_detached))
    

if __name__ == '__main__':
    main()
