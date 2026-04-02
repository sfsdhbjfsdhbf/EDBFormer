import torch
import torch.nn
import argparse
import os
import numpy as np
from options import HiDDenConfiguration

import utils as u
from model.hidden import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF

from model.jpeg import jpeg_compress_decompress
# import torch.nn.functional as F   
# import torchvision.utils 


def randomCrop(img, height, width):
    assert img.shape[0] >= height
    assert img.shape[1] >= width
    x = np.random.randint(0, img.shape[1] - width)
    y = np.random.randint(0, img.shape[0] - height)
    img = img[y:y+height, x:x+width]
    return img

import cv2

def sift_kp(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(image, None)
    kp_image = cv2.drawKeypoints(gray_image, kp, None)
    return kp_image, kp, des


def get_good_match(des1, des2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


def siftImageAlignment(img1, img2):
    _, kp1, des1 = sift_kp(img1)
    _, kp2, des2 = sift_kp(img2)
    goodMatch = get_good_match(des1, des2)
    if len(goodMatch) > 4:
        ptsA = np.float32([kp1[m.queryIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ptsB = np.float32([kp2[m.trainIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ransacReprojThreshold = 4
        H, status = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, ransacReprojThreshold)
        imgOut = cv2.warpPerspective(img2, H, (img1.shape[1], img1.shape[0]),
                                     flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return imgOut, H, status


def pad_black(img1, img2): # 填充黑色在右下方
    img_r = img1.shape[0] - img2.shape[0]  # 第0个维度填充到img1的像素点个数
    img_b = img1.shape[1] - img2.shape[1]  # 第1个维度填充到img1的像素点个数
    img2 = np.pad(img2, ((0, img_r), (0, img_b), (0, 0)), 'constant', constant_values=0)
    return img2


def my_sift(name):
    img1 = cv2.imread('./see/' + name + '.jpg')
    img2 = cv2.imread('./see/' + name + '_noised' + '.jpg')
    # print(img1.shape)
    # img2 = pad_black(img1, img2)# 填充黑色在右下方
    # cv2.imwrite('./img/222222.jpg', img2)
    # print(img2.shape)
    result, _, _ = siftImageAlignment(img1, img2)

    # 缩放
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(result, None)
    # print(kp[0].pt)
    # print(kp[1].pt)
    # print(kp[2].pt)

    # print(des)
    p = './see/' + name + '_noised' + '_sifted' + '.jpg'
    cv2.imwrite(p, result)

    return p 

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    parser = argparse.ArgumentParser(description='Test trained models')
    parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_m20 2022.12.07--20-21-13/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_m20 2022.12.07--20-21-13/checkpoints/video_ytd_dct_m20--epoch-7.pyt', type=str, help='Model checkpoint file')
    parser.add_argument('--source-image', '-s', required=True, type=str,
                        help='The image watermark')
    parser.add_argument('--need-sift', '-n', required=False, type=str,
                        help='if need sift operation')
    args = parser.parse_args()

    train_options, hidden_config, noise_config = u.load_options(args.options_file)
    noiser = Noiser(noise_config, device)

    checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    u.model_from_checkpoint(hidden_net, checkpoint)
    


    name = os.path.basename(str(args.source_image)).split('.')[0]
    # name = name[:-7]
    name_splits = name.split('_')
    # print(name_splits)
    name_splits.pop(-1)
    # print(name_splits)
    name = '_'.join(name_splits)
    # print(new_name)
    name_mesg = name.split('_')[-1]

    print(name)
    
    image_pil = Image.open(args.source_image)
    image = ImageOps.fit(image_pil, (128,128))
    image_tensor = TF.to_tensor(image).to(device)

    # transform from [0, 1] to [-1, 1]
    image_tensor = image_tensor * 2 - 1  
    image_tensor.unsqueeze_(0)


    # fact = 0.0005
    # image_tensor = jpeg_compress_decompress(image_tensor.cpu(), factor=fact)
    # image_tensor = torch.clamp(image_tensor.cuda(), -1.0, 1.0)
    

    decoded_messages = hidden_net.decode_on_images(image_tensor)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    print('decoded: {}'.format(decoded_rounded))
    print('origin: ' + name_mesg)
    msg_decode = decoded_rounded[0]
    ok_num = 0
    sum_num = len(name_mesg)
    for i in range(sum_num):
        if int(msg_decode[i]) == int(name_mesg[i]):
            ok_num += 1
        else:
            pass
    acc = str(ok_num / sum_num)
    print("正确率：" + acc)

    # image.save("./see/" + name.split('_')[0] + "_" + acc + "_cal.png")
            

    
    

if __name__ == '__main__':
    main()
