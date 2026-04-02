import os

import numpy as np
import random
import cv2
import torch
import torchgeometry

from PIL import Image, ImageOps
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

def get_rand_transform_matrix(image_size, d, batch_size):
    Ms = np.zeros((batch_size, 2, 3, 3))
    for i in range(batch_size):
        tl_x = random.uniform(-d, d)     # Top left corner, top
        tl_y = random.uniform(-d, d)    # Top left corner, left
        bl_x = random.uniform(-d, d)   # Bot left corner, bot
        bl_y = random.uniform(-d, d)    # Bot left corner, left
        tr_x = random.uniform(-d, d)     # Top right corner, top
        tr_y = random.uniform(-d, d)   # Top right corner, right
        br_x = random.uniform(-d, d)  # Bot right corner, bot
        br_y = random.uniform(-d, d)   # Bot right corner, right

        rect = np.array([
            [tl_x, tl_y],
            [tr_x + image_size, tr_y],
            [br_x + image_size, br_y + image_size],
            [bl_x, bl_y +  image_size]], dtype = "float32")

        dst = np.array([
            [0, 0],
            [image_size, 0],
            [image_size, image_size],
            [0, image_size]], dtype = "float32")

        M = cv2.getPerspectiveTransform(rect, dst)
        M_inv = np.linalg.inv(M)
        Ms[i, 0, :, :] = M_inv
        Ms[i, 1, :, :] = M
    Ms = torch.from_numpy(Ms).float()

    return Ms


import torchvision.transforms.functional as TF
encoded_img = Image.open(os.path.join('saved_encoded_images__1','encoded_2.png'))
encoded_img_1 = Image.open(os.path.join('saved_encoded_images__1','2.png'))
image1 = ImageOps.fit(encoded_img, (128,128))
image = TF.to_tensor(image1).to(device)

# transform from [0, 1] to [-1, 1]
image = image * 2 - 1
image.unsqueeze_(0)
M = get_rand_transform_matrix(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).cuda()
wrap_noised_image = torchgeometry.warp_perspective(image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
wrap_noised_image = torchgeometry.warp_perspective(wrap_noised_image, M[:, 0, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
print(wrap_noised_image)