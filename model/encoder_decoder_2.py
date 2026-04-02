import torch.nn as nn
from model.cvt_encoder_2 import Encoder
from model.cvt_decoder_2 import Decoder
from options import HiDDenConfiguration
from noise_layers.noiser import Noiser
from model.transform_net import transform_net
from PIL import Image, ImageOps
import numpy as np
import random
import cv2
import torch
# import torchgeometry

class EncoderDecoder(nn.Module):
    """
    Combines Encoder->Noiser->Decoder into single pipeline.
    The input is the cover image and the watermark message. The module inserts the watermark into the image
    (obtaining encoded_image), then applies Noise layers (obtaining noised_image), then passes the noised_image
    to the Decoder which tries to recover the watermark (called decoded_message). The module outputs
    a three-tuple: (encoded_image, noised_image, decoded_message)
    """
    def __init__(self, config: HiDDenConfiguration, noiser: Noiser):

        super(EncoderDecoder, self).__init__()
        self.encoder = Encoder(config)
        self.noiser = noiser

        self.decoder = Decoder(config)

        self.tn = transform_net

    def forward(self, image, message, args = None, global_step = 1111):
        encoded_image = self.encoder(image, message)
        # print("encoded_image", encoded_image.get_device())

        noised_image = encoded_image

        #noised_image = self.noiser([noised_image, image])[0]

        # zzw add trsnaform_net
        noised_image = self.tn(encoded_image=noised_image, args=args, global_step=global_step)
        # print("noised_image", noised_image.get_device())
        # zzw add wrap
        # ran = 5
        # ran = random.randint(0, 5)
        # if ran == 0:
        # #     # 正面拍照
        #     M = self.get_rand_transform_matrix(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).to(image.get_device())
        #     wrap_noised_image = torchgeometry.warp_perspective(noised_image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        #     wrap_noised_image = torchgeometry.warp_perspective(wrap_noised_image, M[:, 0, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        # elif ran == 1:
        #     # top photo
        #     M = self.get_rand_transform_matrix_topphoto(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).to(image.get_device())
        #     wrap_noised_image = torchgeometry.warp_perspective(noised_image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        # elif ran == 2:
        #     # right photo
        #     M = self.get_rand_transform_matrix_rightphoto(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).to(image.get_device())
        #     wrap_noised_image = torchgeometry.warp_perspective(noised_image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        # elif ran == 3:
        #     # bottom photo
        #     M = self.get_rand_transform_matrix_bottomphoto(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).to(image.get_device())
        #     wrap_noised_image = torchgeometry.warp_perspective(noised_image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        # elif ran == 4:
        #     # left photo
        #     M = self.get_rand_transform_matrix_leftphoto(image_size=image.shape[-1],d=np.floor(image.shape[-1] * 0.1),batch_size=image.shape[0]).to(image.get_device())
        #     wrap_noised_image = torchgeometry.warp_perspective(noised_image, M[:, 1, :, :], dsize=(image.shape[-1], image.shape[-1]), flags='bilinear')
        # elif ran==5 :
        wrap_noised_image = noised_image
        decoded_message = self.decoder(wrap_noised_image)
        return encoded_image,  decoded_message

    def get_rand_transform_matrix(self, image_size, d, batch_size):
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(0, d)     # Top left corner, top
            tl_y = random.uniform(0, d)    # Top left corner, left
            bl_x = random.uniform(0, d)   # Bot left corner, bot
            bl_y = random.uniform(-d, 0)    # Bot left corner, left
            tr_x = random.uniform(-d, 0)     # Top right corner, top
            tr_y = random.uniform(0, d)   # Top right corner, right
            br_x = random.uniform(-d, 0)  # Bot right corner, bot
            br_y = random.uniform(-d, 0)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")

            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms

    def get_rand_transform_matrix_leftphoto(self, image_size, d, batch_size):
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(0, d)     # Top left corner, top
            tl_y = random.uniform(0, d)    # Top left corner, left
            bl_x = random.uniform(0, d)   # Bot left corner, bot
            bl_y = random.uniform(-d, 0)    # Bot left corner, left
            tr_x = random.uniform(-d, 0)     # Top right corner, top
            tr_y = random.uniform(d, 2*d)   # Top right corner, right
            br_x = random.uniform(-d, 0)  # Bot right corner, bot
            br_y = random.uniform(-2*d, -d)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")

            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms

    def get_rand_transform_matrix_topphoto(self, image_size, d, batch_size):
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(0, d)     # Top left corner, top
            tl_y = random.uniform(0, d)    # Top left corner, left
            bl_x = random.uniform(d, 2*d)   # Bot left corner, bot
            bl_y = random.uniform(-d, 0)    # Bot left corner, left
            tr_x = random.uniform(-d, 0)     # Top right corner, top
            tr_y = random.uniform(0, d)   # Top right corner, right
            br_x = random.uniform(-2*d, -d)  # Bot right corner, bot
            br_y = random.uniform(-d, 0)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")

            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms

    def get_rand_transform_matrix_rightphoto(self, image_size, d, batch_size):
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(0, d)     # Top left corner, top
            tl_y = random.uniform(d, 2*d)    # Top left corner, left
            bl_x = random.uniform(0, d)   # Bot left corner, bot
            bl_y = random.uniform(-2*d, -d)    # Bot left corner, left
            tr_x = random.uniform(-d, 0)     # Top right corner, top
            tr_y = random.uniform(0, d)   # Top right corner, right
            br_x = random.uniform(-d, 0)  # Bot right corner, bot
            br_y = random.uniform(-d, 0)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")

            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms

    def get_rand_transform_matrix_bottomphoto(self, image_size, d, batch_size):
        Ms = np.zeros((batch_size, 2, 3, 3))
        for i in range(batch_size):
            tl_x = random.uniform(d, 2*d)     # Top left corner, top
            tl_y = random.uniform(0, d)    # Top left corner, left
            bl_x = random.uniform(0, d)   # Bot left corner, bot
            bl_y = random.uniform(-d, 0)    # Bot left corner, left
            tr_x = random.uniform(-2*d, -d)     # Top right corner, top
            tr_y = random.uniform(0, d)   # Top right corner, right
            br_x = random.uniform(-d, 0)  # Bot right corner, bot
            br_y = random.uniform(-d, 0)   # Bot right corner, right

            rect = np.array([
                [tl_x, tl_y],
                [tr_x + image_size-1, tr_y],
                [br_x + image_size-1, br_y + image_size-1],
                [bl_x, bl_y +  image_size-1]], dtype = "float32")

            offset = int(image_size*0.1)
            rect_inv = np.array([
                [tl_x+random.uniform(-offset, offset), tl_y+random.uniform(-offset, offset)],
                [tr_x + image_size-1-random.uniform(-offset, offset), tr_y+random.uniform(-offset, offset)],
                [br_x + image_size-1-random.uniform(-offset, offset), br_y + image_size-1-random.uniform(-offset, offset)],
                [bl_x+random.uniform(-offset, offset), bl_y +  image_size-1-random.uniform(-offset, offset)]], dtype = "float32")


            dst = np.array([
                [0, 0],
                [image_size-1, 0],
                [image_size-1, image_size-1],
                [0, image_size-1]], dtype = "float32")

            M = cv2.getPerspectiveTransform(dst, rect)
            M_inv = cv2.getPerspectiveTransform(rect_inv, dst)
            # print(M)
            # M_inv = np.linalg.inv(M)
            Ms[i, 0, :, :] = M_inv
            Ms[i, 1, :, :] = M
        Ms = torch.from_numpy(Ms).float()

        return Ms


    def getEncoder(self):
        return self.encoder

    def getDecoder(self):
        return self.decoder
    def decode_on_photo(self,image,args):
        image = transform_net(encoded_image=image,args=args,global_step=1111)
        wrap_noised_image = image
        decoded_mes = self.decoder(wrap_noised_image)
        return decoded_mes