from email import utils
import numpy as np
# from sympy import N
import torch
import torch.nn as nn

import os
import sys
sys.path.append(os.path.join(os.path.abspath(__file__).split('HiDDeN')[0], 'HiDDeN'))

from options import HiDDenConfiguration
from model.discriminator import Discriminator
from model.encoder_decoder import EncoderDecoder
from vgg_loss import VGGLoss
from noise_layers.noiser import Noiser
import lpips
from model.encoder import Encoder
from model.decoder import Decoder
from torchvision.transforms import functional as FF






def Y_loss(origin_y, new_y):
    loss_fn = torch.nn.MSELoss(reduce=True, size_average=True)
    return loss_fn(origin_y, new_y).cuda()

def low_frequency_loss_for_dwt(ll_input, gt_input):
    loss_fn = torch.nn.MSELoss(reduce=True, size_average=True)
    loss = loss_fn(ll_input, gt_input)
    return loss.cuda()

import math

def distance_xy(y, N, s):
    return min(y, N/s) if y<=(N-y) else min((N-y), N/s)

def getMaskcos(N, s):
    N = N +1
    maskcos = torch.ones((N, N))
    for i in range(1, N+1):
        for j in range(1, N+1):
            x_item = (s/N)*math.pi*distance_xy(y=i, N=N, s=s) + math.pi
            y_item = (s/N)*math.pi*distance_xy(y=j, N=N, s=s) + math.pi
            maskcos[i-1, j-1] = (math.cos(x_item) + 1)*0.5*(math.cos(y_item) + 1)*0.5
    return maskcos[0:N-1,0:N-1]

maskcos = getMaskcos(128, 4)

def cal_weight_img_mse(encoded_images, images, fcos=10):
    mse_loss = nn.MSELoss(reduce=False).to(encoded_images.get_device())
    cost = mse_loss(encoded_images, images)
    cost = cost * (1 - maskcos).to(encoded_images.get_device())
    return cost.mean()*fcos

import math
from statistics import mean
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

def computePSNRForMultiFrame(origin,pred):
    anses = []
    for i in range(origin.shape[0]):
        anses.append(computePSNR(origin[i],pred[i]))
    return mean(anses)


import cv2

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    h = 5
    t = -5
    if img1.shape[0] <= 16 or img1.shape[1] <= 16:
        h = 2
        t = -2

    mu1 = cv2.filter2D(img1, -1, window)[h:t, h:t]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[h:t, h:t]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[h:t, h:t] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[h:t, h:t] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[h:t, h:t] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2):
    
    img1 = (img1.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(img1, 0, 255)

    img2 = (img2.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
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


def computeSSIMForMultiFrame(origin,pred):
    anses = []
    for i in range(origin.shape[0]):
        anses.append(calculate_ssim(origin[i],pred[i]))
    return mean(anses)


def get_secret_acc(secret_true, secret_pred):
    secret_pred = secret_pred.cpu()
    secret_true = secret_true.cpu()
    secret_pred = torch.round(secret_pred)
    correct_pred = torch.sum((secret_pred - secret_true) == 0, dim=1)
    str_acc = 1.0 - torch.sum((correct_pred - secret_pred.size()[1]) != 0).numpy() / correct_pred.size()[0]
    bit_acc = torch.sum(correct_pred).numpy() / secret_pred.numel()
    return 1.0 - bit_acc.item(), 1.0 - str_acc.item()


def getDCTChanMask(N, s):
    N = N +1
    maskcos = torch.ones((N, N))
    for i in range(1, N+1):
        for j in range(1, N+1):
            x_item = (s/N)*math.pi*distance_xy(y=i, N=N, s=s) + math.pi
            y_item = (s/N)*math.pi*distance_xy(y=j, N=N, s=s) + math.pi
            maskcos[i-1, j-1] = (math.cos(x_item) + 1)*0.5*(math.cos(y_item) + 1)*0.5
    return maskcos[0:N-1,0:N-1]





class Hidden:
    def __init__(self, configuration: HiDDenConfiguration, device: torch.device, noiser: Noiser, tb_logger):
        """
        :param configuration: Configuration for the net, such as the size of the input image, number of channels in the intermediate layers, etc.
        :param device: torch.device object, CPU or GPU
        :param noiser: Object representing stacked noise layers.
        :param tb_logger: Optional TensorboardX logger object, if specified -- enables Tensorboard logging
        """
        super(Hidden, self).__init__()

        self.encoder_decoder = EncoderDecoder(configuration, noiser).to(device)
        self.discriminator = Discriminator(configuration).to(device)
        # self.optimizer_enc_dec = None
        # self.optimizer_discrim = None
        self.optimizer_enc_dec = torch.optim.Adam(self.encoder_decoder.parameters(), lr=1e-4)
        self.optimizer_discrim = torch.optim.Adam(self.discriminator.parameters(), lr=1e-4)

       
        # zzw add lpips
        self.lpips_alex = lpips.LPIPS(net="alex", verbose=False)
        self.lpips_alex.to(device)

        self.cross_entropy = nn.BCELoss().to(device)

        if configuration.use_vgg:
            self.vgg_loss = VGGLoss(3, 1, False)
            self.vgg_loss.to(device)
        else:
            self.vgg_loss = None

        self.config = configuration
        self.device = device

        self.bce_with_logits_loss = nn.BCELoss().to(device)
        self.mse_loss = nn.MSELoss().to(device)

        # Defined the labels used for training the discriminator/adversarial loss
        self.cover_label = 1
        self.encoded_label = 0

        self.tb_logger = tb_logger
        if tb_logger is not None:
            # 在log中保存梯度信息
            from tensorboard_logger import TensorBoardLogger
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            encoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/encoder_out'))

            decoder_final = self.encoder_decoder.decoder._modules['linear']
            decoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/decoder_out'))

            discrim_final = self.discriminator._modules['linear']
            discrim_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/discrim_out'))

        self.weight_dct_loss = 1e-5
        # self.config.encoder_loss = 0.0

    def setoptimizer(self):
        self.optimizer_enc_dec = torch.optim.Adam(filter(lambda p: p.requires_grad, self.encoder_decoder.parameters()))
        self.optimizer_discrim = torch.optim.Adam(self.discriminator.parameters())


    def train_on_batch(self, batch: list, args = None, global_step=None):
        """
        Trains the network on a single batch consisting of images and messages
        :param batch: batch of training data, in the form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        images, messages = batch

        batch_size = images.shape[0]
        self.encoder_decoder.train()
        self.discriminator.train()
        with torch.enable_grad():
            # ---------------- Train the discriminator -----------------------------
            self.optimizer_discrim.zero_grad()
            # train on cover
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)

            d_on_cover = self.discriminator(images)
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover.float())
            d_loss_on_cover.backward()

            # train on fake
            encoded_images, noised_images, decoded_messages, middle_images, w_image, (image_dct, w_dct, origin_y, new_y, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w) = self.encoder_decoder(images, messages, args, global_step)
            
            w_image_temp = w_image
            if w_image != None:
                w_image = torch.mean(w_image)
            else:
                w_image = 0.5
            
            d_on_encoded = self.discriminator(encoded_images.detach())
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded.float())

            d_loss_on_encoded.backward()
            self.optimizer_discrim.step()

            # --------------Train the generator (encoder-decoder) ---------------------
            self.optimizer_enc_dec.zero_grad()
            # target label for encoded images should be 'cover', because we want to fool the discriminator
            d_on_encoded_for_enc = self.discriminator(encoded_images)
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded.float())

            if self.vgg_loss == None:
                g_loss_enc = self.mse_loss(encoded_images, images)
            else:
                vgg_on_cov = self.vgg_loss(images)
                vgg_on_enc = self.vgg_loss(encoded_images)
                g_loss_enc = self.mse_loss(vgg_on_cov, vgg_on_enc)
            
            # zzw add lpips_loss
            lpips_loss = torch.mean(self.lpips_alex(images, encoded_images))
            lpips_middle = torch.mean(self.lpips_alex(images, middle_images))
            encoder_middle_mse = self.mse_loss(middle_images, images)


            # zzw add y loss
            y_loss = Y_loss(origin_y, new_y)

            # zzw add dwt loss
            # low1 = image_dct.narrow(1, 0, 2)
            # low2 = w_dct.narrow(1, 0, 2)
            # dwt_loss = low_frequency_loss_for_dwt(low1, low2)
            psnr_value = computePSNRForMultiFrame(images, encoded_images)
            ssim_value = computeSSIMForMultiFrame(images, encoded_images)

            g_loss_dec = self.cross_entropy(decoded_messages, messages)
            g_loss_enc_cos = cal_weight_img_mse(encoded_images, images)


            if args.is_modify == False: 
                l2_loss_scale = min(args.l2_loss_scale * global_step / args.l2_loss_ramp, args.l2_loss_scale) 
                lpips_loss_scale = min(args.lpips_loss_scale * global_step / args.lpips_loss_ramp, args.lpips_loss_scale)
                secret_loss_scale = min(args.secret_loss_scale * global_step / args.secret_loss_ramp, args.secret_loss_scale)
            else: 
                l2_loss_scale_mid = args.m_l2_loss_scale_from_mid + min(args.m_l2_loss_scale_add_mid * (max(global_step - args.m_l2_loss_delay_mid, 0)) / args.m_l2_loss_ramp_mid, args.m_l2_loss_scale_add_mid)
                l2_loss_scale = args.m_l2_loss_scale_from + min(args.m_l2_loss_scale_add * (max(global_step - args.m_l2_loss_delay, 0)) / args.m_l2_loss_ramp, args.m_l2_loss_scale_add) 
                lpips_loss_scale = args.m_lpips_loss_scale_from + min(args.m_lpips_loss_scale_add * (max(global_step - args.m_lpips_loss_delay, 0)) / args.m_lpips_loss_ramp, args.m_lpips_loss_scale_add)
                secret_loss_scale = args.m_secret_loss_scale_from + min(args.m_secret_loss_scale_add * (max(global_step - args.m_secret_loss_delay, 0)) / args.m_secret_loss_ramp, args.m_secret_loss_scale_add)
            
            G_loss_scale = min(args.G_loss_scale * global_step / args.G_loss_ramp, args.G_loss_scale)
            l2_edge_gain = 0.0
            if global_step > args.l2_edge_delay:
                l2_edge_gain = min(args.l2_edge_gain * (global_step-args.l2_edge_delay) / args.l2_edge_ramp, args.l2_edge_gain)

            # zzw add stn loss
            stn_loss = self.mse_loss(noised_images, stn_wrap_noised_image)


            w_image_dis = abs(w_image-0.5)
            loss_w_image_wei = 0.0 + min(0.2 * (global_step - 0) / 30000, 0.2)
            loss_w_image = loss_w_image_wei * (0.75 + w_image_dis - (w_image_dis)*(w_image_dis))
            # print("loss_w_image now:", loss_w_image)

            cos_scale = lpips_loss_scale * 3.
            
            g_loss = l2_loss_scale * g_loss_enc \
                    + l2_loss_scale_mid * encoder_middle_mse \
                    + lpips_loss_scale * lpips_loss \
                    + l2_loss_scale_mid * lpips_middle \
                    + secret_loss_scale * g_loss_dec \
                    + G_loss_scale * g_loss_adv \
                    + cos_scale * g_loss_enc_cos \
                    + loss_w_image \
                    + 3. * stn_loss

            # g_loss = 1.5 * stn_loss

            # g_loss = (self.config.encoder_loss) * encoder_middle_mse \
            #         + (self.config.encoder_loss) * lpips_middle \
            #         + self.config.decoder_loss * g_loss_dec \
            #         + self.config.adversarial_loss * g_loss_adv \
            #         + self.config.encoder_loss * g_loss_enc_cos

            g_loss.backward()
            self.optimizer_enc_dec.step()

        bitwise_avg_err, _ = get_secret_acc(secret_true=messages, secret_pred=decoded_messages)

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'encoder_middle_mse': encoder_middle_mse.item(),
            'lpips_loss     ': lpips_loss.item(),   
            'lpips_middle   ': lpips_middle.item(),  
            'dec_mse        ': g_loss_dec.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item(),
            'w_image        ': w_image,
            'dwt_loss       ': 0.0,
            'y_loss         ': y_loss.item(),
            'psnr           ': psnr_value,
            'ssim           ': ssim_value,
            'encoder_middle_mse_cos_weight': g_loss_enc_cos,
            'stn_loss' : stn_loss.item(),
         

        }
        return losses, (encoded_images, noised_images, decoded_messages)

    def validate_on_batch(self, batch: list, args = None, global_step=None):
        """
        Runs validation on a single batch of data consisting of images and messages
        :param batch: batch of validation data, in form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        # if TensorboardX logging is enabled, save some of the tensors.
        if self.tb_logger is not None:
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            self.tb_logger.add_tensor('weights/encoder_out', encoder_final.weight)
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            self.tb_logger.add_tensor('weights/decoder_out', decoder_final.weight)
            discrim_final = self.discriminator._modules['linear']
            self.tb_logger.add_tensor('weights/discrim_out', discrim_final.weight)

        images, messages = batch

        batch_size = images.shape[0]

        self.encoder_decoder.eval()
        self.discriminator.eval()
        with torch.no_grad():
            d_target_label_cover = torch.full((batch_size, 1), self.cover_label, device=self.device)
            d_target_label_encoded = torch.full((batch_size, 1), self.encoded_label, device=self.device)
            g_target_label_encoded = torch.full((batch_size, 1), self.cover_label, device=self.device)

            d_on_cover = self.discriminator(images)
            d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover.float())

            encoded_images, noised_images, decoded_messages, middle_images, w_image, (image_dct, w_dct, origin_y, new_y, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w) = self.encoder_decoder(images, messages, args = args, global_step=global_step)

            w_image_temp = w_image
            if w_image != None:
                w_image = torch.mean(w_image)
            else:
                w_image = 0.5

            d_on_encoded = self.discriminator(encoded_images)
            d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded.float())

            d_on_encoded_for_enc = self.discriminator(encoded_images)
            g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded.float())

            if self.vgg_loss is None:
                g_loss_enc = self.mse_loss(encoded_images, images)
            else:
                vgg_on_cov = self.vgg_loss(images)
                vgg_on_enc = self.vgg_loss(encoded_images)
                g_loss_enc = self.mse_loss(vgg_on_cov, vgg_on_enc)

            # zzw add lpips_loss
            lpips_loss = torch.mean(self.lpips_alex(images, encoded_images))
            lpips_middle = torch.mean(self.lpips_alex(images, middle_images))
            encoder_middle_mse = self.mse_loss(middle_images, images)


            # zzw add y loss
            y_loss = Y_loss(origin_y, new_y)

            # zzw add dwt loss
            # low1 = image_dct.narrow(1, 0, 2)
            # low2 = w_dct.narrow(1, 0, 2)
            # dwt_loss = low_frequency_loss_for_dwt(low1, low2)

            psnr_value = computePSNRForMultiFrame(images, encoded_images)
            ssim_value = computeSSIMForMultiFrame(images, encoded_images)

            g_loss_dec = self.cross_entropy(decoded_messages, messages)
            g_loss_enc_cos = cal_weight_img_mse(encoded_images, images)

            if args.is_modify == False:
                l2_loss_scale = min(args.l2_loss_scale * global_step / args.l2_loss_ramp, args.l2_loss_scale) 
                lpips_loss_scale = min(args.lpips_loss_scale * global_step / args.lpips_loss_ramp, args.lpips_loss_scale)
                secret_loss_scale = min(args.secret_loss_scale * global_step / args.secret_loss_ramp, args.secret_loss_scale)
            else:
                l2_loss_scale_mid = args.m_l2_loss_scale_from_mid + min(args.m_l2_loss_scale_add_mid * (max(global_step - args.m_l2_loss_delay_mid, 0)) / args.m_l2_loss_ramp_mid, args.m_l2_loss_scale_add_mid)
                l2_loss_scale = args.m_l2_loss_scale_from + min(args.m_l2_loss_scale_add * (max(global_step - args.m_l2_loss_delay, 0)) / args.m_l2_loss_ramp, args.m_l2_loss_scale_add) 
                lpips_loss_scale = args.m_lpips_loss_scale_from + min(args.m_lpips_loss_scale_add * (max(global_step - args.m_lpips_loss_delay, 0)) / args.m_lpips_loss_ramp, args.m_lpips_loss_scale_add)
                secret_loss_scale = args.m_secret_loss_scale_from + min(args.m_secret_loss_scale_add * (max(global_step - args.m_secret_loss_delay, 0)) / args.m_secret_loss_ramp, args.m_secret_loss_scale_add)
            
            
            G_loss_scale = min(args.G_loss_scale * global_step / args.G_loss_ramp, args.G_loss_scale)
            l2_edge_gain = 0.0
            if global_step > args.l2_edge_delay:
                l2_edge_gain = min(args.l2_edge_gain * (global_step-args.l2_edge_delay) / args.l2_edge_ramp, args.l2_edge_gain)


            # zzw add stn loss
            stn_loss = self.mse_loss(noised_images, stn_wrap_noised_image)

            w_image_dis = abs(w_image-0.5)
            loss_w_image_wei = 0.0 + min(0.2 * (global_step - 0) / 30000, 0.2)
            loss_w_image = loss_w_image_wei * (0.75 + w_image_dis - (w_image_dis)*(w_image_dis))
            
            cos_scale = lpips_loss_scale * 3.

            g_loss = l2_loss_scale * g_loss_enc \
                    + l2_loss_scale_mid * encoder_middle_mse \
                    + lpips_loss_scale * lpips_loss \
                    + l2_loss_scale_mid * lpips_middle \
                    + secret_loss_scale * g_loss_dec \
                    + G_loss_scale * g_loss_adv \
                    + cos_scale * g_loss_enc_cos \
                    + loss_w_image \
                    + 3. * stn_loss


            # g_loss = (self.config.encoder_loss) * encoder_middle_mse \
            #         + (self.config.encoder_loss) * lpips_middle \
            #         + self.config.decoder_loss * g_loss_dec \
            #         + self.config.adversarial_loss * g_loss_adv \
            #         + self.config.encoder_loss * g_loss_enc_cos


        bitwise_avg_err, _ = get_secret_acc(secret_true=messages, secret_pred=decoded_messages)

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'encoder_middle_mse': encoder_middle_mse.item(),
            'lpips_loss     ': lpips_loss.item(),   
            'lpips_middle   ': lpips_middle.item(),  
            'dec_mse        ': g_loss_dec.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item(),
            'w_image        ': w_image,
            'dwt_loss       ': 0.0,
            'y_loss         ': y_loss.item(),
            'psnr           ': psnr_value,
            'ssim           ': ssim_value,
            'encoder_middle_mse_cos_weight': g_loss_enc_cos,
            'stn_loss' : stn_loss.item(),

        }
        return losses, (encoded_images, noised_images, decoded_messages, middle_images, w_image_temp, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w)
        

    def to_stirng(self):
        return '{}\n{}'.format(str(self.encoder_decoder), str(self.discriminator))
    

    def encode_on_images(self, batch: list):
        # zzw add: encode messages on images
        encoder = self.encoder_decoder.getEncoder()
        images, messages = batch
        encoder.eval()
        with torch.no_grad():
            encoded_images, middle_images, _, (y_dct, im_w1, _, _) = encoder(images, messages)
        return encoded_images, middle_images, (y_dct, im_w1)

    def decode_on_images(self, images): 
        # zzw add: decode messages from images
        decoder = self.encoder_decoder.getDecoder()
        decoder.eval()
        with torch.no_grad():
            decoded_message, image_with_wm_stn, y_dct_atten_w = decoder(images)
        return decoded_message