
import cv2
import imageio.v2 as iio
import argparse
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
from einops import rearrange, repeat
import csv



def getDCTM(size):
    h = size[0]
    w = size[1]
    dctm = torch.ones((h,w))
    for i in range(h):
        for j in range(w):
            c = math.sqrt(1.0/h) if i==0 else math.sqrt(2.0/h)
            dctm[i, j] = c * math.cos( (j + 0.5) * math.pi * i / h)
  
    return dctm

dctm = getDCTM((8,8))
dctm_T = dctm.transpose(0, 1)
dctm_inv = torch.inverse(dctm)   # dctm.inverse()
dctm_T_inv = dctm_T.inverse() 
   
def my_dct2d(input, dctm=dctm, dctm_T=dctm_T):
    # input (b,8,8)
    dctm = dctm.unsqueeze(0)
    dctm = dctm.expand(input.shape)
    dctm = dctm.to(input.device)
    dctm_T = dctm_T.unsqueeze(0)
    dctm_T = dctm_T.expand(input.shape)
    dctm_T = dctm_T.to(input.device)

    temp = torch.bmm(dctm, input)
    ans = torch.bmm(temp, dctm_T)
    return ans
    
def my_idct2d(input, dctm_inv=dctm_inv, dctm_T_inv=dctm_T_inv):
    # input (b,8,8)
    dctm_inv = dctm_inv.unsqueeze(0)
    dctm_inv = dctm_inv.expand(input.shape)
    dctm_inv = dctm_inv.to(input.device)
    dctm_T_inv = dctm_T_inv.unsqueeze(0)
    dctm_T_inv = dctm_T_inv.expand(input.shape)
    dctm_T_inv = dctm_T_inv.to(input.device)

    temp = torch.bmm(dctm_inv, input)
    ans = torch.bmm(temp, dctm_T_inv)
    return ans


def dct_dxc(imgs):
    # imgs = imgs.squeeze(1)
    item_list = rearrange(imgs, 'b (h p1) (w p2) -> (b h w) p1 p2', p1=8, p2=8)
    item_list = my_dct2d(item_list)
    item_list = rearrange(item_list, '(b h w) p1 p2 -> b (p1 p2) h w', h=imgs.shape[1]//8, w=imgs.shape[2]//8)
    # item_list = item_list.unsqueeze(1)
    return item_list
    
def idct_dxc(imgs):
    # imgs = imgs.squeeze(1)
    item_list = rearrange(imgs, 'b (p1 p2) h w -> (b h w) p1 p2', p1=8, p2=8)
    item_list = my_idct2d(item_list)
    item_list = rearrange(item_list, '(b h w) p1 p2 -> b (h p1) (w p2)', h=imgs.shape[2], w=imgs.shape[3])
    # item_list = item_list.unsqueeze(1)
    return item_list

def rgb2ycbcr_batch(images, cuda=False):
    # im (3,H,W)
    r = images[:,0,:,:]  #(N,H,W)
    g = images[:,1,:,:]
    b = images[:,2,:,:]

    Y = (r*65.481 + g*128.553 + b*24.966 + 16.0).unsqueeze(1)
    Cb = (r*-37.797 - g*74.203 + b*112.0 + 128.0).unsqueeze(1)
    Cr = (r*112.0 - g*93.786 - b*18.214 + 128.0).unsqueeze(1)

    YCbCr = torch.cat([Y, Cb, Cr], dim=1)

    return YCbCr

def DoOneImg(tensor_img):
    # image_pil = Image.open(path)
    # image = ImageOps.fit(image_pil, (128,128))
    # image.save(os.path.join(pathh, name + "_origin.png"))
    # image_tensor = TF.to_tensor(image_pil) #* 255.
    # image_tensor.unsqueeze_(0)
    # print(image_tensor)

    # transform from [0, 1] to [-1, 1]
    # image_tensor = image_tensor * 2 - 1

    image_tensor = tensor_img / 255.
    img_ycbcr = rgb2ycbcr_batch(image_tensor)
    img_y = img_ycbcr[:,0,:,:] - 128.
    # print(img_y.shape)

    block_list = rearrange(img_y, 'b (h p1) (w p2) -> (b h w) p1 p2', p1=8, p2=8)
    block_list = my_dct2d(block_list)
    # print(block_list[0])

    q_matrix = torch.tensor([
                [500,300,10,16,24,40,51,61],
                [300,12,14,19,26,58,60,55],
                [14,13,16,24,40,57,69,56],
                [14,17,22,29,51,87,80,62],
                [18,22,37,56,68,109,103,77],
                [24,35,55,64,81,104,113,92],
                [49,64,78,87,103,121,120,101],
                [72,92,95,98,112,100,103,99]
                ], dtype=torch.float32).cuda()
    # print(q_matrix)

    q_block_list = block_list / q_matrix
    # print(q_block_list[0])

    q_block_list = rearrange(q_block_list, 'b p1 p2 -> b (p1 p2)')
    q_block_list = torch.abs(q_block_list)
    q_block_list_tag = (q_block_list >= 1.0) + 0
    q_block_not0_sum = torch.sum(q_block_list_tag, dim=-1)
    # print(q_block_list_tag.shape)
    # print(q_block_not0_sum.shape)

    q_block_not0_sum_reshape = rearrange(q_block_not0_sum, '(b h w) -> b h w', h=image_tensor.shape[-2]//8, w=image_tensor.shape[-1]//8)
    q_block_not0_sum_reshape_one = q_block_not0_sum_reshape[0]
    ndarr = q_block_not0_sum_reshape_one.mul(4).clamp_(0, 255).to('cpu', torch.uint8).numpy()
    # im = Image.fromarray(ndarr)
    # im = ImageOps.fit(im, (128,128))
    # im.save("./map.png")

    q_block_not0_sum_reshape = rearrange(q_block_not0_sum, '(b h w) -> b (h w)', h=image_tensor.shape[-2]//8, w=image_tensor.shape[-1]//8)
    # print(q_block_not0_sum_reshape.shape
    q_block_not0_sum_reshape_mean = torch.mean(q_block_not0_sum_reshape.float(), dim=-1)
    # print("q_block_not0_sum_reshape_mean", q_block_not0_sum_reshape_mean)


    # block_list_ee = block_list / q_matrix
    # block_list_ee = rearrange(block_list_ee, 'b p1 p2 -> b (p1 p2)')
    # block_list_ee = torch.abs(block_list_ee)
    # block_list_ee = torch.sum(block_list_ee, dim=-1)
    # block_ee_sum_reshape = rearrange(block_list_ee, '(b h w) -> b h w', h=16, w=16)
    # print(block_ee_sum_reshape[0])

    return q_block_not0_sum_reshape_mean.item()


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
        t =  -2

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


if torch.cuda.is_available():
    device = torch.device('cuda') 
else:
    device = torch.device('cpu')


parser = argparse.ArgumentParser(description='Test trained models')
# parser.add_argument('--options-file', '-o', default='./runs/test 2022.10.12--19-30-44/options-and-config.pickle', type=str,
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/test 2022.10.12--19-30-44/checkpoints/test--epoch-680.pyt', type=str, help='Model checkpoint file')


# parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_m15_b50 2022.12.08--20-18-26/options-and-config.pickle', type=str,
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_m15_b50 2022.12.08--20-18-26/checkpoints/video_ytd_dct_m15_b50--epoch-85.pyt', type=str, help='Model checkpoint file')

# parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_wrapstn_ch512_m30_b50_s128 2022.12.18--22-25-17/options-and-config.pickle', type=str, 
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_wrapstn_ch512_m30_b50_s128 2022.12.18--22-25-17/checkpoints/video_ytd_dct_wrapstn_ch512_m30_b50_s128--epoch-110.pyt', type=str, help='Model checkpoint file')

# parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_wrapsthtrue_multinoise_ch512_b50_m30_s128 2022.12.22--11-16-30/options-and-config.pickle', type=str, 
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_wrapsthtrue_multinoise_ch512_b50_m30_s128 2022.12.22--11-16-30/checkpoints/video_ytd_dct_wrapsthtrue_multinoise_ch512_b50_m30_s128--epoch-85.pyt', type=str, help='Model checkpoint file')

# parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_multinoise_ch512_b50_m30_s128 2022.12.25--20-42-15/options-and-config.pickle', type=str, 
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_multinoise_ch512_b50_m30_s128 2022.12.25--20-42-15/checkpoints/video_ytd_dct_multinoise_ch512_b50_m30_s128--epoch-116.pyt', type=str, help='Model checkpoint file')

# parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_multinoise_ch512_b50_m90_s128 2023.01.28--18-19-24/options-and-config.pickle', type=str, 
#                         help='The file where the simulation options are stored.')
# parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_multinoise_ch512_b50_m90_s128 2023.01.28--18-19-24/checkpoints/video_ytd_dct_multinoise_ch512_b50_m90_s128--epoch-649.pyt', type=str, help='Model checkpoint file')


parser.add_argument('--options-file', '-o', default='./runs/video_ytd_dct_multinoise_ch512_b50_m60_s128 2022.12.29--10-31-36/options-and-config.pickle', type=str, 
                        help='The file where the simulation options are stored.')
parser.add_argument('--checkpoint-file', '-c', default='./runs/video_ytd_dct_multinoise_ch512_b50_m60_s128 2022.12.29--10-31-36/checkpoints/video_ytd_dct_multinoise_ch512_b50_m60_s128--epoch-5472.pyt', type=str, help='Model checkpoint file')


args = parser.parse_args()
train_options, hidden_config, noise_config = u.load_options(args.options_file)
noiser = Noiser(noise_config, device)

checkpoint = torch.load(args.checkpoint_file)
hidden_net = Hidden(hidden_config, device, noiser, None)
u.model_from_checkpoint(hidden_net, checkpoint)

lpips_alex = lpips.LPIPS(net="alex", verbose=False).cuda()




yuzhi = 2.
frame_jg = 1
h_begin = 0 
w_begin = 0 

def encode_video(message): 

    cap = cv2.VideoCapture("./see/test_frame_detector/test.mp4")
    wid = int(cap.get(3))
    hei = int(cap.get(4))
    framerate = int(cap.get(5))
    framenum = int(cap.get(7))
    # print(framenum)

    # out = iio.get_writer('./see/test_frame_detector/encoded_video.mp4', fps=framerate, codec="MPEG-4")
    # out1 = iio.get_writer('./see/test_frame_detector/encoded_block.mp4', fps=framerate, codec="h264")


    out = iio.get_writer("./see/test_frame_detector/encoded_video.mp4", format='ffmpeg', mode='I', fps=framerate, codec='libx264', pixelformat='yuv420p', quality=5)
    out1 = iio.get_writer("./see/test_frame_detector/encoded_block.mp4", format='ffmpeg', mode='I', fps=framerate, codec='libx264', pixelformat='yuv420p')


    cnt = 0
    print("encode_video")
    while(cap.isOpened()):
        
        try:
        # if True:
            a,b=cap.read()
            # print(framenum, cnt)
            b_temp = b.copy()

            b, g, r=cv2.split(b_temp)
            b_temp=cv2.merge([r,g,b])
            b_temp_temp = b_temp.copy()

            
            if cnt%frame_jg == 0:
                
                image_tensor = torch.from_numpy(b_temp[h_begin:h_begin+128,w_begin:w_begin+128,:]).cuda()
                image_tensor = image_tensor.permute(2,0,1)
                image_tensor = image_tensor.unsqueeze(0)
              
                s = DoOneImg(tensor_img=image_tensor)
               
                if s >= yuzhi:
                    
                    image_tensor = (image_tensor/255.) * 2 - 1
                    # print(image_tensor.shape)

                    # message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
                    encoded_images, middle_images, (y_dct, y_dct_cnn) = hidden_net.encode_on_images([image_tensor, message])
                    
                    images = middle_images[:encoded_images.shape[0], :, :, :][0].cpu()
                    images = (images + 1) / 2
                    images = images.mul_(255).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
                    
                    b_temp[h_begin:h_begin+128,w_begin:w_begin+128,:] = images[:,:,:]
                    # b_temp[128,:,:] = 0
                    # b_temp[:,-128,:] = 0

                    out.append_data(b_temp)
                    out1.append_data(images)

                    psnr_value = computePSNRForMultiFrame(image_tensor, encoded_images)
                    ssim_value = computeSSIMForMultiFrame(image_tensor, encoded_images)
                    lpips_loss = (torch.mean(lpips_alex(image_tensor, encoded_images))).item()

                    print(framenum, cnt, s, psnr_value, ssim_value, lpips_loss)
                else:
                    out.append_data(b_temp_temp)
                    out1.append_data(b_temp_temp[h_begin:h_begin+128,w_begin:w_begin+128,:])
            else:
                out.append_data(b_temp_temp)
                out1.append_data(b_temp_temp[h_begin:h_begin+128,w_begin:w_begin+128,:])

            # im = Image.fromarray(b_temp)
            # im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+".jpg"))
            # im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+".png"))
    

            cnt += 1
        except:
            break

    cap.release()
    out.close()
    out1.close()



def decode_video(message):
    decoded_messages_sum = None

    cap = cv2.VideoCapture("./see/test_frame_detector/encoded_video.mp4")
    wid = int(cap.get(3))
    hei = int(cap.get(4))
    framerate = int(cap.get(5))
    framenum = int(cap.get(7))

    cnt = 0 
    nums = 0
    bitwise_avg_err_sum = 0.0
    print("decode_video")
    while(cap.isOpened()):
        
        try:
        # if True:
            a,b=cap.read()
            b_temp = b.copy()
            b, g, r=cv2.split(b_temp)
            b_temp=cv2.merge([r,g,b])

            # im = Image.fromarray(b_temp[0:128,-128:,:])
            # im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+"_todecode.png"))
    

            # image_tensor = torch.from_numpy(b_temp).cuda()
            
            if cnt%frame_jg == 0:
                im = Image.fromarray(b_temp[h_begin:h_begin+128,w_begin:w_begin+128,:])
                

                image_tensor = torch.from_numpy(b_temp[h_begin:h_begin+128,w_begin:w_begin+128,:]).cuda()
                image_tensor = image_tensor.permute(2,0,1)
                image_tensor = image_tensor.unsqueeze(0)
                s = DoOneImg(tensor_img=image_tensor)
                if s >= yuzhi:
                    im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+".png"))
            

                    image_tensor = (image_tensor/255.) * 2 - 1

                    decoded_messages = hidden_net.decode_on_images(image_tensor)

                    if decoded_messages_sum == None:
                        decoded_messages_sum = decoded_messages
                    else:
                        decoded_messages_sum += decoded_messages
                        

                    # message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
                    bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)
                
                    # print(framenum, cnt, s, bitwise_avg_err)

                    with open("./see/csv1.csv", 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        row_to_write = [s, bitwise_avg_err]
                        writer.writerow(row_to_write)

                    bitwise_avg_err_sum = bitwise_avg_err_sum+bitwise_avg_err
                    nums +=1

            cnt += 1
        except:
            break
    print("bitwise_avg_err_sum avg:", bitwise_avg_err_sum/nums)
    cap.release()

    decoded_messages_sum /= nums
    print(decoded_messages_sum)
    bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages_sum)            
    print("decoded_messages_sum avg err:" , bitwise_avg_err)

    return bitwise_avg_err, bitwise_avg_err_sum/nums


def decode_video_block():
    cap = cv2.VideoCapture("./see/test_frame_detector/encoded_block.mp4")
    wid = int(cap.get(3))
    hei = int(cap.get(4))
    framerate = int(cap.get(5))
    framenum = int(cap.get(7))

    cnt = 0 
    bitwise_avg_err_sum = 0.0
    print("decode_video_block")
    while(cap.isOpened()):
        
        try:
            a,b=cap.read()
            b_temp = b.copy()
            b, g, r=cv2.split(b_temp)
            b_temp=cv2.merge([r,g,b])

            im = Image.fromarray(b_temp)
            # im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+"_todecode_block.png"))
    

            # image_tensor = torch.from_numpy(b_temp).cuda()
            image_tensor = torch.from_numpy(b_temp[0:128,-128:,:]).cuda()
            image_tensor = image_tensor.permute(2,0,1)
            image_tensor = image_tensor.unsqueeze(0)
            image_tensor = (image_tensor/255.) * 2 - 1
            decoded_messages = hidden_net.decode_on_images(image_tensor)

            # message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
            bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)
            
            if cnt%30 == 0 or cnt==128 or cnt==256:
                print(framenum, cnt, bitwise_avg_err)

            bitwise_avg_err_sum = bitwise_avg_err_sum+bitwise_avg_err
            cnt += 1
        except:
            break
    print("bitwise_avg_err_sum avg:", bitwise_avg_err_sum/cnt)
    cap.release()


def test_frames():
    for i in range(100):
        image_pil = Image.open(os.path.join("./see/test_frame_detector/frames", str(i)+".jpg"))
        # image = ImageOps.fit(image_pil, (128,128))
        image_tensor = TF.to_tensor(image_pil).to(device)
        image_tensor = image_tensor[:,h_begin:h_begin+128,w_begin:w_begin+128] * 2 - 1  
        image_tensor.unsqueeze_(0)

        decoded_messages = hidden_net.decode_on_images(image_tensor)
        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        # print('decoded: {}'.format(decoded_rounded))
        # message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
        bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)
        print(bitwise_avg_err) 

if __name__ == '__main__':
    
    s = 0.
    s_avg = 0.
    n = 20
    for i in range(n):
        message = torch.Tensor(np.random.choice([0, 1], (1, hidden_config.message_length))).cuda()
        encode_video(message=message)

        # convert_cmd = 'ffmpeg -threads 4 -i ./see/test_frame_detector/src_video_name -vcodec libx264 -preset fast -crf 10 ./see/test_frame_detector/dest_video_name'
        # cmd = convert_cmd.replace('src_video_name', "encoded_video.mp4").replace("dest_video_name","encoded_video1.mp4")
        # os.popen(cmd)

        sum_avg_err, avg_err = decode_video(message=message)
        s += sum_avg_err
        s_avg += avg_err
        message = message[0]
        print(message.sum())

    print(s/n)
    print(s_avg/n)



    
