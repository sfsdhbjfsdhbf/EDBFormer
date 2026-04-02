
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


if torch.cuda().is_available():
    device = torch.device('cuda') 
else:
    device = torch.device('cpu')


parser = argparse.ArgumentParser(description='Test trained models')
parser.add_argument('--options-file', '-o', default='./runs/ytd_dct_A2B2C2D1E2F1_combinenoise_jpeg 2022.10.09--11-05-00/options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
parser.add_argument('--checkpoint-file', '-c', default='./runs/ytd_dct_A2B2C2D1E2F1_combinenoise_jpeg 2022.10.09--11-05-00/checkpoints/ytd_dct_A2B2C2D1E2F1_combinenoise_jpeg--epoch-62.pyt', type=str, help='Model checkpoint file')

args = parser.parse_args()
train_options, hidden_config, noise_config = u.load_options(args.options_file)
noiser = Noiser(noise_config, device)

checkpoint = torch.load(args.checkpoint_file)
hidden_net = Hidden(hidden_config, device, noiser, None)
u.model_from_checkpoint(hidden_net, checkpoint)


def encode_video():

    cap = cv2.VideoCapture("./see/test_frame_detector/test.mp4")
    wid = int(cap.get(3))
    hei = int(cap.get(4))
    framerate = int(cap.get(5))
    framenum = int(cap.get(7))
    # print(framenum)

    out = iio.get_writer("./see/test_frame_detector/encoded_video.mp4", format='ffmpeg', mode='I', fps=framerate, codec='libx264', pixelformat='yuv420p')
    out1 = iio.get_writer("./see/test_frame_detector/encoded_block.mp4", format='ffmpeg', mode='I', fps=framerate, codec='libx264', pixelformat='yuv420p')


    threshold = 2
    cnt = 0

    while(cap.isOpened()):
        print("start")
        try:
            a,b=cap.read()
            print(framenum, cnt)
            b_temp = b.copy()

            b, g, r=cv2.split(b_temp)
            b_temp=cv2.merge([r,g,b])

            image_tensor = torch.from_numpy(b_temp[0:128,-128:,:]).cuda()
            image_tensor = image_tensor.permute(2,0,1)
            image_tensor = image_tensor.unsqueeze(0)
            image_tensor = (image_tensor/255.) * 2 - 1
            print(image_tensor.shape)

            message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
            encoded_images, middle_images, (y_dct, y_dct_cnn) = hidden_net.encode_on_images([image_tensor, message])
            
            images = encoded_images[:encoded_images.shape[0], :, :, :][0].cpu()
            images = (images + 1) / 2
            images = images.mul_(255).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
            
            b_temp[0:128,-128:,:] = images[:,:,:]
            # b_temp[128,:,:] = 0
            # b_temp[:,-128,:] = 0

            out.append_data(b_temp)
            out1.append_data(images)

            im = Image.fromarray(images)
            im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+".jpg"))
            im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+".png"))
    

            cnt += 1
        except:
            break

    cap.release()
    out.close()
    out1.close()



def decode_video():
    cap = cv2.VideoCapture("./see/test_frame_detector/encoded_video.mp4")
    wid = int(cap.get(3))
    hei = int(cap.get(4))
    framerate = int(cap.get(5))
    framenum = int(cap.get(7))

    cnt = 0 
    bitwise_avg_err_sum = 0.0
    while(cap.isOpened()):
        print("start")
        try:
            a,b=cap.read()
            b_temp = b.copy()
            b, g, r=cv2.split(b_temp)
            b_temp=cv2.merge([r,g,b])

            im = Image.fromarray(b_temp[0:128,-128:,:])
            im.save(os.path.join("./see/test_frame_detector/frames", str(cnt)+"_todecode.png"))
    

            # image_tensor = torch.from_numpy(b_temp).cuda()
            image_tensor = torch.from_numpy(b_temp[0:128,-128:,:]).cuda()
            image_tensor = image_tensor.permute(2,0,1)
            image_tensor = image_tensor.unsqueeze(0)
            image_tensor = (image_tensor/255.) * 2 - 1
            decoded_messages = hidden_net.decode_on_images(image_tensor)

            message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
            bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)
            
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
        image = ImageOps.fit(image_pil, (128,128))
        image_tensor = TF.to_tensor(image).to(device)
        image_tensor = image_tensor * 2 - 1  
        image_tensor.unsqueeze_(0)

        decoded_messages = hidden_net.decode_on_images(image_tensor)
        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        # print('decoded: {}'.format(decoded_rounded))
        message = torch.Tensor(np.random.choice([0], (image_tensor.shape[0], hidden_config.message_length))).cuda()
        bitwise_avg_err, _ = get_secret_acc(secret_true=message, secret_pred=decoded_messages)
        print(bitwise_avg_err) 

if __name__ == '__main__':
    # decode_video()
    # encode_video()
    test_frames()

    
