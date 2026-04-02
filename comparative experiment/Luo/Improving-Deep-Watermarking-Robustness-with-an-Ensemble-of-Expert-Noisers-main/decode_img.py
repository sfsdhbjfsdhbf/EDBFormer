# Configuration
import torch
import numpy as np
import random

def main():

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Create the models
    net_Encdec = EncoderDecoder(FLAGS).to(device)
    net_Dis = Discriminator(FLAGS).to(device)
    net_Gen = None

    net_Necst = NECST(FLAGS, device).to(device)

    # Load the checkpoint
    # checkpoint = torch.load('/home/wh/ywy/DIs/Improving-Deep-Watermarking-Robustness-with-an-Ensemble-of-Expert-Noisers-main/output/exp0/checkpoint/epoch150.pyt')
    checkpoint = torch.load('/home/wh/ywy/DIs/Improving-Deep-Watermarking-Robustness-with-an-Ensemble-of-Expert-Noisers-main/output/ours/checkpoint/epoch100.pyt')
    net_Encdec.load_state_dict(checkpoint['enc-dec-model'])
    # optim_EncDec.load_state_dict(checkpoint['enc-dec-optim'])
    # net_Dis.load_state_dict(checkpoint['discrim-model'])
    # optim_Dis.load_state_dict(checkpoint['discrim-optim'])
    # net_Gen.load_state_dict(checkpoint['generator-model'])
    # optim_Gen.load_state_dict(checkpoint['generator-optim'])
    net_Necst.load_state_dict(checkpoint['necst'])

    accs = []
    psnrs = []
    ssims = []
    lpipses = []
    # name = os.path.basename(f).split('.')[0]
    # name_splits = name.split('_')
    # # name_splits.pop(-1)
    # name = '_'.join(name_splits)
    # name_mesg = name.split('_')[-1]*/
    #
    # psnr_str = name_splits[1]
    # ssim_str = name_splits[2]
    # lpips_str = name_splits[3]
    # psnrs.append(float(psnr_str.replace('#', '.')))
    # ssims.append(float(ssim_str.replace('#', '.')))
    # lpipses.append(float(lpips_str.replace('#', '.')))

    # print(name)
    # image_pil = Image.open(os.path.join(ff,f))

    encoded_img = Image.open(os.path.join('saved_encoded_images__1', 'encoded_4.png'))
    encoded_img_1 = Image.open(os.path.join('saved_encoded_images__1', '4.png'))
    data_transforms = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    # transform from [0, 1] to [-1, 1]

    # transform from [0, 1] to [-1, 1]
    ori_image = data_transforms(encoded_img)
    ori_image_2 = data_transforms(encoded_img_1)
    ori_image.unsqueeze_(0)
    ori_image = ori_image.to(device)
    ori_image_2 = ori_image_2.to(device)
    ori_image_2.unsqueeze_(0)
    # # transform from [0, 1] to [-1, 1]
    decoded_messages = hidden_net.decode_on_images(ori_image)
    decoded_messages_2 = hidden_net.decode_on_images(ori_image_2)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_messages_2.detach().cpu().numpy().round().clip(0, 1)
    decoded_rounded_2 = decoded_rounded_2[0]
    decoded_rounded = decoded_rounded[0]
    ok_num = 0
    sum_num = len(decoded_rounded)
    for i in range(sum_num):
        if int(decoded_rounded[i]) == int(decoded_rounded_2[i]):
            ok_num += 1
        else:
            pass
    acc = ok_num / sum_num
    accs.append(acc)

    print(decoded_rounded)
    print(decoded_rounded_2)
    print("正确率：" + str(acc))