import os
import yaml
# import model
import numpy as np
from easydict import EasyDict
from torch import optim

import model_double_branch
import utils
import torch
from torch.utils.tensorboard import SummaryWriter
import lpips
with open('./cfg/setting_double.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
device = torch.device('cuda',1)
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)

if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)


def main():
    log_path = os.path.join(args.logs_path, str(args.exp_name))
    train_folder='/home/wh/ywy/HiDDen_vit/mirflickr/train'
    val_folder='/home/wh/ywy/HiDDen_vit/mirflickr/val'
    batch_size=args.batch_size
    # dataset = StegaData(args.train_path, args.secret_size, size=(400, 400))
    # dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    encoder = torch.load('./saved_models_double/encoder_epoch_80.pth')
    decoder = torch.load('./saved_models_double/decoder_epoch_80.pth')
    train_data, val_data = utils.get_data_loaders(train_folder, val_folder,batch_size)
    discriminator = model_double_branch.Discriminator()
    lpips_alex = lpips.LPIPS(net="alex", verbose=False)
    if args.cuda:
        encoder = encoder.cuda()
        decoder = decoder.cuda()
        discriminator = discriminator.cuda()
        lpips_alex.cuda()
    total_psnr = 0
    total_ssim = 0
    total_lpips = 0
    max_psnr = 0
    max_ssim = 0
    max_lpips = 0
    num_batches = 0
    height = 400
    width = 400
    epochs = 150
    total_steps = len(train_data.dataset) // args.batch_size + 1
    global_step = 0
    rnd_tran = min(args.rnd_trans * global_step / args.rnd_trans_ramp, args.rnd_trans)
    rnd_tran = np.random.uniform() * rnd_tran
    Ms = utils.get_rand_transform_matrix(width, np.floor(width * rnd_tran), args.batch_size)
    Ms = Ms.cuda()
    # if global_step % 10 == 0:
    print('validation:')
    for img,_ in val_data:
        secret_input = torch.Tensor(np.random.choice([0, 1], (args.batch_size, args.secret_size)))
        if args.cuda:
            img = img.cuda()
            secret_input = secret_input.cuda()
            encoded_img,decoded_mes = model_double_branch.validation(encoder, decoder,  secret_input, img,
                                                                     args.borders, Ms,  args, global_step, )
        psnr_value = utils.computePSNRForMultiFrame(img, encoded_img)
        ssim_value = utils.computeSSIMForMultiFrame(img, encoded_img)
        lpips_loss = torch.mean(lpips_alex(img, encoded_img))
        bitwise_avg_err, _ = utils.get_secret_acc(secret_true=secret_input, secret_pred=decoded_mes)
        total_psnr += psnr_value
        total_ssim += ssim_value
        total_lpips += lpips_loss.item()
        max_psnr = max(max_psnr, psnr_value)
        max_ssim = max(max_ssim, ssim_value)
        max_lpips = max(max_lpips, lpips_loss.item())
        global_step += 1
        num_batches += 1
        print('PSNR = {:.4f}'.format(psnr_value))
        print('SSIM = {:.4f}'.format(ssim_value))
        print('LPIPS = {:.4f}'.format(lpips_loss))
        print('biterror = {:.4f}'.format(bitwise_avg_err))
    avg_psnr = total_psnr / num_batches
    avg_ssim = total_ssim / num_batches
    avg_lpips = total_lpips / num_batches
    print('Average PSNR = {:.4f}'.format(avg_psnr))
    print('Average SSIM = {:.4f}'.format(avg_ssim))
    print('Average LPIPS = {:.4f}'.format(avg_lpips))
    print('Max PSNR = {:.4f}'.format(max_psnr))
    print('Max SSIM = {:.4f}'.format(max_ssim))
    print('Max LPIPS = {:.4f}'.format(max_lpips))

if __name__ == '__main__':
    main()
