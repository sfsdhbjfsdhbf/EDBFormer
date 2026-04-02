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
device = torch.device('cuda')
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)

if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)


def main():
    log_path = os.path.join(args.logs_path, str(args.exp_name))
    writer = SummaryWriter(log_path)
    train_folder='/home/wh/ywy/HiDDen_vit/mirflickr/train'
    val_folder='/home/wh/ywy/HiDDen_vit/mirflickr/val'
    batch_size=args.batch_size
    # dataset = StegaData(args.train_path, args.secret_size, size=(400, 400))
    # dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    encoder = torch.load('./saved_models_double/encoder_epoch_90.pth')
    decoder = torch.load('./saved_models_double/decoder_epoch_90.pth')
    train_data, val_data = utils.get_data_loaders(train_folder, val_folder,batch_size)
    discriminator = model_double_branch.Discriminator()
    lpips_alex = lpips.LPIPS(net="alex", verbose=False)
    if args.cuda:
        encoder = encoder.cuda()
        decoder = decoder.cuda()
        discriminator = discriminator.cuda()
        lpips_alex.cuda()

    d_vars = discriminator.parameters()
    g_vars = [{'params': encoder.parameters()},
              {'params': decoder.parameters()}]

    optimize_loss = optim.Adam(g_vars, lr=args.lr)
    optimize_secret_loss = optim.Adam(g_vars, lr=args.lr)
    optimize_dis = optim.RMSprop(d_vars, lr=0.00001)

    height = 400
    width = 400
    epochs = 150
    total_steps = len(train_data.dataset) // args.batch_size + 1
    global_step = 0

    for epoch in range(epochs):
        for image_input,_ in train_data:
            secret_input = torch.Tensor(np.random.choice([0, 1], (args.batch_size, args.secret_size)))
            if args.cuda:
                image_input = image_input.cuda()
                secret_input = secret_input.cuda()
            no_im_loss = global_step < args.no_im_loss_steps
            l2_loss_scale = min(args.l2_loss_scale * global_step / args.l2_loss_ramp, args.l2_loss_scale)
            lpips_loss_scale = min(args.lpips_loss_scale * global_step / args.lpips_loss_ramp, args.lpips_loss_scale)
            secret_loss_scale = min(args.secret_loss_scale * global_step / args.secret_loss_ramp,
                                    args.secret_loss_scale)
            JND_loss_scale = min(args.JND_loss_scale * global_step / args.JND_loss_ramp, args.JND_loss_scale)
            G_loss_scale = min(args.G_loss_scale * global_step / args.G_loss_ramp, args.G_loss_scale)
            l2_edge_gain = 0
            if global_step > args.l2_edge_delay:
                l2_edge_gain = min(args.l2_edge_gain * (global_step - args.l2_edge_delay) / args.l2_edge_ramp,
                                   args.l2_edge_gain)

            rnd_tran = min(args.rnd_trans * global_step / args.rnd_trans_ramp, args.rnd_trans)
            rnd_tran = np.random.uniform() * rnd_tran

            global_step += 1
            Ms = utils.get_rand_transform_matrix(width, np.floor(width * rnd_tran), args.batch_size)
            if args.cuda:
                    Ms = Ms.cuda()

            loss_scales = [l2_loss_scale, lpips_loss_scale, secret_loss_scale, G_loss_scale,JND_loss_scale]
            yuv_scales = [args.y_scale, args.u_scale, args.v_scale]
            loss, secret_loss, D_loss, bit_acc, str_acc = model_double_branch.build_model(encoder, decoder, discriminator, lpips_alex,
                                                                            secret_input, image_input,
                                                                            args.l2_edge_gain, args.borders,
                                                                            args.secret_size, Ms, loss_scales,
                                                                            yuv_scales, args, global_step, writer)
            if no_im_loss:
                optimize_secret_loss.zero_grad()
                secret_loss.backward()
                optimize_secret_loss.step()
            else:
                optimize_loss.zero_grad()
                loss.backward()
                optimize_loss.step()
                if not args.no_gan:
                    optimize_dis.zero_grad()
                    optimize_dis.step()

            # if global_step % 10 == 0:

            print('Loss = {:.4f}'.format(loss))
            print('bitacc = {:.4f}'.format(bit_acc))
        print('validation:epoch:',epoch)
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
            print('PSNR = {:.4f}'.format(psnr_value))
            print('SSIM = {:.4f}'.format(ssim_value))
            print('LPIPS = {:.4f}'.format(lpips_loss))

        print('epoch_',epoch+1)
        if (epoch + 1) % 10 == 0:
            encoder_path = os.path.join(args.saved_models, f"encoder_epoch_{epoch+1}.pth")
            decoder_path = os.path.join(args.saved_models, f"decoder_epoch_{epoch+1}.pth")
            torch.save(encoder, encoder_path)
            torch.save(decoder, decoder_path)
    writer.close()



if __name__ == '__main__':
    main()
