import torch.nn.functional as F
import torchvision
import torch.nn
from torchvision import  transforms
from utils import model_from_checkpoint,load_options
from model.hidden_2 import *
from noise_layers.noiser import Noiser
from PIL import Image

import os
from PIL import Image
import torch


def main():
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 固定随机数种子
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    checkpoint_file = 'runs/ours50/test_50_ffff--epoch-400.pyt'
    options_file = 'runs/ours50/options-and-config.pickle'
    train_options, hidden_config, noise_config = load_options(options_file)
    noiser = Noiser(noise_config, device)
    checkpoint = torch.load(checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    model_from_checkpoint(hidden_net, checkpoint)
    img_p = './photo experiment/30cm right 30/3.jpg'
    img = Image.open(img_p)
    data_transforms = transforms.Compose([
        transforms.Resize((hidden_config.H, hidden_config.W)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    img = data_transforms(img)
    img = img.unsqueeze(0)
    img = img.to(device)
    decoded_messages, _ = hidden_net.decode_on_images(trans_img)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    print('decoded: {}'.format(decoded_rounded))
    message = message.detach().cpu().numpy()
    message = message[0]
    print('origin: ' , message)
    msg_decode = decoded_rounded[0]
    ok_num = 0
    sum_num = len(message)
    for i in range(sum_num):
        if int(msg_decode[i]) == int(message[i]):
            ok_num += 1
        else:
            pass
    acc = ok_num / sum_num
    accs.append(acc)
    print("正确率：" + str(acc))

    # image.save(os.path.join(args.source_image, name.split('_')[0] + "_" + str(acc) + "_cal" + args.noise_type + ".png"))

    sum = 0.
    for a in accs:
        sum += a

    sum_psnr = 0.
    for a in psnrs:
        sum_psnr += a

    sum_ssims = 0.
    for a in ssims:
        sum_ssims += a

    sum_lpipses = 0.
    for a in lpipses:
        sum_lpipses += a


    print("平均正确率：", sum / len(accs))
    print("平均psnr: ", sum_psnr / len(accs))
    print("平均ssim: ", sum_ssims / len(accs))
    print("平均lpips: ", sum_lpipses / len(accs))



if __name__ == '__main__':
    main()
