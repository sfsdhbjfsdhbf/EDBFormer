import os.path

import torch.nn
import argparse
from utils import load_options
from model.hidden_2 import *
from noise_layers.noiser import Noiser
from torchvision import datasets, transforms
def get_data_loaders(hidden_config: HiDDenConfiguration, path):
    """ Get torch data loaders for training and validation. The data loaders take a crop of the image,
    transform it into tensor, and normalize it."""
    batch_size = 1
    data_transforms = {
        'train': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder(os.path.join(path,'train'), data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size, shuffle=True,
                                               num_workers=4)

    validation_images = datasets.ImageFolder(os.path.join(path,'val'), data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size,
                                                    shuffle=True, num_workers=4)

    return train_loader, validation_loader
def main():
    # cuda()无竞争
    device = torch.device('cuda',0)
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    parser = argparse.ArgumentParser(description='Test trained models')
    args = parser.parse_args()
    options_file = 'runs/options-and-config.pickle'
    train_options, hidden_config, noise_config = load_options(options_file)
    noiser = Noiser(noise_config, device)


    hidden_net = Hidden(hidden_config, device, noiser, None)
    encode_decoder = hidden_net.encoder_decoder

    path  = 'mirflickr'
    train_data, val_data = get_data_loaders(hidden_config, path)

    encode_decoder.eval()  # 切换到评估模式
    encode_decoder.to(device)
    print(encode_decoder)
    # 跑20次取平均值
    # 开始测量推理速度
    #GPU-WARM-UP
    # 跑20次取平均值
    # 开始测量推理速度
    # 创建 CUDA 事件
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    repetitions = 2
    lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)
    optimizer_enc_dec = torch.optim.Adam(encode_decoder.parameters(), lr=1e-6)
    mse_loss = nn.MSELoss().to(device)
    cross_entropy = nn.BCELoss().cuda()
    # GPU预热
    # for _ in range(1):
    #     print('预热')
    #     for image, _ in val_data:
    #         image = image.to(device)
    #         message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)
    #         _ = encode_decoder(image, message)
    timings = np.zeros((repetitions, 1))

    # 测量训练速度
    for rep in range(repetitions):
        print('_________________________train__________________________________')
        total_time=0
        step = 0
        for image, _ in val_data:
            image = image.to(device)
            message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], hidden_config.message_length))).to(device)
            starter.record()
            encoded_images, noised_images, decoded_messages, middle_images, w_image, (image_dct, w_dct, origin_y, new_y, wrap_noised_image, stn_wrap_noised_image) = encode_decoder(image, message, args)
            # encoded_images, noised_images, decoded_messages, middle_images, w_image, (image_dct, w_dct, origin_y, new_y, wrap_noised_image, stn_wrap_noised_image, y_dct_atten_w) = encode_decoder(image, message, args)
            # --------------Train the generator (encoder-decoder) ---------------------
            optimizer_enc_dec.zero_grad()
            lpips_loss = torch.mean(lpips_alex(image, encoded_images))
            mloss = mse_loss(image, encoded_images)
            dec_loss = cross_entropy(decoded_messages, message)
            g_loss = 4.0*lpips_loss + 2.0*mloss + 2.0*dec_loss
            g_loss.backward()
            optimizer_enc_dec.step()
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)/1000
            step+=1
            total_time+=curr_time
        step_time = step/total_time
        timings[rep] = step_time
    mean_step_train= np.sum(timings)/repetitions
    print("平均每秒多少步:", mean_step_train)




if __name__ == '__main__':
    main()