
import torch.nn
import argparse
from fvcore.nn import FlopCountAnalysis, parameter_count_table

from utils import load_options,model_from_checkpoint,save_images
from model.hidden_test import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
from ssssssu import summary
import torchsummary
def calculate_dct_weights(y_dct):
    # 计算Y通道DCT变换的形状
    batch_size, num_channels, height, width = y_dct.shape

    # 将DCT系数重塑为(batch_size, num_channels, -1)，其中-1表示所有的空间维度被拉平
    y_dct_reshaped = y_dct.view(batch_size, num_channels, -1)

    # 计算每个样本的DCT通道权重
    dct_weights = torch.zeros(batch_size, num_channels)

    # 遍历每个样本
    for i in range(batch_size):
        # 计算每个通道的DCT系数的平方和
        channel_dct_energy = y_dct_reshaped[i] ** 2

        # 对DCT系数的平方和进行归一化
        channel_dct_energy_normalized = channel_dct_energy / torch.sum(channel_dct_energy, dim=1, keepdim=True)

        # 计算每个通道的权重，这里使用了简单的加权平均
        channel_weight = torch.mean(channel_dct_energy_normalized, dim=1)

        # 归一化权重到0-1范围
        channel_weight = (channel_weight - torch.min(channel_weight)) / (torch.max(channel_weight) - torch.min(channel_weight))

        # 存储权重
        dct_weights[i] = channel_weight

    return dct_weights

# 在forward方法中使用calculate_dct_weights来计算DCT通道权重
# dct_weights = calculate_dct_weights(y_dct)

def randomCrop(img, height, width):
    assert img.shape[0] >= height
    assert img.shape[1] >= width
    x = np.random.randint(0, img.shape[1] - width)
    y = np.random.randint(0, img.shape[0] - height)
    img = img[y:y+height, x:x+width]
    return img



def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    parser = argparse.ArgumentParser(description='Test trained models')
    parser.add_argument('--options-file', '-o', default='options-and-config.pickle', type=str,
                        help='The file where the simulation options are stored.')
    parser.add_argument('--checkpoint-file', '-c', required=True, type=str, help='Model checkpoint file')
    parser.add_argument('--source-image', '-s', required=True, type=str,
                        help='The image to watermark')

    args = parser.parse_args()
    args.is_modify=False
    train_options, hidden_config, noise_config = load_options(args.options_file)
    noiser = Noiser(noise_config, device)

    # checkpoint = torch.load(args.checkpoint_file)
    hidden_net = Hidden(hidden_config, device, noiser, None)
    # model_from_checkpoint(hidden_net, checkpoint)


    image_pil = Image.open(args.source_image)
    image = ImageOps.fit(image_pil, (128,128))
    # image = randomCrop(np.array(image_pil), hidden_config.H, hidden_config.W)
    image_tensor = TF.to_tensor(image).to(device)
    image_tensor = image_tensor * 2 - 1  # transform from [0, 1] to [-1, 1]
    image_tensor.unsqueeze_(0)

    # for t in range(args.times):
    message = torch.Tensor(np.random.choice([0, 1], (image_tensor.shape[0],
                                                     hidden_config.message_length))).to(device)
    encoder_decoder = hidden_net.encoder_decoder
    encoder = encoder_decoder.encoder
    # total_params = sum(p.numel() for p in encoder_decoder.parameters())
    # print("Total parameters in the encoder_deconder:", total_params)
    # device = torch.device("cuda",1)
    encoder_decoder.to(device)
    # memory_allocated = torch.cuda.memory_allocated(device)
    # # print("Memory allocated on GPU (in bytes):", memory_allocated)
    # encoder_decoder=encoder_decoder.to(device)
    # summary(encoder_decoder.encoder, [(1, 3,128, 128), (1, 50,16,16)])
    # summary(encoder_decoder.decoder,(1,3,128,128))

    tensor = torch.rand(1, 3, 128, 128)
    tensor = tensor.to(device)
    tensor2 = torch.rand(1,50)
    tensor2 = tensor2.to(device)
    flops = FlopCountAnalysis(encoder_decoder.decoder,tensor )
    # print("GFLOPs: ", flops.total()/1e9)
    flops2 = FlopCountAnalysis(encoder_decoder.encoder,(tensor,tensor2))
    total_flops = flops.total()+flops2.total()
    print("GFLOPs: ", total_flops/1e9)
    print(parameter_count_table(encoder_decoder))
if __name__ == '__main__':
    main()
