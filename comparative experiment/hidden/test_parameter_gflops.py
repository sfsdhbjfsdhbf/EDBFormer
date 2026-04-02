import torch
import torch.nn
import argparse
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from utils import load_options, model_from_checkpoint, save_images
from model.hidden import Hidden
from noise_layers.noiser import Noiser

def main():
    device = torch.device('cuda')
    seed = 3407
    torch.manual_seed(seed)  # 为CPU设置随机种子
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # 为所有GPU设置随机种子
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    parser = argparse.ArgumentParser(description='Test trained models')
    options_file = 'runs/options-and-config.pickle'

    args = parser.parse_args()
    args.is_modify = False
    train_options, hidden_config, noise_config = load_options(options_file)
    noiser = Noiser(noise_config, device)
    hidden_config.H = 192
    hidden_config.W = 192
    hidden_net = Hidden(hidden_config, device, noiser, None)
    encoder_decoder = hidden_net.encoder_decoder

    encoder_decoder = torch.nn.DataParallel(encoder_decoder)

    # encoder_decoder.to(device)
    tensor = torch.rand(1, 3, 192, 192).to(device)
    tensor2 = torch.rand(1, 50).to(device)

    # 注意：FlopCountAnalysis 不支持DataParallel直接使用，需要提取模块
    if isinstance(encoder_decoder, torch.nn.DataParallel):
        decoder_flops = FlopCountAnalysis(encoder_decoder.module.decoder, tensor)
        encoder_flops = FlopCountAnalysis(encoder_decoder.module.encoder, (tensor, tensor2))
    else:
        decoder_flops = FlopCountAnalysis(encoder_decoder.decoder, tensor)
        encoder_flops = FlopCountAnalysis(encoder_decoder.encoder, (tensor, tensor2))

    total_flops = decoder_flops.total() + encoder_flops.total()
    print("Total GFLOPs: ", total_flops / 1e9)
if __name__ == '__main__':
    main()