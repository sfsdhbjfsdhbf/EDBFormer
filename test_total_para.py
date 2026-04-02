
import torch.nn
import argparse
from fvcore.nn import FlopCountAnalysis, parameter_count_table

from utils import load_options,model_from_checkpoint,save_images
from model.hidden_test import *
from noise_layers.noiser import Noiser


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    parser = argparse.ArgumentParser(description='Test trained models')


    args = parser.parse_args()
    args.is_modify=False
    options_file = 'runs/no_attack_cvt2024.03.18--09-02-23/options-and-config.pickle'
    train_options, hidden_config, noise_config = load_options(options_file)
    noiser = Noiser(noise_config, device)


    hidden_net = Hidden(hidden_config, device, noiser, None)




    # image = randomCrop(np.array(image_pil), hidden_config.H, hidden_config.W)
    # for t in range(args.times):
    encoder_decoder = hidden_net.encoder_decoder
    encoder_decoder=encoder_decoder.to(device)
    total_params = sum(p.numel() for p in encoder_decoder.parameters() if p.requires_grad)
    print('__________________参数总量为_____________________________:',total_params)


if __name__ == '__main__':
    main()
