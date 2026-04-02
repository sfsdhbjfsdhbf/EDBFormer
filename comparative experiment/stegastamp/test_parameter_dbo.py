import yaml
import torch.nn
import argparse
from fvcore.nn import FlopCountAnalysis,parameter_count_table

from easydict import EasyDict
import os
import model_double_branch
with open('./cfg/setting_double.yaml', 'r') as f:
    args = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
if not os.path.exists(args.checkpoints_path):
    os.makedirs(args.checkpoints_path)

if not os.path.exists(args.saved_models):
    os.makedirs(args.saved_models)
import torchgeometry
def main():
    device = torch.device('cuda')
    seed = 3407
    torch.manual_seed(seed) # 为CPU设置随机种子
    torch.cuda.manual_seed(seed) # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU，为所有GPU设置随机种子
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    encoder = model_double_branch.StegaStampEncoder()
    encoder = encoder.to(device)
    decoder = model_double_branch.StegaStampDecoder(secret_size=args.secret_size)
    decoder = decoder.to(device)
    tensor = torch.rand(1, 3, 320,320)
    tensor = tensor.to(device)
    tensor2 = torch.rand(1,60)
    tensor2 = tensor2.to(device)

    flops = FlopCountAnalysis(decoder,tensor )
    print("GFLOPs: ", flops.total()/1e9)
    flops2 = FlopCountAnalysis(encoder,(tensor,tensor2))
    total_flops = flops.total()+flops2.total()
    print("GFLOPs: ", total_flops/1e9)
if __name__ == '__main__':
    main()
