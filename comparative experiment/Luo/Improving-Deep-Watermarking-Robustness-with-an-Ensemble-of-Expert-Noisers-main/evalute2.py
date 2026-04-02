import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model.encoder_decoder import EncoderDecoder
from model.generator import Generator
import matplotlib.pyplot as plt
from PIL import Image
import io
import utils
import os
import csv
import gc
import numpy as np
import torch
from absl import flags, app
from torchvision import datasets, transforms
from model.discriminator import Discriminator
from model.EDBFormer_Encoder_Decoder import EncoderDecoder
from model.necst import NECST
from model.generator import Generator
import utils
import sys


FLAGS = flags.FLAGS
flags.DEFINE_string('name', 'exp', 'experiments name')
flags.DEFINE_string('resume', None, 'resume from checkpoint')
flags.DEFINE_string('resume_pretrain', None, 'resume from pretrain checkpoint')
flags.DEFINE_string('resume_identity', None, 'resume from identity checkpoint')
flags.DEFINE_string('dataset', '/home/wh/ywy/HiDDen_vit/mirflickr', 'Dataset used')
flags.DEFINE_string('out_dir', "output/", "Folder output sample_image")
flags.DEFINE_integer('image_size', 128, "size of the images generated")
flags.DEFINE_integer('batch_size', 32, "size of batch")
flags.DEFINE_integer('nc', 3, "Channel Dimension of image")
flags.DEFINE_integer('seed', 1, "random seed")
flags.DEFINE_bool('cuda', True, 'Flag using GPU')
flags.DEFINE_integer('pretrain_iter', 5000, 'iterations of HiDDeN identity pretrain')
flags.DEFINE_integer('eval_every', 500, "validation bit error with every this epoch ")
flags.DEFINE_integer('print_every', 50, "print training information with every this epoch")
flags.DEFINE_integer('save_every', 50, "saving checkpoint with every this epoch")
flags.DEFINE_integer('redundant_length', 120, "length of redundant message")
flags.DEFINE_integer('message_length', 30, "length of message")
flags.DEFINE_integer('iter', 1000000, "number of iterations model trained")

### NECST ###
flags.DEFINE_integer('necst_iter', 20000, "number of iterations necst trained")
### Decoder ###
flags.DEFINE_integer('decoder_channels', 64, "number of channels of decoder")
flags.DEFINE_integer('decoder_blocks', 7, "number of blocks of decoder")
### Encoder ###
flags.DEFINE_integer('encoder_channels', 64, "number of channels of encoder")
flags.DEFINE_integer('encoder_blocks', 4, "number of blocks of encoder")
### Discriminator ###
flags.DEFINE_integer('discriminator_channels', 64, "number of channels of discriminator")
flags.DEFINE_integer('discriminator_blocks', 3, "number of blocks of discriminator")
# flags.DEFINE_enum('loss', 'ns', loss_map.keys(), "loss function")
### Generator ###
flags.DEFINE_integer('n_gen', 5, "number of generator train per iterations")





import torch
from torchvision import transforms

# 定义椒盐噪声函数
def add_salt_pepper_noise(image, Q=0.05):
    """
    Add salt and pepper noise to an image.

    Parameters:
    - image (torch.Tensor): Input image tensor of shape (C, H, W).
    - Q (float): Probability of salt or pepper noise.

    Returns:
    - torch.Tensor: Noisy image with the same shape as input.
    """
    noise = torch.rand_like(image)
    salt_mask = noise < (Q / 2)
    pepper_mask = noise > (1 - Q / 2)

    noisy_image = image.clone()
    noisy_image[salt_mask] = 1.0
    noisy_image[pepper_mask] = 0.0

    return noisy_image


# import warnings
# warnings.filterwarnings("ignore", message=".*aten::_upsample_bilinear2d_aa.out.*MPS backend.*")

# Configuration
import torch
import numpy as np
import random


def set_random_seed(seed: int):
    # 固定 Python 的随机数生成器
    random.seed(seed)

    # 固定 NumPy 的随机数生成器
    np.random.seed(seed)

    # 固定 PyTorch 的随机数生成器
    torch.manual_seed(seed)

    # 如果使用 GPU，加上以下两行代码以固定 CUDA 的随机性
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 确保一些使用了快速后端的操作具有确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_random_seed(3407)

FLAGS(sys.argv)
# Check for available device
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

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



# Set up dataset and dataloader for validation set
data_transforms = {
    'val': transforms.Compose([
        transforms.CenterCrop((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
}

train_folder = '/home/wh/ywy/dataset/10000coco/train'
val_folder = '/home/wh/ywy/dataset/10000coco/val'
batch_size = 16

# validation_dataset = datasets.ImageFolder("./data/train_2014", data_transforms['val'])
train_data, val_data = utils.get_data_loaders(train_folder, val_folder, batch_size)
# indices = np.random.choice(len(validation_dataset), 16, replace=True)
# subset = torch.utils.data.Subset(validation_dataset, indices)

# validation_dataloader = DataLoader(subset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
validation_dataloader = val_data


# Function to show an image
def imshow(img, unnormalize=False):
    if unnormalize:
        img = img / 2 + 0.5  # unnormalize
    npimg = img.numpy()
    # print(np.min(np.transpose(npimg, (1, 2, 0))), np.max(np.transpose(npimg, (1, 2, 0))))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


def jpeg_transformation(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    buffer.seek(0)
    return Image.open(buffer)


# Define transformations
transformations = {
    # Known distortions
    'identity': lambda x: x,
    'jpeg': transforms.Compose([
        transforms.ToPILImage(),
        transforms.Lambda(jpeg_transformation),
        transforms.ToTensor()
    ]),
    'crop': transforms.RandomResizedCrop((128,128), scale=(0.965, 0.965)),
    'dropout': transforms.RandomErasing(p=1, scale=(0.4, 0.4), ratio=(1, 1)),
    'blur': transforms.GaussianBlur(kernel_size=(5, 5), sigma=(2.5, 2.5)),

    # Unknown distortions
    'noise': lambda x: x + torch.randn_like(x) * 0.02,
    'hue': transforms.ColorJitter(hue=0.5),
    'saturation': transforms.ColorJitter(saturation=10.0),
    # 'resize': transforms.Resize((int(128 * 0.7), int(128 * 0.7))),
    'gif': transforms.Compose([
        transforms.ToPILImage(),
        transforms.Lambda(lambda img: img.convert("P", palette=Image.ADAPTIVE, colors=32)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
}


import torch

import torch



# Function to apply transformation and calculate bit accuracy for a batch
def calculate_bit_accuracy(images, messages, transform_type):
    # Apply transformation
    transform = transformations[transform_type]
    redundant_messages = net_Necst.encode(messages)
    encoded_images = net_Encdec.encoder(images, redundant_messages)
    psnr = computePSNRForMultiFrame(encoded_images, images)
    encoded_images = encoded_images / 2 + 0.5
    encoded_images = torch.clamp(encoded_images, 0, 1)
    transformed_images = torch.stack([transform(img).to(device) for img in encoded_images])
    transformed_images = torch.clamp(transformed_images, 0, 1)
    redundant_decoded_messages=  net_Encdec.decoder(transformed_images)
    decoded_messages = net_Necst.decode(redundant_decoded_messages)
    decoded_bits = (decoded_messages > 0).float()  # BCE
    bit_accuracy = (decoded_bits == messages).float().mean().item()

    return bit_accuracy,psnr



import math
from statistics import mean
def computePSNR(origin,pred):
    origin = (origin.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(origin, 0, 255)

    pred = (pred.cpu().detach().numpy().squeeze() + 1.) / 2. * 255.
    np.clip(pred, 0, 255)

    origin = np.array(origin)
    origin = origin.astype(np.float32)
    pred = np.array(pred)
    pred = pred.astype(np.float32)
    mse = np.mean((origin/1.0 - pred/1.0) ** 2 )
    ans = None
    if mse < 1.0e-10:
        ans = 100
    else:
        ans = 10 * math.log10(255.0**2/mse)
    return ans * 0.01

def computePSNRForMultiFrame(origin,pred):
    anses = []
    for i in range(origin.shape[0]):
        anses.append(computePSNR(origin[i],pred[i]))
    return mean(anses)



# Calculate the average bit accuracy over the validation set for each transformation
for transform_type in transformations.keys():
    total_bit_accuracy = 0
    total_samples = 0
    count = 0
    total_psnr = 0
    for images, _ in validation_dataloader:
        images = images.to(device)

        # Generate a fixed message for the entire batch
        batch_size = images.shape[0]
        messages = torch.Tensor(np.random.choice([0, 1], (batch_size, 30))).to(device)

        # Calculate bit accuracy for the batch
        bit_accuracy,psnr = calculate_bit_accuracy(images, messages, transform_type)
        # print(psnr)
        total_psnr += psnr
        total_bit_accuracy += bit_accuracy * batch_size
        total_samples += batch_size
        count+=1

    avg_bit_accuracy = total_bit_accuracy / total_samples

    # Print the average bit accuracy for the transformation
    print(
        f"Average Bit Accuracy for {transform_type} transformation over {total_samples} images: {avg_bit_accuracy * 100:.2f}%")
avg_psnr = total_psnr/count
print(
        f" psnr{total_samples} images: {avg_psnr}%")