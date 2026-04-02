# -*- coding: utf-8 -*-
import torch
import os
import numpy as np
from torchvision.utils import save_image
from PIL import Image, ImageOps
from torchvision import transforms
import sys

# 假设 Stage1_Model.py 在当前目录或 sys.path 中
# 🚀 修正导入：从 Stage1_Model 导入正确的类名并进行别名映射
# Encoder 是 MessageProcessor，Decoder 是 MessageExtractor
from Stage1_Model import MessageExtractor as Decoder, MessageProcessor as EncoderModel
# Embedder 是 EmbedderModel，Extractor 是 ExtractorModel
from model import Embedder as EmbedderModel, Extractor as ExtractorModel


# -------------------------------------------------------------
# 辅助函数：加载干净的 state_dict（最终修正版）
# -------------------------------------------------------------
def load_clean_model(ModelClass, model_path):
    """实例化模型类并加载干净的 state_dict，处理所有键名问题。"""
    model = ModelClass()
    model_name = ModelClass.__name__

    # 1. 加载 CLEAN 文件
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))

    # 2. 键名清理：针对 Embedder 和 Extractor 移除多余的 .conv (解决上次的 'conv.conv' 错误)
    if model_name in ['Embedder', 'Extractor', 'EmbedderModel', 'ExtractorModel']:
        print(f" -> 正在为 {model_name} 移除多余的 '.conv' 嵌套...")
        cleaned_state_dict = {}
        for k, v in state_dict.items():
            # 将 'conv1.conv.conv.weight' 变为 'conv1.conv.weight'
            new_k = k.replace('.conv.conv.', '.conv.')
            # 处理 residual 的情况
            if 'residual.conv.conv.' in new_k:
                new_k = new_k.replace('residual.conv.conv.', 'residual.conv.')

            cleaned_state_dict[new_k] = v
        state_dict = cleaned_state_dict
        load_strict = True  # 确保 Embedder/Extractor 结构严格匹配

    # 3. 键名清理：针对 EncoderModel (MessageProcessor)
    elif model_name == 'MessageProcessor' or model_name == 'EncoderModel':
        print(f" -> 正在为 {model_name} 检查多余的 Linear 层...")
        # 允许不严格加载，以忽略权重文件中多余的 'linear_reflect.2' 键
        load_strict = False

    else:
        # 其他模型 (Decoder) 保持严格加载
        load_strict = True

    # 4. 加载 state_dict
    try:
        model.load_state_dict(state_dict, strict=load_strict)
    except RuntimeError as e:
        # 只有在严格加载 (strict=True) 失败时才打印详细信息
        if load_strict:
            print(f"\n🚨 关键错误: {model_name} 再次加载失败！请检查最终键名差异。")
            print("--- 期望的模型键名 (前 5 个) ---")
            for i, (name, param) in enumerate(model.named_parameters()):
                if i >= 5: break
                print(name)
            print("--- 清理后的文件键名 (前 5 个) ---")
            for i, k in enumerate(state_dict.keys()):
                if i >= 5: break
                print(k)
        raise e

    model.cuda()
    model.eval()
    return model


def enc():
    # 🚨 使用 CLEAN 权重
    model_path = 'cleaned_models/encoder_CLEAN.pth'
    # 实例化并加载干净权重
    encoder = load_clean_model(EncoderModel, model_path)

    # generate random bit string with length 30 for testing #
    bit_length = 30
    bit_array = np.random.randint(0, 2, size=bit_length)

    secret_input = torch.tensor(bit_array, dtype=torch.float32).cuda().unsqueeze(0)

    with torch.no_grad():
        secret_pattern = encoder(secret_input)

    return secret_pattern, secret_input


def dec(pattern):
    # 🚨 使用 CLEAN 权重
    model_path = 'cleaned_models/decoder_CLEAN.pth'

    # 实例化并加载干净权重
    decoder = load_clean_model(Decoder, model_path)

    with torch.no_grad():
        secret_output = decoder(pattern)

    return torch.round(secret_output)


def embed():
    # 🚨 使用 CLEAN 权重
    model_path = 'cleaned_models/embedder_CLEAN.pth'
    # 实例化并加载干净权重
    embedder = load_clean_model(EmbedderModel, model_path)

    # Read I_ori in #
    to_tensor = transforms.ToTensor()
    img_ori_path = 'I_ori.png'

    I_ori = Image.open(img_ori_path).convert('RGB')
    # 确保图像尺寸与模型预期输入匹配 (200x200)
    I_ori = ImageOps.fit(I_ori, (200, 200))
    I_ori = to_tensor(I_ori).cuda().unsqueeze(0)

    secret_pattern, secret_input = enc()

    # I_w = embedder((secret_pattern, I_ori)) + I_ori
    # I_w 是 residual，因此 I_w 应该是 I_ori 加上 residual
    I_w = embedder((secret_pattern, I_ori)) + I_ori
    I_w = torch.clamp(I_w, 0, 1)
    save_image(I_w, 'I_w.png')

    return secret_input


def partial_theft():
    # 读取 I_w.png 和 I_bg.png
    I_w = np.array(Image.open('I_w.png'))
    I_bg = np.array(Image.open('I_bg.png').convert('RGB'))  # 确保 I_bg 也是 RGB
    I_mask = np.array(Image.open('I_mask.png'))

    # 处理 I_mask，确保是单通道 0-1 浮点数
    if len(I_mask.shape) == 3:
        I_mask = I_mask[:, :, 0]  # 假设 mask 存储在第一个通道

    mask_input = I_mask.astype(np.float32) / 255.0

    # 将 mask 扩展到 3 个通道以便进行广播计算 (与 I_w 和 I_bg 形状匹配)
    if len(I_w.shape) == 3 and mask_input.ndim == 2:
        mask_input = np.expand_dims(mask_input, axis=2)

    # 合成图像: I_compo = mask * I_w + (1 - mask) * I_bg
    I_compo = mask_input * I_w + (1 - mask_input) * I_bg

    I_compo = I_compo.astype(np.uint8)
    Image.fromarray(I_compo).save('I_compo.png')

    return I_compo


def extract():
    # 🚨 使用 CLEAN 权重
    model_path = 'cleaned_models/extractor_CLEAN.pth'
    # 实例化并加载干净权重
    extractor = load_clean_model(ExtractorModel, model_path)

    # Read I_compo in #
    to_tensor = transforms.ToTensor()
    img_path = 'I_compo.png'

    I_todecode = Image.open(img_path).convert('RGB')
    I_todecode = to_tensor(I_todecode).cuda().unsqueeze(0)

    extracted_pattern = extractor(I_todecode)
    decoded_secret = dec(extracted_pattern)

    return decoded_secret


if __name__ == "__main__":
    # ----------------------------------------------------
    # 初始化
    # ----------------------------------------------------
    print(f"PyTorch Version: {torch.__version__}")

    # 检查 CUDA 可用性
    if not torch.cuda.is_available():
        print("CUDA 不可用，请检查环境！")
        sys.exit(1)

    print(f"使用设备: {torch.cuda.get_device_name(0)}")

    try:
        # 1. 嵌入
        secret_input = embed()
        print("✅ 嵌入完成。I_w.png 已保存。")

        # 2. 局部盗窃/图像合成
        partial_theft()
        print("✅ 局部盗窃/合成完成。I_compo.png 已保存。")

        # 3. 提取
        secret_output = extract()
        print("✅ 提取完成。")

    except Exception as e:
        print(f"\n❌ 脚本运行失败，错误信息: {e}")
        sys.exit(1)

    # 增加打印输出以确认结果
    print("\n--- 推理结果 ---")
    print(f"原始密文 (secret_input):\n{secret_input.cpu().numpy().astype(int)}")
    print(f"提取密文 (secret_output):\n{secret_output.cpu().numpy().astype(int)}")

    # 计算准确率
    correct_bits = (secret_input.cpu().numpy().astype(int) == secret_output.cpu().numpy().astype(int)).sum()
    total_bits = secret_input.numel()
    accuracy = correct_bits / total_bits * 100
    print(f"比特准确率: {accuracy:.2f}% ({correct_bits}/{total_bits})")
    print("----------------")