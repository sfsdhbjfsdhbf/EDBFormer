# watermark_module.py

import torch
import os
import numpy as np
from Stage1_Model import MessageExtractor as Decoder  # 假设 Stage1_Model.py 包含 MessageExtractor 类
from torchvision.utils import save_image
from PIL import Image, ImageOps
from torchvision import transforms
import torch.distributed as dist


# from einops import rearrange # 这个库在你的原始代码中没有被使用，先注释掉


class WatermarkingInference:
    """
    水印推理模块。
    封装了加载模型、编码、嵌入、部分窃取模拟和提取的完整流程。
    """

    def __init__(self, base_dir='./', device='cuda:0'):
        """
        初始化 WatermarkingInference 模块。

        Args:
            base_dir (str): 模型和图像文件的根目录。
            device (str): 运行推理的设备 ('cuda:0' 或 'cpu' 等)。
        """
        self.base_dir = base_dir
        self.device = torch.device(device)
        self.to_tensor = transforms.ToTensor()
        self.encoder = None
        self.decoder = None
        self.embedder = None
        self.extractor = None

        # 初始化分布式环境 (如果不需要可以移除或修改)
        # if 'cuda' in device and not dist.is_initialized():
        #     # 简单的单进程初始化，保持与原始代码一致
        #     os.environ['MASTER_ADDR'] = 'localhost'
        #     os.environ['MASTER_PORT'] = '19889'
        #     try:
        #         dist.init_process_group(backend='nccl', rank=0, world_size=1)
        #     except RuntimeError:
        #         # 可能已经初始化，跳过
        #         pass

    def _load_model(self, model_rel_path, is_stage1_decoder=False):
        """加载模型到指定的设备。"""
        model_path = os.path.join(self.base_dir, model_rel_path)
        print(f"Loading model from: {model_path}")

        if is_stage1_decoder:
            # 特殊处理 decoder 的加载逻辑
            model = Decoder()
            new_state = {}
            decoder_dict = torch.load(model_path, map_location=self.device)
            for key, value in decoder_dict.items():
                new_state[key.replace('module.', '')] = value
            model.load_state_dict(new_state)
        else:
            model = torch.load(model_path, map_location=self.device)

        model.to(self.device).eval()
        return model

    def load_all_models(self):
        """预加载所有的编码器、解码器、嵌入器和提取器。"""
        try:
            self.encoder = self._load_model('models/encoder.pth')
            # 'models/decoder.pth' 是 Stage1_Model.py 中的 Decoder
            self.decoder = self._load_model('models/decoder.pth', is_stage1_decoder=True)
            self.embedder = self._load_model('saved_models/embedder.pth')
            self.extractor = self._load_model('saved_models/extractor.pth')
            print("All watermarking models loaded successfully.")
        except Exception as e:
            print(f"Error loading models: {e}")
            raise

    def encode(self, bit_array=None, bit_length=30):
        """
        将比特串编码成秘密模式 (secret pattern)。

        Args:
            bit_array (np.array, optional): 要编码的比特串。如果为 None，则随机生成。
            bit_length (int): 如果随机生成，比特串的长度。

        Returns:
            tuple: (secret_pattern, secret_input_tensor)
        """
        if self.encoder is None:
            raise RuntimeError("Encoder not loaded. Call load_all_models() first.")

        if bit_array is None:
            bit_array = np.random.randint(0, 2, size=bit_length)

        secret_input = torch.tensor(bit_array, dtype=torch.float32).to(self.device)
        secret_input = secret_input.unsqueeze(0)

        with torch.no_grad():
            secret_pattern = self.encoder(secret_input)

        return secret_pattern, secret_input

    def decode(self, pattern):
        """
        从提取出的模式中解码出秘密信息。

        Args:
            pattern (torch.Tensor): 提取器输出的秘密模式。

        Returns:
            torch.Tensor: 解码后的秘密信息 (四舍五入到 0 或 1)。
        """
        if self.decoder is None:
            raise RuntimeError("Decoder not loaded. Call load_all_models() first.")

        with torch.no_grad():
            secret_output = self.decoder(pattern)

        return torch.round(secret_output)

    def embed(self, I_ori_path='I_ori.png', bit_array=None, bit_length=30, save_I_w_path='I_w.png'):
        """
        将秘密模式嵌入到原始图像中，并保存带水印图像 I_w。

        Args:
            I_ori_path (str): 原始图像 I_ori 的路径。
            bit_array (np.array, optional): 要嵌入的比特串。
            bit_length (int): 如果随机生成，比特串的长度。
            save_I_w_path (str): 保存带水印图像 I_w 的路径。

        Returns:
            torch.Tensor: 原始秘密信息 tensor (secret_input)。
        """
        if self.embedder is None:
            raise RuntimeError("Embedder not loaded. Call load_all_models() first.")

        # 1. 图像处理
        img_ori_path = os.path.join(self.base_dir, I_ori_path)
        I_ori = Image.open(img_ori_path).convert('RGB')
        I_ori = ImageOps.fit(I_ori, (200, 200))  # 保持与原代码一致的尺寸处理
        I_ori = self.to_tensor(I_ori).to(self.device)
        I_ori = I_ori.unsqueeze(0)

        # 2. 编码
        secret_pattern, secret_input = self.encode(bit_array, bit_length)

        # 3. 嵌入
        with torch.no_grad():
            I_w = self.embedder((secret_pattern, I_ori)) + I_ori

        I_w = torch.clamp(I_w, 0, 1)

        # 4. 保存
        save_image(I_w, os.path.join(self.base_dir, save_I_w_path))

        return secret_input

    def partial_theft(self, I_w_path='I_w.png', I_bg_path='I_bg.png', I_mask_path='I_mask.png',
                      save_I_compo_path='I_compo.png'):
        """
        模拟部分内容窃取攻击，生成合成图像 I_compo。

        Args:
            I_w_path (str): 带水印图像 I_w 的路径。
            I_bg_path (str): 背景图像 I_bg 的路径。
            I_mask_path (str): 掩码图像 I_mask 的路径。
            save_I_compo_path (str): 保存合成图像 I_compo 的路径。

        Returns:
            np.array: 合成图像 I_compo 的 numpy 数组。
        """
        I_w = np.array(Image.open(os.path.join(self.base_dir, I_w_path)))
        I_bg = np.array(Image.open(os.path.join(self.base_dir, I_bg_path)))
        I_mask = np.array(Image.open(os.path.join(self.base_dir, I_mask_path)))

        if len(I_mask.shape) == 3:
            I_mask = I_mask[:, :, 0] if I_mask.shape[2] >= 1 else I_mask.mean(axis=2)

        mask_input = I_mask.astype(np.float32) / 255.0

        if len(I_w.shape) == 3:
            mask_input = np.expand_dims(mask_input, axis=2)

        I_compo = mask_input * I_w + (1 - mask_input) * I_bg

        I_compo = I_compo.astype(np.uint8)
        Image.fromarray(I_compo).save(os.path.join(self.base_dir, save_I_compo_path))

        return I_compo

    def extract(self, img_path='I_compo.png'):
        """
        从目标图像 (I_compo 或 I_w) 中提取秘密信息。

        Args:
            img_path (str): 要提取信息的图像路径 (默认是 I_compo.png)。

        Returns:
            torch.Tensor: 解码后的秘密信息 tensor (secret_output)。
        """
        if self.extractor is None:
            raise RuntimeError("Extractor not loaded. Call load_all_models() first.")

        # 1. 图像处理
        img_full_path = os.path.join(self.base_dir, img_path)
        I_todecode = Image.open(img_full_path).convert('RGB')
        I_todecode = self.to_tensor(I_todecode).to(self.device)
        I_todecode = I_todecode.unsqueeze(0)

        # 2. 提取和解码
        with torch.no_grad():
            extracted_pattern = self.extractor(I_todecode)

        decoded_secret = self.decode(extracted_pattern)

        return decoded_secret

    def run_full_inference(self, bit_length=30):
        """运行完整的嵌入、窃取模拟和提取流程，并计算准确率。"""
        print("--- Running Full Watermarking Inference ---")

        # 1. 嵌入
        secret_input = self.embed(bit_length=bit_length)
        print("1. Embedding complete. I_w.png saved.")

        # 2. 模拟部分窃取攻击
        self.partial_theft()
        print("2. Partial theft simulation complete. I_compo.png saved.")

        # 3. 提取
        secret_output = self.extract()
        print("3. Extraction complete.")

        # 4. 结果分析
        input_bits = secret_input.cpu().numpy().astype(int).flatten()
        output_bits = secret_output.cpu().numpy().astype(int).flatten()

        print("\n--- Inference Results ---")
        print(f"Original Secret (Input):\n{input_bits}")
        print(f"Extracted Secret (Output):\n{output_bits}")

        correct_bits = (input_bits == output_bits).sum()
        total_bits = input_bits.size
        accuracy = correct_bits / total_bits * 100
        bit_error_rate = 100.0 - accuracy

        print(f"Total Bits: {total_bits}")
        print(f"Correct Bits: {correct_bits}")
        print(f"Bit Accuracy (Accuracy): {accuracy:.2f}%")
        print(f"Bit Error Rate (BER): {bit_error_rate:.2f}%")
        print("----------------")

        return secret_input, secret_output


if __name__ == "__main__":
    # 1. 初始化分布式环境（与你原代码保持一致）
    # 注意：在模块化后，通常在外部项目中初始化，这里是为了独立运行测试。
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '19889'
    if not dist.is_initialized():
        try:
            # 尝试初始化，使用 nccl 后端，适用于 GPU
            dist.init_process_group(backend='nccl', rank=0, world_size=1)
            print(f"PyTorch Version: {torch.__version__}")
        except Exception as e:
            # 如果没有 GPU 或环境问题，尝试使用 gloo 后端
            print(f"Failed to initialize nccl: {e}. Trying gloo...")
            dist.init_process_group(backend='gloo', rank=0, world_size=1)

    # 2. 实例化模块 (关键！)
    # 假设你的脚本 (watermark_module.py) 位于 /home/wh/sms/watermark_one_for_all/inference/
    # 且模型和图像位于上一级目录 /home/wh/sms/watermark_one_for_all/ 或其子目录中。
    # 根据你提供的文件结构截图，'models' 和 'saved_models' 应该在更上一级。
    # 如果你的模型和图片路径是相对 /home/wh/sms/watermark_one_for_all/ 而言的，
    # 那么在 inference 目录下运行，base_dir 应该是 '..' (上一级目录)。

    # **请根据你的实际运行环境和文件路径调整 base_dir。** # 这里假设模型和图像文件在当前脚本的相对路径下可以找到 (例如，当前路径下有 models/ 和 saved_models/)
    BASE_DIR = './'  # 假设模型和图片在当前脚本的同级目录或其子目录中 (如 models/, saved_models/)
    DEVICE = 'cuda:0'

    try:
        # **正确做法：创建类的实例**
        wm_module = WatermarkingInference(base_dir=BASE_DIR, device=DEVICE)

        # 加载模型
        wm_module.load_all_models()

        # 3. 通过实例调用方法 (关键！)
        # **正确做法：通过实例调用 run_full_inference**
        wm_module.run_full_inference(bit_length=30)

    except RuntimeError as e:
        print(f"\n[ERROR] Module execution failed: {e}")
        print(
            f"Please check the BASE_DIR setting ('{BASE_DIR}') and ensure all model/image files exist at the specified relative paths.")