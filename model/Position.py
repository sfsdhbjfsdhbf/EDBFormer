import torch
import torch.nn as nn
import numpy as np

class FrequencyAwareLearnablePositionalEncoding(nn.Module):
    def __init__(self, num_blocks, num_coeffs, d_model):
        super().__init__()
        self.num_blocks = num_blocks
        self.num_coeffs = num_coeffs
        self.d_model = d_model

        # 可学习的位置编码
        self.block_position_encodings = nn.Parameter(torch.randn(num_blocks, d_model))

        # 固定的频率编码（预先计算）
        self.freq_position_encodings = torch.tensor(self.generate_freq_encodings(num_coeffs, d_model))

    def generate_freq_encodings(self, num_coeffs, d_model):
        """生成基于DCT频率的位置编码。"""
        freq_encodings = np.zeros((num_coeffs, d_model))
        base = 10000
        for i in range(num_coeffs):
            for j in range(d_model):
                if j % 2 == 0:
                    freq_encodings[i, j] = np.sin(i / (base ** ((2 * j) / d_model)))
                else:
                    freq_encodings[i, j] = np.cos(i / (base ** ((2 * j - 1) / d_model)))
        return freq_encodings

    def forward(self, block_indices, coeff_indices):
        # 根据块索引获取可学习位置编码
        block_pos_enc = self.block_position_encodings[block_indices]

        # 根据系数索引获取固定频率编码
        freq_pos_enc = self.freq_position_encodings[coeff_indices]

        # 组合两种编码
        return block_pos_enc + freq_pos_enc
if __name__ == "__main__":
    num_blocks = 256  # 假设256个DCT块
    num_coeffs = 64   # 每个块有64个DCT系数
    d_model = 128     # 假设模型的维度为128

    # 实例化位置编码模块
    pos_encoder = FrequencyAwareLearnablePositionalEncoding(num_blocks, num_coeffs, d_model)

    # 假设某个批次的数据
    block_indices = torch.randint(0, num_blocks, (10,))  # 随机选择10个块的索引
    coeff_indices = torch.randint(0, num_coeffs, (10,))  # 随机选择10个系数的索引

    # 获取位置编码
    pos_encodings = pos_encoder(block_indices, coeff_indices)
    print(pos_encodings)