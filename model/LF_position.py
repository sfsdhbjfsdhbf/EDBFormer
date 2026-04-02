import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange

def generate_position_encoding(height, width, edge_ratio=0.1):
    position_encoding = np.zeros((height, width))
    edge_width = int(min(height, width) * edge_ratio)

    for i in range(height):
        for j in range(width):
            distance_to_edge = min(i, height - i - 1, j, width - j - 1)
            if distance_to_edge < edge_width:
                position_encoding[i, j] = distance_to_edge / edge_width
            else:
                position_encoding[i, j] = 1

    return torch.tensor(position_encoding, dtype=torch.float32)

class CVTEncoder(nn.Module):
    def __init__(self, in_channels, heads, depth, length, image_size=16, dim=64, pool='cls', dropout=0., emb_dropout=0., scale_dim=4, share_kv=False):
        super().__init__()
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        self.pool = pool
        self.dim = in_channels
        self.image_size = image_size

        # 定义可学习的位置信息编码
        initial_position_encoding = generate_position_encoding(image_size, image_size).unsqueeze(0).unsqueeze(0)
        self.position_encoding = nn.Parameter(initial_position_encoding, requires_grad=True)

        # Convolutional Token Embedding
        self.stage1_conv_embed = nn.Sequential(
            nn.Conv2d(in_channels, self.dim, 3, 1, 1),
            Rearrange('b c h w -> b (h w) c', h=image_size, w=image_size),
            nn.LayerNorm(self.dim)
        )

        # Convolutions Vision Transformers block
        self.stage1_transformer = nn.Sequential(*[
            TransformerEncoderBlock(dim=self.dim, img_size=image_size, heads=heads, dim_head=self.dim,
                                    dropout=dropout, share_kv=share_kv, length=length)
            for _ in range(depth)
        ])

        self.dropout = nn.Dropout(emb_dropout)

    def forward(self, img):
        b, c, h, w = img.shape
        xs = self.stage1_conv_embed(img)
        xs = self.dropout(xs)

        # 调整位置编码大小以匹配输入图像大小
        position_encoding_resized = F.interpolate(self.position_encoding, size=(h, w), mode='bilinear', align_corners=False)
        position_encoding_resized = rearrange(position_encoding_resized, 'b c h w -> b (h w) c')

        # 将可学习的位置信息编码应用于 xs
        xs = xs + position_encoding_resized

        xs = self.stage1_transformer(xs)
        xs = rearrange(xs, 'b (h w) c -> b c h w', h=h, w=w)
        return xs

class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim, img_size, heads, dim_head, length, dropout=0., last_stage=False, share_kv=False, ffn_expansion_factor=2.66):
        super().__init__()
        self.img_size = img_size
        self.norm = nn.LayerNorm(dim)
        self.attn1 = nn.Sequential(PreNorm(dim, ChannelLinFormerAttention(dim, img_size, heads=heads, dim_head=dim_head, dropout=dropout, last_stage=last_stage, share_kv=share_kv)))
        self.attn2 = nn.Sequential(PreNorm(dim, SpLinFormerAttention(dim, img_size, heads=heads, dim_head=dim_head, dropout=dropout, last_stage=last_stage, share_kv=share_kv)))
        self.ffn = FFFN(dim, img_size=img_size, ffn_expansion_factor=ffn_expansion_factor)
        self.ln = nn.Linear(in_features=2*(64+length), out_features=(64+length), bias=False)

    def forward(self, x):
        att1 = self.attn1(x)
        att2 = self.attn2(x)
        attn = torch.cat([att1, att2], dim=-1)
        attn = self.ln(attn)
        x = x + attn
        x = x + self.ffn(self.norm(x))
        return x

class WatermarkLoss(nn.Module):
    def __init__(self, image_size, edge_ratio=0.1):
        super(WatermarkLoss, self).__init__()
        self.position_encoding = nn.Parameter(generate_position_encoding(image_size, image_size, edge_ratio).unsqueeze(0).unsqueeze(0), requires_grad=True)

    def forward(self, predicted, target):
        # 确保位置编码的尺寸与预测图像一致
        _, _, h, w = predicted.shape
        position_encoding_resized = F.interpolate(self.position_encoding, size=(h, w), mode='bilinear', align_corners=False)

        # 计算加权的 MSE 损失
        loss = F.mse_loss(predicted * position_encoding_resized, target * position_encoding_resized)
        return loss

if __name__ == "__main__":
    # 定义图像和模型
    img = torch.randn([1, 64, 32, 32])  # 使用不同大小的图像
    target = torch.randn([1, 64, 32, 32])  # 示例目标图像
    watermark = torch.randn([1, 30])  # 示例水印消息

    model = CVTEncoder(image_size=32, in_channels=64, depth=4, heads=6, length=30)
    criterion = WatermarkLoss(image_size=32)  # 使用图像大小初始化损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 前向传播
    predicted = model(img)

    # 计算损失
    loss = criterion(predicted, target)
    print("Initial Loss:", loss.item())

    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 再次前向传播以查看损失变化
    predicted = model(img)
    loss = criterion(predicted, target)
    print("Loss after one step:", loss.item())
