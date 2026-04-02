import torch
from diffusers import UNet2DModel, DDIMScheduler

class DenoisedDiffusers(torch.nn.Module):
    def __init__(self,rescale=100):
        self.rescale= rescale
        super().__init__()
        # 加载扩散模型和调度器
        self.model = UNet2DModel(
            sample_size=128,  # 输入图像的大小
            in_channels=3,    # 输入通道数，对于RGB图像是3
            out_channels=3,   # 输出通道数
            layers_per_block=1,  # 每个UNet block中的层数
            block_out_channels=(32, 64, 128),  # 每个block的输出通道数
            down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
        )
        self.scheduler = DDIMScheduler(num_train_timesteps=1000)

    def sdedit(self, x, t):
        # 假设输入 `x` 在 [0, 1]，重新缩放到 [-1, 1]
        self.scheduler.set_timesteps(self.rescale)

        # 使用扩散调度器进行正向采样（添加噪声）
        rand_noise =  torch.rand_like(x)
        x_t = torch.full((x.shape[0],), t, device=x.device).long()
        noisy_x = self.scheduler.add_noise(x,rand_noise, x_t)

        # 准备去噪过程的反向时间步
        indices = list(range(t + 1))[::-1]

        # 开始去噪过程
        for i in indices:
            # 生成模型输出
            model_output = self.model(noisy_x, torch.full((x.shape[0],), i, device=x.device).long()).sample
            noisy_x = self.scheduler.step(model_output,i, noisy_x).prev_sample

        return noisy_x

    def forward(self, x, timesteps, noise=None):
        if noise is None:
            noise = torch.randn_like(x)
        noisy_x = self.scheduler.add_noise(x, noise, timesteps)
        pred_noise = self.model(noisy_x, timesteps).sample
        noisy_y = self.scheduler.step(pred_noise, timesteps, noisy_x).prev_sample
        return noisy_y