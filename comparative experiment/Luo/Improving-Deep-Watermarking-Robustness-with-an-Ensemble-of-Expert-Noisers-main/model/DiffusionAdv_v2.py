import torch
from diffusers import DDIMPipeline

class DenoisedDiffusers(torch.nn.Module):
    def __init__(self,rescale=50):
        self.rescale= rescale
        super().__init__()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        # 加载扩散模型和调度器
        self.pipe = DDIMPipeline.from_pretrained("dboshardy/ddim-butterflies-128",local_files_only=True).to(self.device)


    def sdedit(self, x,t):
        # 假设输入 `x` 在 [0, 1]，重新缩放到 [-1, 1]
        self.pipe.scheduler.set_timesteps(self.rescale)
        # 使用扩散调度器进行正向采样（添加噪声）
        model_output = self.pipe.unet(x, torch.full((x.shape[0],), t, device=x.device).long()).sample
        noisy_x = self.pipe.scheduler.step(model_output,t, x).prev_sample

        return noisy_x