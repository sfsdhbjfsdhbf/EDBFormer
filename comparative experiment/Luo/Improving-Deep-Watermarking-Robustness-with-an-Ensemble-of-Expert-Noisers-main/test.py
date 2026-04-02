import torch
from model.DiffusionAdv import DenoisedDiffusers  # 确保路径和模型类正确

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 初始化模型
model = DenoisedDiffusers().to(device)

# 加载保存的权重
save_path = "diffusion_model.pth"
model.load_state_dict(torch.load(save_path, map_location=device))
