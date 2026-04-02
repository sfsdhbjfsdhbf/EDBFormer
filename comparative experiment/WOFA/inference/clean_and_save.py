import torch
import os
import torch.distributed as dist
import sys


# 假设您的 Stage1_Model.py 文件在当前 Python 路径下
# 如果需要导入模型类，请取消注释并根据您的实际文件名调整
# from Stage1_Model import MessageProcessor, MessageExtractor

# -------------------------------------------------------------
# 核心函数：加载、清理并保存模型权重
# -------------------------------------------------------------
def clean_and_save(model_path, output_path):
    """
    加载原始的 DDP 模型文件，提取并清理 state_dict，然后保存为干净文件。
    """
    if not os.path.exists(model_path):
        print(f"❌ 警告：文件未找到: {model_path}。跳过清理。")
        return

    print(f"\n--- 尝试加载原始文件: {model_path} ---")

    try:
        # 1. 加载原始文件 (使用 CPU 映射以避免 GPU 内存问题)
        # ⚠️ 注意：这里可能需要模型的类定义才能成功反序列化完整的 DDP 对象
        original_data = torch.load(model_path, map_location='cpu')

        # 2. 提取 state_dict
        if isinstance(original_data, torch.nn.Module) and hasattr(original_data, 'module'):
            # 情况 1: 完整的 DDP 对象 (PyTorch 1.x 中常见)
            print("识别为完整的 DDP 对象。")
            state_dict_to_save = original_data.module.state_dict()
        elif isinstance(original_data, dict):
            # 情况 2: 已经是 state_dict 格式 (训练脚本可能直接保存了 state_dict)
            print("识别为 state_dict 字典格式。")
            state_dict_to_save = original_data
        else:
            # 情况 3: 完整的模型对象 (非DDP)
            print("识别为完整的 nn.Module 对象。")
            state_dict_to_save = original_data.state_dict()

        # 3. 清理 'module.' 前缀
        final_state_dict = {}
        for k, v in state_dict_to_save.items():
            # 移除 'module.' 前缀 (这是 DDP 带来的)
            final_state_dict[k.replace('module.', '')] = v

        # 4. 重新保存干净的 state_dict
        torch.save(final_state_dict, output_path)
        print(f"✅ 成功！干净的权重已重新保存到: {output_path}")

    except Exception as e:
        print(f"❌ 严重错误：清理 {model_path} 失败！")
        print(f"错误信息: {e}")
        # 如果是 DDP 初始化错误，请确保运行了 init_process_group
        print("请确保已在 main 块中正确初始化了分布式进程组 (dist.init_process_group)。")


# -------------------------------------------------------------
# 主运行块
# -------------------------------------------------------------
if __name__ == '__main__':

    # --- 步骤 1: DDP 初始化（必须满足 torch.load 加载 DDP 对象的要求） ---
    try:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '19889'
        # 使用 Gloo 后端，因为它在 Linux/Windows 上比 NCCL 更稳定地用于单进程初始化
        dist.init_process_group(backend='gloo', rank=0, world_size=1)
        print(f"PyTorch 版本: {torch.__version__}")
        print("分布式进程组 (GLOO) 初始化成功。")
    except Exception as e:
        print(f"❌ 分布式初始化失败。请检查环境。错误: {e}")
        sys.exit(1)

    # --- 步骤 2: 定义要清理的文件路径 ---
    os.makedirs('cleaned_models', exist_ok=True)

    models_to_clean = [
        # (原始路径, 新路径)
        ('models/encoder.pth', 'cleaned_models/encoder_CLEAN.pth'),
        ('models/decoder.pth', 'cleaned_models/decoder_CLEAN.pth'),
        ('saved_models/embedder.pth', 'cleaned_models/embedder_CLEAN.pth'),
        ('saved_models/extractor.pth', 'cleaned_models/extractor_CLEAN.pth'),
    ]

    # --- 步骤 3: 批量执行清理 ---
    for original_path, clean_path in models_to_clean:
        clean_and_save(original_path, clean_path)

    # --- 步骤 4: 清理环境 ---
    dist.destroy_process_group()
    print("\n所有模型清理尝试完成。请检查 'cleaned_models' 目录。")