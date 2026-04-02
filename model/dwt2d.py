import torch
import pywt
import numpy as np
import pytorch_wavelets as ptw
def dwt2d(x, wavelet='haar'):
    x_np = x.detach().numpy();
    coeffs=pywt.dwt2(x_np,wavelet)
    cA, (cH, cV, cD) = coeffs
    out = np.stack((cA, cH, cV, cD),axis=-1)
    out = torch.from_numpy(out)
    return out
def idwt2d(coeffs, wavelet='haar'):
    # 将 PyTorch 张量转换为 NumPy 数组
    coeffs_np = coeffs.detach().numpy()
    # 分离不同的系数
    cA = coeffs_np[..., 0]
    cH = coeffs_np[..., 1]
    cV = coeffs_np[..., 2]
    cD = coeffs_np[..., 3]
    # 重构系数元组以符合 pywt.idwt2 的要求
    coeffs_tuple = (cA, (cH, cV, cD))
    # 进行逆离散小波变换
    output_np = pywt.idwt2(coeffs_tuple, wavelet)
    # 将结果转换回 PyTorch 张量
    output = torch.from_numpy(output_np)
    return output


# Example usage
if __name__ == "__main__":
    B, C, H, W = 40, 228, 16, 16  # Assuming input tensor has this shape
    x1 = torch.randn(40,16,228,16,16)
    x2 = torch.randn(40,16,164,16,16)
    img_tensor = torch.randn(1, 1, 256, 256)  # 形状为 [batch_size, channels, height, width]

# 创建DWT和IDWT对象，指定小波类型，这里使用'haar'小波
    dwt = ptw.DWTForward(wave='haar', J=1)  # J=1 表示进行一级小波分解
    idwt = ptw.DWTInverse(wave='haar')

    # 执行离散小波变换
    Yl, Yh = dwt(x1)

    # 执行逆离散小波变换
    reconstructed_img = idwt((Yl, Yh))


    coeffs1  = dwt2d(x1)
    coeffs2 = dwt2d(x2)
    print(coeffs1.shape)
    weight = coeffs1*coeffs2
    print(coeffs2.shape)
    y1 = idwt2d(coeffs1)

