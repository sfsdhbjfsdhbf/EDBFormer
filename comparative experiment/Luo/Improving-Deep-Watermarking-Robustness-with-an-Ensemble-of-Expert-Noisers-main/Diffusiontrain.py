import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
from model.DiffusionAdv import DenoisedDiffusers
from tqdm import tqdm

def train_diffusion_model(
    model, train_loader, val_loader, optimizer, scheduler, device, num_epochs=10, save_path="best_diffusion_model.pth"
):
    model.train()
    loss_fn = nn.MSELoss()
    best_val_loss = float("inf")  # 初始化为正无穷大

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} - Training"):
            images = images.to(device)
            batch_size = images.size(0)

            # 随机选择时间步
            timesteps = torch.randint(0, scheduler.num_train_timesteps, (batch_size,), device=device).long()

            # 添加噪声
            noise = torch.randn_like(images)
            noisy_images = scheduler.add_noise(images, noise, timesteps)

            # 前向传播
            optimizer.zero_grad()
            pred_noise = model(images, timesteps, noise)

            # 计算损失
            loss = loss_fn(pred_noise, noise)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch + 1}, Training Loss: {epoch_loss / len(train_loader)}")

        # 验证模型
        avg_val_loss = validate_diffusion_model(model, val_loader, scheduler, device)

        # 检查是否是最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved with Validation Loss: {avg_val_loss} at epoch {epoch + 1}")

def validate_diffusion_model(model, val_loader, scheduler, device):
    model.eval()
    loss_fn = nn.MSELoss()
    val_loss = 0.0

    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            batch_size = images.size(0)

            # 随机选择时间步
            timesteps = torch.randint(0, scheduler.num_train_timesteps, (batch_size,), device=device).long()

            # 添加噪声
            noise = torch.randn_like(images)
            noisy_images = scheduler.add_noise(images, noise, timesteps)

            # 前向传播
            pred_noise = model(images, timesteps, noise)


            # 计算损失
            loss = loss_fn(pred_noise, noise)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    print(f"Validation Loss: {avg_val_loss}")
    return avg_val_loss



if __name__ == "__main__":
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize(size=(128 , 128 )),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.Resize(size=(128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }
    batch_size = 16
    train_images = datasets.ImageFolder("/home/wh/ywy/dataset/randomcoco10000/train", data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=batch_size, shuffle=True,
                                               num_workers=4)

    validation_images = datasets.ImageFolder("/home/wh/ywy/dataset/randomcoco10000/val", data_transforms['test'])
    validation_loader = torch.utils.data.DataLoader(validation_images, batch_size=batch_size,
                                                    shuffle=True, num_workers=4)

    # 参数配置
    learning_rate = 1e-4
    num_epochs = 300
    save_path = "diffusion_model.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化模型和优化器
    model = DenoisedDiffusers().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 开始训练
    train_diffusion_model(model, train_loader, validation_loader, optimizer, model.scheduler, device, num_epochs, save_path)
