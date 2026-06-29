
from dataset_aqi36 import get_dataloader
import pytorch_lightning as pl
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

# 加载配置文件
with open("/home/duanlei/121/AccPriSTI/config/base.yaml", "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = 0
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = SEED

# 定义自定义数据集类，加载到 CPU
class AQIDataset(Dataset):
    def __init__(self, num_samples=9500, device="cpu",data_type="ddpm",ddpm_ratio=0.5):
        self.num_samples = num_samples
        self.device = device
        if data_type == "ddpm":
            self.paths = [
                #f"/home/duanlei/121/AccPriSTI/sample_AQI_DDPM/sample_{i}.pt"
                f"/home/duanlei/121/AccPriSTI/sample_easyKD/sample_{i}.pt"
                #f"/home/duanlei/121/AccPriSTI/sample_aqi_hybrid/sample_{i}.pt"
                for i in range(num_samples)
            ]
        elif data_type == "ddim":
            self.paths = [
                f"/home/duanlei/121/AccPriSTI/sample_saved/sample_{i}.pt"
                for i in range(num_samples)
            ]
        elif data_type == "hybrid":
         
            ddpm_num_samples = int(num_samples*ddpm_ratio)


            ddpm_paths = [
                f"/home/duanlei/121/AccPriSTI/sample_AQI_DDPM/sample_{i}.pt"
                for i in range(ddpm_num_samples)
            ]

            ddim_paths = [
                f"/home/duanlei/121/AccPriSTI/sample_saved/sample_{i}.pt"
                for i in range(ddpm_num_samples,num_samples)
            ]
            self.paths = ddpm_paths + ddim_paths
        else:
            print("error data_type")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        path = self.paths[idx]
        data = torch.load(path, map_location="cpu",weights_only=True)  # 加载到 CPU
        return {
            'observed_data': data['observed_data'],
            'observed_mask': data['observed_mask'],
            'observed_tp': data['observed_tp'],
            'cond_mask': data['cond_mask'],
            'coeffs': data['coeffs'],
            'teacher_sample': data['teacher_sample']
        }
    


# 数据模块
class UfoPriDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=16, device="cuda:1", num_workers=16,data_type="ddpm",ddpm_ratio=0.5,num_samples=9500):
        super().__init__()
        self.batch_size = batch_size
        self.device = device
        self.num_workers = num_workers
        self.num_samples = num_samples
        
        # 初始化数据集（数据加载到 CPU）
        self.train_dataset = AQIDataset(num_samples=num_samples, device="cpu",data_type=data_type,ddpm_ratio=ddpm_ratio)
        
        # 获取验证和测试数据（假设仍使用 get_dataloader）
        self.train_loader_orig, self.valid_loader, self.test_loader, self.scaler, self.mean_scaler = get_dataloader(
            batch_size=batch_size,
            device=device,
            val_len=0.1,
            is_interpolate=True,
            num_workers=num_workers,
            target_strategy="hybrid",
            mask_sensor=[]
        )

    def train_dataloader(self):

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=self.num_workers,
        )
        return train_loader

    def val_dataloader(self):
        return self.valid_loader

    def test_dataloader(self):
        return self.test_loader

if __name__ == "__main__":
    pass