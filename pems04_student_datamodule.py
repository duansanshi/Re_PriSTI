
from dataset_pems04 import get_dataloader
import pytorch_lightning as pl
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
import random

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

# 加载配置文件
with open("/home/duanlei/121/AccPriSTI/config/traffic.yaml", "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = 0
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'pems-04'
config["seed"] = SEED

# 定义自定义数据集类，加载到 CPU
class Pems04Dataset(Dataset):
    def __init__(self, num_samples=742, device="cpu",data_type="ddpm",ddpm_ratio=0.5):
        self.num_samples = num_samples
        self.device = device
        ddpm_base = "/home/duanlei/121/AccPriSTI/sample_pems04_ddpm_pristi/0/sample_{}.pt"
        ddim_base = "/home/duanlei/121/AccPriSTI/sample_pems04_consistency_pristi/sample_{}.pt"
        if data_type == "ddpm":
            self.paths = [ddpm_base.format(i) for i in range(num_samples)]
        elif data_type == "ddim":
            self.paths = [ddim_base.format(i) for i in range(num_samples)]
        elif data_type == "hybrid":
         
            self.paths = []
            for i in range(num_samples):
                if random.random() < ddpm_ratio:
                    self.paths.append(ddpm_base.format(i))
                else:
                    self.paths.append(ddim_base.format(i))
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
    def __init__(self, batch_size=16, device="cuda:1", num_workers=16,data_type="ddpm",ddpm_ratio=0.5,num_samples=742):
        super().__init__()
        self.batch_size = batch_size
        self.device = device
        self.num_workers = num_workers
        self.num_samples = num_samples
        
        # 初始化数据集（数据加载到 CPU）
        self.train_dataset = Pems04Dataset(num_samples=num_samples, device="cpu",data_type=data_type,ddpm_ratio=ddpm_ratio)

        self.train_loader_orig, self.valid_loader, self.test_loader, self.scaler, self.mean_scaler = get_dataloader(
        batch_size=batch_size,
            device=device, val_len=0.1, missing_pattern="point",
        is_interpolate=True, num_workers=num_workers,
        target_strategy="hybrid",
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