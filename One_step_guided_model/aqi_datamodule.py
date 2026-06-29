import sys
sys.path.append("/home/duanlei/AccPriSTI/")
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
with open("/home/duanlei/AccPriSTI/config/base.yaml", "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = 0
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = SEED



# 数据模块
class AqiDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=16, device="cuda:1", num_workers=4):
        super().__init__()
        self.batch_size = batch_size
        self.device = device
        self.num_workers = num_workers
        
        
        # 获取验证和测试数据（假设仍使用 get_dataloader）
        self.train_loader, self.valid_loader, self.test_loader, self.scaler, self.mean_scaler = get_dataloader(
            batch_size=batch_size,
            device=device,
            val_len=0.1,
            is_interpolate=True,
            num_workers=num_workers,
            target_strategy="hybrid",
            mask_sensor=[]
        )

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.valid_loader

    def test_dataloader(self):
        return self.test_loader

if __name__ == "__main__":
    pass