import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_aqi36 import get_dataloader
import pytorch_lightning as pl
import numpy as np
import torch
import yaml

# from main_model import PriSTI_aqi36

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

with open("./shared/config/base.yaml", "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = 0
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = SEED



# model = PriSTI_aqi36(config, "cuda:0").to("cuda:0")
train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(
        batch_size=16, device="cuda:1", val_len=0.1,
        is_interpolate=True, num_workers=40,
        target_strategy="hybrid", mask_sensor=[]
    )
class LimitedDataLoader:
    def __init__(self, dataloader, limit):
        # 提前缓存前 limit 个 batch
        self.dataloader = list(dataloader)[:limit]
        self.limit = limit

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return min(len(self.dataloader), self.limit)

    def __getitem__(self, index):
        if index < 0 or index >= len(self.dataloader):
            raise IndexError(f"Index {index} out of range for LimitedDataLoader with length {len(self.dataloader)}")
        return self.dataloader[index]


# cnt = 0
# for batch in test_loader:
#         (
#             observed_data,
#             observed_mask,
#             observed_tp,
#             gt_mask,
#             _,
#             cut_length,
#             coeffs,
#             _,
#         ) = model.process_data(batch)
#         eval_mask = observed_mask-gt_mask
#         cnt+=eval_mask.sum().item()
# print(cnt)

class UfoPriDataModule(pl.LightningDataModule):
    def train_dataloader(self):
        #return train_loader
        return LimitedDataLoader(train_loader,limit=500)
    
    def val_dataloader(self):
        return valid_loader
    
    def test_dataloader(self):
        return test_loader
        #return LimitedDataLoader(test_loader,limit=5).__getitem__(1)


if __name__ == "__main__":
    dm = UfoPriDataModule()
    train_loader = dm.train_dataloader()
    for batch in train_loader:
        this = batch
        break
    print(this)
  