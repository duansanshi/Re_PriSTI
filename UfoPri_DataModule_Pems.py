from dataset_pemsbay import get_dataloader
import pytorch_lightning as pl
import numpy as np
import torch
import yaml

# from main_model import PriSTI_aqi36

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

with open("/home/duanlei/data/AccPriSTI/config/traffic.yaml", "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = 0
config["model"]["target_strategy"] = "hybrid"
config["diffusion"]["adj_file"] = 'pems-bay'
config["seed"] = SEED


train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(
        batch_size=4, device="cuda:0", val_len=0.1, missing_pattern="point",
        is_interpolate=True, num_workers=16,
        target_strategy="hybrid",
    )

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

class LimitedDataLoader:
    def __init__(self, dataloader, limit):
        self.dataloader = dataloader
        self.limit = limit

    def __iter__(self):
        batch_count = 0
        for batch in self.dataloader:
            if batch_count >= self.limit:
                break
            yield batch
            batch_count += 1

    def __len__(self):
        return min(len(self.dataloader), self.limit)


class UfoPriDataModule(pl.LightningDataModule):
    def train_dataloader(self):
        return train_loader
    
    def val_dataloader(self):
        return LimitedDataLoader(valid_loader,limit=50)
    
    def test_dataloader(self):
        return test_loader
    


if __name__ == "__main__":
    dm = UfoPriDataModule()
    train_loader = dm.train_dataloader()
    for batch in train_loader:
        this = batch
        break
    print(this)
  