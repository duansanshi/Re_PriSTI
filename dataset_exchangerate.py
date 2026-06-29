import pickle
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import torch
import torchcde
from utils import get_randmask, get_block_mask

def sample_mask(shape, p=0.0015, p_noise=0.05, max_seq=1, min_seq=1, rng=None):
    if rng is None:
        rand = np.random.random
        randint = np.random.randint
    else:
        rand = rng.random
        randint = rng.integers
    mask = rand(shape) < p
    for col in range(mask.shape[1]):
        idxs = np.flatnonzero(mask[:, col])
        if not len(idxs):
            continue
        fault_len = min_seq
        if max_seq > min_seq:
            fault_len += randint(max_seq - min_seq)
        idxs_ext = np.concatenate([np.arange(i, i + fault_len) for i in idxs])
        idxs = np.unique(idxs_ext)
        idxs = np.clip(idxs, 0, shape[0] - 1)
        mask[idxs, col] = True
    mask = mask | (rand(mask.shape) < p_noise)
    return mask.astype('uint8')

class Exchange_Dataset(Dataset):
    def __init__(self, eval_length=24, mode="train", val_len=0.1, test_len=0.2,
                 missing_pattern='point', is_interpolate=False, target_strategy='random'):
        self.eval_length = eval_length
        self.is_interpolate = is_interpolate
        self.target_strategy = target_strategy
        self.mode = mode

        # Load and preprocess data
        df = pd.read_csv("./data/exchange_rate/exchange_rate.csv", usecols=lambda column: column != "date")
        data = df.values.astype(np.float32)
        n_samples, n_features = data.shape
        
        # Split dataset
        val_start = int(n_samples * (1 - val_len - test_len))
        test_start = int(n_samples * (1 - test_len))
        
        # Calculate normalization parameters using training set
        # train_data = data[:val_start]
        # self.train_mean = train_data.mean(axis=0)
        # self.train_std = train_data.std(axis=0)
       
        path1 = "./data/exchange_rate/exchange_rate.pk"
        with open(path1,"rb") as f:
            self.train_mean,self.train_std = pickle.load(f)
        # print(self.train_mean)
        # print(self.train_std)
        # Normalize data
        
        #c_data = data 
        c_data = (data - self.train_mean) / self.train_std
        ob_mask = np.ones_like(data).astype('uint8')  # All values observed
        
        # Generate missing masks
        SEED = 9101112
        self.rng = np.random.default_rng(SEED)
        if missing_pattern == 'point':
            # eval_mask = sample_mask(data.shape, p=0., p_noise=0.80, 
            #                        min_seq=1, max_seq=1, rng=self.rng)
            eval_mask = sample_mask(data.shape, p=0.001, p_noise=0.15, min_seq=12, 
                                    max_seq=12 * 4, rng=self.rng)
        else:
            raise ValueError(f"Unsupported missing pattern: {missing_pattern}")
            
        gt_mask = (1 - (eval_mask | (1 - ob_mask))).astype('uint8')

        # Split data according to mode
        if mode == 'train':
            self.observed_data = c_data[:val_start]
            self.observed_mask = ob_mask[:val_start]
            self.gt_mask = gt_mask[:val_start]
        elif mode == 'valid':
            self.observed_data = c_data[val_start:test_start]
            self.observed_mask = ob_mask[val_start:test_start]
            self.gt_mask = gt_mask[val_start:test_start]
        elif mode == 'test':
            self.observed_data = c_data[test_start:]
            self.observed_mask = ob_mask[test_start:]
            self.gt_mask = gt_mask[test_start:]
        else:
            raise ValueError("Invalid mode")

        # Prepare indices for batching
        current_length = len(self.observed_data) - eval_length + 1
        self.use_index = []
        self.cut_length = []
        
        if mode == "test":
            n_sample = len(self.observed_data) // eval_length
            c_index = np.arange(0, n_sample * eval_length, eval_length)
            self.use_index = c_index.tolist()
            self.cut_length = [0] * len(c_index)
            if len(self.observed_data) % eval_length != 0:
                self.use_index.append(current_length - 1)
                self.cut_length.append(eval_length - (len(self.observed_data) % eval_length))
        else:
            self.use_index = np.arange(current_length).tolist()
            self.cut_length = [0] * current_length

    def __getitem__(self, org_index):
        index = self.use_index[org_index]
        ob_data = self.observed_data[index:index+self.eval_length]
        ob_mask = self.observed_mask[index:index+self.eval_length]
        gt_mask = self.gt_mask[index:index+self.eval_length]
        
        ob_mask_t = torch.tensor(ob_mask).float()
        if self.mode != 'train':
            cond_mask = torch.tensor(gt_mask).float()
        else:
            # Use utility functions from utils.py
            if self.target_strategy != 'random':
                cond_mask = get_block_mask(ob_mask_t, target_strategy=self.target_strategy)
            else:
                cond_mask = get_randmask(ob_mask_t)
        
        sample = {
            "observed_data": ob_data,
            "observed_mask": ob_mask.astype(np.float32),
            "gt_mask": gt_mask.astype(np.float32),
            "timepoints": np.arange(self.eval_length),
            "cut_length": self.cut_length[org_index],
            "cond_mask": cond_mask.numpy()
        }
        
        if self.is_interpolate:
            tmp_data = torch.tensor(ob_data).float()
            #itp_data = torch.where(torch.tensor(cond_mask) == 0, torch.nan, tmp_data)
            itp_data = torch.where(cond_mask.clone().detach() == 0, torch.nan, tmp_data)
            itp_data = torchcde.linear_interpolation_coeffs(
                itp_data.permute(1, 0).unsqueeze(-1)).squeeze(-1).permute(1, 0)
            sample["coeffs"] = itp_data.numpy()
            
        return sample

    def __len__(self):
        return len(self.use_index)

def get_dataloader(batch_size=64, device='cpu', val_len=0.1, test_len=0.2,
                   missing_pattern='point', is_interpolate=False, num_workers=16, 
                   target_strategy='random'):
    dataset = Exchange_Dataset(mode="train", val_len=val_len, test_len=test_len,
                             missing_pattern=missing_pattern, is_interpolate=is_interpolate,
                             target_strategy=target_strategy)
    
    train_loader = DataLoader(dataset, batch_size=batch_size, 
                             num_workers=num_workers, shuffle=True)
    
    dataset_test = Exchange_Dataset(mode="test", val_len=val_len, test_len=test_len,
                                  missing_pattern=missing_pattern, is_interpolate=is_interpolate,
                                  target_strategy=target_strategy)
    test_loader = DataLoader(dataset_test, batch_size=batch_size,
                            num_workers=num_workers, shuffle=False)
    
    dataset_valid = Exchange_Dataset(mode="valid", val_len=val_len, test_len=test_len,
                                   missing_pattern=missing_pattern, is_interpolate=is_interpolate,
                                   target_strategy=target_strategy)
    valid_loader = DataLoader(dataset_valid, batch_size=batch_size,
                             num_workers=num_workers, shuffle=False)

    scaler = torch.from_numpy(dataset.train_std).to(device).float()
    mean_scaler = torch.from_numpy(dataset.train_mean).to(device).float()
    
    return train_loader, valid_loader, test_loader, scaler, mean_scaler

if __name__ == '__main__':
    # Test dataset
    test_loader = get_dataloader()[2]
    sample = next(iter(test_loader))
    print("Sample keys:", sample.keys())
    print("Data shape:", sample["observed_data"].shape)
    print("Mask ratio:", 1 - sample["gt_mask"].mean().item())