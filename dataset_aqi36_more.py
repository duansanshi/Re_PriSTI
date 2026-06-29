import pickle
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import torch
import torchcde
from utils import get_randmask, get_hist_mask


class AQI36_Dataset(Dataset):
    def __init__(self, eval_length=36, target_dim=36, mode="train", val_len=0.1, is_interpolate=False,
                 target_strategy='hybrid', mask_sensor=None, missing_ratio=None):
        self.eval_length = eval_length
        self.target_dim = target_dim
        self.is_interpolate = is_interpolate
        self.target_strategy = target_strategy
        self.mode = mode
        self.missing_ratio = missing_ratio
        self.mask_sensor = mask_sensor

        path = "./data/pm25/pm25_meanstd.pk"
        with open(path, "rb") as f:
            self.train_mean, self.train_std = pickle.load(f)
        if mode == "train":
            month_list = [1, 2, 4, 5, 7, 8, 10, 11]
            # 1st,4th,7th,10th months are excluded from histmask (since the months are used for creating missing patterns in test dataset)
            flag_for_histmask = [0, 1, 0, 1, 0, 1, 0, 1]
        elif mode == "valid":
            month_list = [2, 5, 8, 11]
        elif mode == "test":
            month_list = [3, 6, 9, 12]
        self.month_list = month_list

        # create data for batch
        self.observed_data = []  # values (separated into each month)
        self.observed_mask = []  # masks (separated into each month)
        self.gt_mask = []  # ground-truth masks (separated into each month)
        self.index_month = []  # indicate month
        self.position_in_month = []  # indicate the start position in month (length is the same as index_month)
        self.valid_for_histmask = []  # whether the sample is used for histmask
        self.use_index = []  # to separate train/valid/test
        self.cut_length = []  # excluded from evaluation targets

        df = pd.read_csv(
            "./data/pm25/SampleData/pm25_ground.txt",
            index_col="datetime",
            parse_dates=True,
        )
        df_gt = pd.read_csv(
            "./data/pm25/SampleData/pm25_missing.txt",
            index_col="datetime",
            parse_dates=True,
        )

        for i in range(len(month_list)):
            current_df = df[df.index.month == month_list[i]]
            current_df_gt = df_gt[df_gt.index.month == month_list[i]]
            if mode == 'train' and month_list[i] in [2, 5, 8, 11]:
                cut_len = int(val_len * len(current_df))
                current_df = current_df[:-cut_len]
                current_df_gt = current_df_gt[:-cut_len]
            if mode == 'valid':
                cut_len = int(val_len * len(current_df))
                current_df = current_df[-cut_len:]
                current_df_gt = current_df_gt[-cut_len:]
            current_length = len(current_df) - eval_length + 1

            last_index = len(self.index_month)
            self.index_month += np.array([i] * current_length).tolist()
            self.position_in_month += np.arange(current_length).tolist()
            if mode == "train":
                self.valid_for_histmask += np.array(
                    [flag_for_histmask[i]] * current_length
                ).tolist()

            # mask values for observed indices are 1
            c_mask = 1 - current_df.isnull().values
            c_gt_mask = 1 - current_df_gt.isnull().values
            if len(self.mask_sensor) > 0:
                for sensor in self.mask_sensor:
                    c_gt_mask[:, sensor] = 0
                if self.mode == 'train':
                    for sensor in self.mask_sensor:
                        c_mask[:, sensor] = 0
            c_data = (
                (current_df.fillna(0).values - self.train_mean) / self.train_std
            ) * c_mask
            self.observed_mask.append(c_mask)
            self.gt_mask.append(c_gt_mask)
            self.observed_data.append(c_data)

            if mode == "test":
                n_sample = len(current_df) // eval_length
                # interval size is eval_length (missing values are imputed only once)
                c_index = np.arange(
                    last_index, last_index + eval_length * n_sample, eval_length
                )
                self.use_index += c_index.tolist()
                self.cut_length += [0] * len(c_index)
                if len(current_df) % eval_length != 0:  # avoid double-count for the last time-series
                    self.use_index += [len(self.index_month) - 1]
                    self.cut_length += [eval_length - len(current_df) % eval_length]

        if mode != "test":
            self.use_index = np.arange(len(self.index_month))
            self.cut_length = [0] * len(self.use_index)

        # masks for 1st,4th,7th,10th months are used for creating missing patterns in test data,
        # so these months are excluded from histmask to avoid leakage
        if mode == "train":
            ind = -1
            self.index_month_histmask = []
            self.position_in_month_histmask = []

            for i in range(len(self.index_month)):
                while True:
                    ind += 1
                    if ind == len(self.index_month):
                        ind = 0
                    if self.valid_for_histmask[ind] == 1:
                        self.index_month_histmask.append(self.index_month[ind])
                        self.position_in_month_histmask.append(
                            self.position_in_month[ind]
                        )
                        break
        else:  # dummy (histmask is only used for training)
            self.index_month_histmask = self.index_month
            self.position_in_month_histmask = self.position_in_month


    def __getitem__(self, org_index):
        index = self.use_index[org_index]
        c_month = self.index_month[index]
        c_index = self.position_in_month[index]

        index2 = np.random.randint(0, len(self.use_index))
        hist_month = self.index_month_histmask[index2]
        hist_index = self.position_in_month_histmask[index2]

        ob_data = self.observed_data[c_month][c_index:c_index + self.eval_length]
        ob_mask = self.observed_mask[c_month][c_index:c_index + self.eval_length]
        ob_mask_t = torch.tensor(ob_mask).float()
        gt_mask = self.gt_mask[c_month][c_index:c_index + self.eval_length]
        for_pattern_mask = self.observed_mask[hist_month][hist_index:hist_index + self.eval_length]

        if self.mode != 'train':
            cond_mask = torch.tensor(gt_mask).to(torch.float32)
        else:
            if self.target_strategy != 'random':
                cond_mask = get_hist_mask(ob_mask_t, for_pattern_mask=for_pattern_mask)
            else:
                cond_mask = get_randmask(ob_mask_t)

        s = {
            "observed_data": ob_data,
            "observed_mask": ob_mask,
            "gt_mask": gt_mask,
            "hist_mask": for_pattern_mask,
            "timepoints": np.arange(self.eval_length),
            "cut_length": self.cut_length[org_index],
            "cond_mask": cond_mask.numpy()
        }
        if self.is_interpolate:
            tmp_data = torch.tensor(ob_data).to(torch.float64)
            itp_data = torch.where(cond_mask == 0, float('nan'), tmp_data).to(torch.float32)
            itp_data = torchcde.linear_interpolation_coeffs(
                itp_data.permute(1, 0).unsqueeze(-1)).squeeze(-1).permute(1, 0)
            s["coeffs"] = itp_data.numpy()
        return s

    def __len__(self):
        return len(self.use_index)


def get_dataloader(batch_size, device, val_len=0.1, is_interpolate=False, num_workers=4, target_strategy='hybrid', mask_sensor=None):
    dataset = AQI36_Dataset(mode="train", is_interpolate=is_interpolate, target_strategy=target_strategy, mask_sensor=mask_sensor)
    train_loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True
    )
    dataset_test = AQI36_Dataset(mode="test", is_interpolate=is_interpolate, target_strategy=target_strategy, mask_sensor=mask_sensor)
    test_loader = DataLoader(
        dataset_test, batch_size=batch_size, num_workers=num_workers, shuffle=False
    )
    dataset_valid = AQI36_Dataset(mode="valid", val_len=val_len, is_interpolate=is_interpolate, target_strategy=target_strategy, mask_sensor=mask_sensor)
    valid_loader = DataLoader(
        dataset_valid, batch_size=batch_size, num_workers=num_workers, shuffle=False
    )

    scaler = torch.from_numpy(dataset.train_std).to(device).float()
    mean_scaler = torch.from_numpy(dataset.train_mean).to(device).float()

    return train_loader, valid_loader, test_loader, scaler, mean_scaler


if __name__=="__main__":
    train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(
        16, device="cuda:0", val_len=0.1,
        is_interpolate=True, num_workers=16,
        target_strategy="hybrid", mask_sensor=[]
    )
    for i in range(len(train_loader)):
        cnt = 0
        for batch in train_loader:
            if cnt == i:
                first = batch
                break
            cnt+=1
        tensor = ((first['observed_data']-first['coeffs']).to("cuda:0")*(first['observed_mask']-first['cond_mask']).to("cuda:0"))
        # tensor = tensor*scaler
        # #scaler = torch.from_numpy(self.train_std).to(self.device).float()
        # # 找出所有大于0的值
        # values_greater_than_zero = tensor[tensor != 0]
        # #values_greater_than_zero = tensor[tensor < -50 ]
        # total_points = (first['observed_mask']-first['cond_mask']).sum().item()
        # total_sum = torch.abs(tensor).sum().item()
        # # 将这些值转换为列表（如果你希望保存为列表形式）
        # values_list = values_greater_than_zero.tolist()
        # print(values_list)
        # print(len(values_list))
        # print(total_sum/total_points)
        #tensor = first['observed_data'].to("cuda:0")
        tensor = tensor*scaler+mean_scaler
        tensor = tensor*(first['observed_mask']-first['cond_mask']).to("cuda:0")
        values_greater_than_zero = tensor[tensor != 0]
        values_list = values_greater_than_zero.tolist()

        import numpy as np

        # 假设 values_list 是你已经从某个过程中得到的数据列表
        # 这里演示如何将其转换为 numpy 数组并计算标准差
        values_array = np.array(values_list)

        from scipy.stats import t, kstest

        # 自由度设为5，可以根据需要调整
        df = 10
        stat, p_value = kstest(values_array, 't', args=(df,))
        print(f"Kolmogorov-Smirnov Test for t-distribution: Statistics={stat}, p-value={p_value}")

        if p_value > 0.05:
            print("数据服从t分布")
        else:
            print("数据不服从t分布")


        # # 计算标准差
        # std_dev = np.std(values_array, ddof=0)  # ddof=0 表示使用除以 n 的标准差计算（总体标准差）
        # std_dev_sample = np.std(values_array, ddof=1)  # ddof=1 表示使用除以 n-1 的标准差计算（样本标准差）

        # print(f"Standard deviation (population): {std_dev}")
        # print(f"Standard deviation (sample): {std_dev_sample}")

        # import matplotlib.pyplot as plt
        # import numpy as np

        # # 转换为numpy数组便于处理
        # values_array = np.array(values_list)

        # # 绘制直方图
        # plt.figure(figsize=(10, 6))  # 设置图形的大小
        # plt.hist(values_array, bins=300, color='blue', alpha=0.7,density=True)  # bins指定直方图的柱数
        # plt.title('Distribution of Values')  # 设置图形标题
        # plt.xlabel('Value')  # 设置x轴标签
        # plt.ylabel('Frequency')  # 设置y轴标签
        # plt.grid(True)  # 显示网格

        # # 保存图片到文件
        # plt.savefig(f'/home/duanlei/AccPriSTI/Histogram_pictures/histogram{i}.png')  # 保存为 PNG 格式

        # plt.show()  # 显示图形
