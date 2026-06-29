import sys
import os
import matplotlib.pyplot as plt
import numpy as np
# 动态添加主目录到 sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



from UfoPri_Datamodule import UfoPriDataModule
from UfoPri_LightningModule_x0_skip_test import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 4
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)
#parser.add_argument("--nsample", type=int, default=100)


args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42

# 设置不同种子的列表
#seeds = [24, 35, 42, 56, 70]
#seeds = [1,2,3,4,5]
seeds = [35]
results = []  # 用于存储每个种子的结果
MAE_results = []  # 用于存储每个种子的结果
MSE_results = []
checkpoint_path = "/home/duanlei/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
ufopri = UfoPriLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)




ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/aqi36/model.pth"))


dm = UfoPriDataModule()
def draw_coeffs(coeffs,observed_data,samples):
    B, K, L = coeffs.shape
    
    for i in range(K):
        # 获取每个序列的数据
        sequence_data = coeffs[:, i, :].reshape(B * L)
        sequence_data_observed = observed_data[:, i, :].reshape(B * L)
        sequence_data_samples = samples[:, i, :].reshape(B * L)


        plt.figure(figsize=(10, 6))
        
        # 绘制 coeffs 和 observed_data 曲线，使用不同颜色
        #plt.plot(np.arange(B * L), sequence_data, label=f'Sequence {i+1} (Coeffs)', color='b')  # 蓝色
        plt.plot(np.arange(B * L), sequence_data_observed, label=f'Sequence {i+1} (Observed)', color='r')  # 红色
        plt.plot(np.arange(B * L), sequence_data_samples, label=f'Sequence {i+1} (Samples)', color='g')  # 绿色
        
        # 图形设置
        plt.xlabel('Time step')
        plt.ylabel('Value')
        plt.title(f'Time Series {i+1}')
        plt.legend()
        plt.grid(True)

        # 保存图像
        plt.savefig(f'/home/duanlei/AccPriSTI/pictures/time_series_{i+1}.png')
        plt.close()  # 关闭图形，防止内存泄漏

#ufopri.showcoeff()
cnt = 1
batch_needed = 4
for batch in dm.test_dataloader():
    if cnt == batch_needed:
        first_batch = batch
        break
    cnt += 1
(
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            _,
            cut_length,
            coeffs,
            cond_mask
        ) = ufopri.generator.process_data(batch)
for seed in seeds:
    print(f"Running with seed: {seed}")
    config["seed"] = seed
    seed_everything(seed)
    print(coeffs.shape)
    print(coeffs)
    
    max_value = torch.max(observed_data)
    min_value = torch.min(observed_data)

    print(f"最大值: {max_value}")
    print(f"最小值: {min_value}")

##########################################################################################
# for batch in dm.test_dataloader():
#     first_batch = batch
#     break
# for t in range(0,101,5):

#     (
#                 observed_data,
#                 observed_mask,
#                 observed_tp,
#                 gt_mask,
#                 _,
#                 cut_length,
#                 coeffs,
#                 cond_mask
#             ) = ufopri.generator.process_data(batch)
#     side_info = ufopri.generator.get_side_info(observed_tp, cond_mask)
#     itp_info = coeffs.unsqueeze(1)
#     eval_mask = observed_mask - cond_mask
#     num_eval = eval_mask.sum()
#     alpha_t = ufopri.generator.alpha_torch[t] #实际上是alpha杠
#     noise = torch.randn_like(observed_data)
#     x_t = (alpha_t**0.5)*observed_data + (1.0 - alpha_t)**0.5*noise


#     diff_input_t = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)

#     ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/aqi36/model.pth"))
#     ufopri.test_for_general_consistency(t,diff_input_t,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t)
###########################################################################################
    # t = 80
    # t_minus1 = 10
    #ufopri.list1 = [99, 77, 48, 35, 34, 28, 7] #8.90/8.819
    #ufopri.list1 = [99, 85, 81, 41, 40, 25, 10]
    ufopri.list1 =  [99, 83, 41, 12, 11, 8, 7]
    #ufopri.list1 = [99,85,71,57,43,29,15]
    ufopri.to(f"cuda:{device_num}")
    
    print(ufopri.device)
    side_info = ufopri.generator.get_side_info(observed_tp, cond_mask)
    itp_info = coeffs.unsqueeze(1)
    eval_mask = observed_mask - cond_mask
    num_eval = eval_mask.sum().item()
    samples = ufopri.DDIMimpute(observed_data, cond_mask, side_info, 10, itp_info,consis_flag=1,phased_flag=1,observed_mask=observed_mask)
    samples_median=samples.median(dim=1).values
    #draw_coeffs(coeffs.cpu(),observed_data.cpu(),((1-cond_mask)*samples_median+cond_mask*observed_data).cpu())
    scaler = torch.from_numpy(ufopri.train_std).to(ufopri.device).float()
    mae = torch.abs((samples_median-observed_data)*eval_mask)*scaler
    mse = torch.square((samples_median-observed_data)*eval_mask)*scaler**2
    MAE = mae.sum().item()/num_eval
    MSE = mse.sum().item()/num_eval
    print(num_eval)
    print(MAE)
    print(MSE)
###########################################################################################
    #ufopri.list1 = [99]
    #     #ufopri.list1 = [99,85,70,55,40,30,20]
    #     #ufopri.list1 =  [99,79,59,49,39,29,19] #8.95/8.85(100samples) seed 35
    #     #ufopri.list1 = [99, 92, 71, 56, 54, 39, 22,5]
    #     #ufopri.list1  = [99, 92, 71, 56, 54, 39, 22]
    # ufopri.list1 = [99, 77, 48, 35, 34, 28, 7] #8.90/8.819
    # ufopri.list1 = [99, 78, 54, 50, 30, 27, 18]
    
    #ufopri.list1 = [99, 70, 31, 25, 19, 13, 4]
    #ufopri.list1 = [99,79,59,49,39,29,9] #8.93/8.82(100samples) seed 35
    #ufopri.list1 = [99,89,79,69,59,49,39,29,19,9]
    #ufopri.list1=  [99, 89, 83, 41, 37, 13, 10, 6]
    #ufopri.list1 =    [99, 85, 81, 41, 40, 25, 10] 
    #ufopri.list1 =    [99, 85, 81, 41, 40, 25, 10] 
    #ufopri.list1 =    [99, 84, 75, 56, 34, 20, 9]
    #ufopri.list1 = [99, 83, 41, 19, 11, 8, 7] 
    # ufopri.list1 =  [99, 83, 41, 12, 11, 8, 7]
    # ufopri.list2 = [99, 83, 41, 12, 11, 8, 7]
    #ufopri.list1 = [99, 85, 81, 41, 40, 25, 10]
    #ufopri.list2 = [99, 85, 81, 41, 40, 25, 10] 
    #ufopri.list1 = [99,85,71,57,43,29,15]
    #ufopri.list1 = [99,85,71,57,43,29,15]
    # 自定义一个只返回第 k 个 batch 的 dataloader
    # def single_batch_dataloader(dataloader, k):
    #     for batch_idx, batch in enumerate(dataloader):
    #         if batch_idx == k:
    #             yield batch
    #             break  # 只返回第 k 个 batch
    # for k in range(0,6):
    #     # single_batch_val_dataloader = single_batch_dataloader(dm.val_dataloader(), k)
    #     trainer = pl.Trainer(
    #         #accelerator="auto",
    #         devices = [device_num],
    #     )
    #     # trainer.test(model=ufopri,dataloaders=dm.val_dataloader())
    #     #trainer.validate(model=ufopri,dataloaders=dm.train_dataloader())
    #     trainer.test(model=ufopri,dataloaders=single_batch_dataloader(dm.test_dataloader(),k))

    # trainer = pl.Trainer(
    #         #accelerator="auto",
    #         devices = [device_num],
    #     )
 
    # trainer.test(model=ufopri,dataloaders=dm.val_dataloader())




