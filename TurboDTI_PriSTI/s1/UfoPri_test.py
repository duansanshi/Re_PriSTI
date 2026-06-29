import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from UfoPri_Datamodule import UfoPriDataModule
from UfoPri_LightningModule_x0_skip_test import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch


def uniform_descending_list(t):
    return [round(x) for x in 
            list(reversed([i * (99 / (t - 1)) for i in range(t)]))]
device_num = 0
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)
#parser.add_argument("--nsample", type=int, default=100)


args = parser.parse_args()
print(args)

path = "shared/config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42

# 设置不同种子的列表
#seeds = [24, 35, 42, 56, 70]
seeds = [1]
#seeds = [1,2,3,4,5]
#seeds = [35]
results = []  # 用于存储每个种子的结果
MAE_results = []  # 用于存储每个种子的结果
MSE_results = []
for seed in seeds:
    print(f"Running with seed: {seed}")
    config["seed"] = seed
    seed_everything(seed)


    checkpoint_path = "./UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
    ufopri = UfoPriLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)

    # # if unconditional
    # ufopri = UfoPriLightningModule(config,args.device,target_dim=36,seq_len=36)
    # ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240904_115846/model.pth"))
    # if unconditional
    
    #ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/x0-predictor-aqi/model.pth"))
    ufopri.generator.load_state_dict(torch.load("./save/aqi36/model.pth"))
    # ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/Hybrid_MAE_9.09/model.pth"))
    # ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/Hybrid_MAE_9.17/model.pth"))
    
    
    # ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/Hybrid_MAE_9.09/model.pth"))
    #ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/x0-predictor-aqi/model.pth"))
    #ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240925_142238/model.pth"))


    dm = UfoPriDataModule()
    #ufopri.showcoeff()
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

#     ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
#     ufopri.test_for_general_consistency(t,diff_input_t,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t)
###########################################################################################
# t = 80
# t_minus1 = 10
# for batch in dm.test_dataloader():
#     first_batch = batch
#     break
# (
#             observed_data,
#             observed_mask,
#             observed_tp,
#             gt_mask,
#             _,
#             cut_length,
#             coeffs,
#             cond_mask
#         ) = ufopri.generator.process_data(batch)
# side_info = ufopri.generator.get_side_info(observed_tp, cond_mask)
# itp_info = coeffs.unsqueeze(1)
# eval_mask = observed_mask - cond_mask
# num_eval = eval_mask.sum()
# alpha_t_minus1 = ufopri.generator.alpha_torch[t_minus1] #实际上是alpha杠
# noise = torch.randn_like(observed_data)
# x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

# alpha_t = ufopri.generator.alpha_torch[t] #实际上是alpha杠
# noise1 = torch.randn_like(observed_data)
# x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1
# diff_input_t = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)
# diff_input_tminus1 = ((1-cond_mask)*x_t_minus1).unsqueeze(1) #(B,1,K,L)
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240807_025838/tmp_model189.pth"))
# ufopri.test_for_x0_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask)
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
# ufopri.test_for_epsilon_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t,x_t_minus1)
###########################################################################################
    #ufopri.list1 = [99]
    #     #ufopri.list1 = [99,85,70,55,40,30,20]
    #     #ufopri.list1 =  [99,79,59,49,39,29,19] #8.95/8.85(100samples) seed 35
    #     #ufopri.list1 = [99, 92, 71, 56, 54, 39, 22,5]
    #     #ufopri.list1  = [99, 92, 71, 56, 54, 39, 22]
    #ufopri.list1 = [99, 77, 48, 35, 34, 28, 7] #8.90/8.819
    #ufopri.list1 = [99,85,71,57,43,29,13] 
    
    #ufopri.list1 = [99, 70, 31, 25, 19, 13, 4]
    #ufopri.list1 = [99,79,59,49,39,29,9] #8.93/8.82(100samples) seed 35
    #ufopri.list1 = [99,89,79,69,59,49,39,29,19,9]
    #ufopri.list1=  [99, 89, 83, 41, 37, 13, 10, 6]
    ufopri.list1 =    [99, 85, 81, 41, 40, 25, 10] 
    #ufopri.list1 =    [99, 85, 81, 41, 40, 25, 10] 
    #ufopri.list1 =    [99, 84, 75, 56, 34, 20, 9]
    #ufopri.list1 = [99, 83, 41, 19, 11, 8, 7] 
    # ufopri.list1 =  [99, 83, 41, 12, 11, 8, 7]
    # ufopri.list2 = [99, 83, 41, 12, 11, 8, 7]
    #ufopri.list1 = [99, 85, 81, 41, 40, 25, 10]
    #ufopri.list2 = [99, 84, 59, 50, 37, 34, 22] 
    #ufopri.list1 = [99,85,71,57,43,29,15]
    #ufopri.list1 = [99, 77.1, 48.3, 35.5, 34.9, 28.5, 7.4]
    #ufopri.list1 = [99,87.0919,70.6950,47.04,23.06,9.21,2.73]
    #ufopri.list1 = [99,54]
    #ufopri.list1 = [99, 64, 56, 34, 4, 3, 2]
    # 自定义一个只返回第 k 个 batch 的 dataloader
    # def single_batch_dataloader(dataloader, k):0
    #     for batch_idx, batch in enumerate(dataloader):
    #         if batch_idx == k:
    #             yield batch
    #             break  # 只返回第 k 个 batch
    # for k in range(0,10):
    #     # single_batch_val_dataloader = single_batch_dataloader(dm.val_dataloader(), k)
    #     trainer = pl.Trainer(
    #         #accelerator="auto",
    #         devices = [0],
    #     )
    #     # trainer.test(model=ufopri,dataloaders=dm.val_dataloader())
    #     #trainer.validate(model=ufopri,dataloaders=dm.train_dataloader())
    #     trainer.test(model=ufopri,dataloaders=single_batch_dataloader(dm.val_dataloader(),k))
    trainer = pl.Trainer(
            #accelerator="auto",
            devices = [device_num],
        )
    # trainer = pl.Trainer(
    #     strategy="ddp",
    #     devices = 4
    # )
    #trainer.fit(model=ufopri,train_dataloaders=dm.train_dataloader())
    
    trainer.test(model=ufopri,dataloaders=dm.test_dataloader())
    #trainer.validate(model=ufopri,dataloaders=dm.test_dataloader())
    with open("AQI_results.txt", "a") as file:  # "a" mode to append each epoch result
        file.write(f"Seed {seed}: MAE={ufopri.MAE}, MSE={ufopri.MSE}\n")
    MAE_results.append(ufopri.MAE)
    MSE_results.append(ufopri.MSE)

import math

def calculate_mean(numbers):
    return sum(numbers) / len(numbers)

def calculate_variance(numbers, mean):
    return sum((x - mean) ** 2 for x in numbers) / len(numbers)

def calculate_standard_deviation(variance):
    return math.sqrt(variance)



MAE_mean = calculate_mean(MAE_results)
MAE_variance = calculate_variance(MAE_results, MAE_mean)
MAE_standard_deviation = calculate_standard_deviation(MAE_variance)

# Display the results
print(f"MAE_Mean: {MAE_mean}")
print(f"MAE_Variance: {MAE_variance}")
print(f"MAE_Standard Deviation: {MAE_standard_deviation}")

print(MSE_results)
#MSE_results = [math.sqrt(i) for i in MSE_results]
MSE_mean = calculate_mean(MSE_results)
MSE_variance = calculate_variance(MSE_results, MSE_mean)
MSE_standard_deviation = calculate_standard_deviation(MSE_variance)

# Display the results
print(f"MSE_Mean: {MSE_mean}")
print(f"MSE_Variance: {MSE_variance}")
print(f"MSE_Standard Deviation: {MSE_standard_deviation}")