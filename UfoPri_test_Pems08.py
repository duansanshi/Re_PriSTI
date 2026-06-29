from UfoPri_Datamodule_Pems08 import UfoPriDataModule
from UfoPri_LightningModule_Pems08 import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 1
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=10)


args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'pems-08'
config["seed"] = 42

# 设置不同种子的列表
# seeds = [24, 35, 42, 56, 70]
seeds = [1]
#seeds = [1,2,3,4,5]
MAE_results = []  # 用于存储每个种子的结果
MSE_results = []
for seed in seeds:
    print(f"Running with seed: {seed}")
    config["seed"] = seed
    seed_everything(seed)

    #checkpoint_path = "/home/duanlei/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
    #ufopri = UfoPriLightningModule.load_from_checkpoint(checkpoint_path,config=config,device =args.device,targ                                                                             et_dim=36,seq_len=36)
    ufopri = UfoPriLightningModule(config,device=args.device,target_dim=170,seq_len=24)
    #ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/PEMS08_block_20241110_202703/model.pth"))
    ufopri.generator.load_state_dict(torch.load("/home/duanlei/121/AccPriSTI/save/PEMS08_point_20241108_205725/model.pth"))
    
    dm = UfoPriDataModule()
    #ufopri.showcoeff()
###########################################################################################
# t = 60
# t_minus1 = 50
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
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/pm25_outsample_20240807_025838/tmp_model189.pth"))
# ufopri.test_for_x0_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask)
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/aqi36/model.pth"))
# ufopri.test_for_epsilon_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t,x_t_minus1)
###########################################################################################
    #ufopri.list1 = [49, 41, 39, 38, 10]
    #ufopri.list1 = [49,44,39,34,29,24,19,14,9,4]
    #ufopri.list1 =   [49, 39, 38, 37, 36, 28, 22, 20, 10, 4] 
    #ufopri.list1 = [49, 42, 10, 9]
    #ufopri.list1 = [49, 39, 29, 19, 9]
    ufopri.list1 = [49, 42, 41, 10] #CHOSEN
    #ufopri.list1 = [49, 42, 41, 10]
    
    #ufopri.list1 = [49,37,25,13] 
    #ufopri.list1 =[49, 30, 21, 9]
    trainer = pl.Trainer(
        #accelerator="auto",
        devices = [device_num],
    )
    #trainer.fit(model=ufopri,train_dataloaders=dm.train_dataloader())
    trainer.test(model=ufopri,dataloaders=dm.test_dataloader())
    with open("Pems08_results.txt", "a") as file:  # "a" mode to append each epoch result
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
MSE_results = [math.sqrt(i) for i in MSE_results]
MSE_mean = calculate_mean(MSE_results)
MSE_variance = calculate_variance(MSE_results, MSE_mean)
MSE_standard_deviation = calculate_standard_deviation(MSE_variance)

# Display the results
print(f"MSE_Mean: {MSE_mean}")
print(f"MSE_Variance: {MSE_variance}")
print(f"MSE_Standard Deviation: {MSE_standard_deviation}")
print(ufopri.n_samples)