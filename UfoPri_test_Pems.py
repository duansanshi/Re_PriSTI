from UfoPri_DataModule_Pems import UfoPriDataModule
from UfoPri_LightningModule_Pems import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch


parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
parser.add_argument('--device', default='cuda:1', help='Device for Attack')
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
config["diffusion"]["adj_file"] = 'pems-bay'
config["seed"] = 42

seed_everything(24)


ufopri = UfoPriLightningModule(config,device=args.device,target_dim=325,seq_len=24)
ufopri.generator.load_state_dict(torch.load("/home/duanlei/AccPriSTI/save/pemsbay_block_20241031_192434/tmp_model179.pth"))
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
#ufopri.list1 =  [49, 42, 10, 8]
ufopri.list1 = [49, 42, 41, 10]
#ufopri.list1 = [49,42,35,27,16,8]
trainer = pl.Trainer(
    #accelerator="auto",
    devices = [1],
)

trainer.test(model=ufopri,dataloaders=dm.test_dataloader())
print(ufopri.list1)