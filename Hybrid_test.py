from UfoPri_Datamodule import UfoPriDataModule
from Hybrid_LightningModule import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch


parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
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
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42

seed_everything(35)

# checkpoint_path = "/home/duanlei/data/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
# ufopri = UfoPriLightningModule.load_from_checkpoint(checkpoint_path,config=config,device =args.device,target_dim=36,seq_len=36)
ufopri = UfoPriLightningModule(config=config,device =args.device,target_dim=36,seq_len=36).to(args.device)
dm = UfoPriDataModule()

###########################################################################################
# t = 10
# t_minus1 = 2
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
#         ) = ufopri.x0_predictor.process_data(batch)
# side_info = ufopri.x0_predictor.get_side_info(observed_tp, cond_mask)
# itp_info = coeffs.unsqueeze(1)
# eval_mask = observed_mask - cond_mask
# num_eval = eval_mask.sum()
# alpha_t_minus1 = ufopri.x0_predictor.alpha_torch[t_minus1] #实际上是alpha杠
# noise = torch.randn_like(observed_data)
# x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

# alpha_t = ufopri.x0_predictor.alpha_torch[t] #实际上是alpha杠
# noise1 = torch.randn_like(observed_data)
# x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1
# diff_input_t = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)
# diff_input_tminus1 = ((1-cond_mask)*x_t_minus1).unsqueeze(1) #(B,1,K,L)
# ufopri.test_for_x0_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask)
# ufopri.test_for_epsilon_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask,x_t,x_t_minus1)
###########################################################################################

# t = 49
# t_minus1 = t-1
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
#         ) = ufopri.x0_predictor.process_data(batch)
# side_info = ufopri.x0_predictor.get_side_info(observed_tp, cond_mask)
# itp_info = coeffs.unsqueeze(1)
# eval_mask = observed_mask - cond_mask
# num_eval = eval_mask.sum()

# alpha_t_minus1 = ufopri.x0_predictor.alpha_torch[t_minus1] #实际上是alpha杠
# noise = torch.randn_like(observed_data)
# x_t_minus1 = (alpha_t_minus1**0.5)*observed_data + (1.0 - alpha_t_minus1)**0.5*noise

# alpha_t = ufopri.x0_predictor.alpha_torch[t] #实际上是alpha杠
# noise1 = torch.randn_like(observed_data)
# x_t = (alpha_t/alpha_t_minus1)**0.5*x_t_minus1 + (1.0-(alpha_t/alpha_t_minus1))**0.5*noise1

# diff_input_t = ((1-cond_mask)*x_t).unsqueeze(1) #(B,1,K,L)
# diff_input_tminus1 = ((1-cond_mask)*x_t_minus1).unsqueeze(1) #(B,1,K,L)
# #ufopri.test_for_x0_consistency(t,t_minus1,diff_input_t,diff_input_tminus1,observed_data,side_info,itp_info,cond_mask,observed_mask)
# ufopri.test_for_all(t,t_minus1,diff_input_t,side_info,itp_info,cond_mask,observed_mask,x_t,x_t_minus1)
ufopri.list1 = [99, 77, 48, 35, 34, 28, 7]

trainer = pl.Trainer(
    #accelerator="auto",
    devices = [0],
)

trainer.test(model=ufopri,dataloaders=dm.test_dataloader())