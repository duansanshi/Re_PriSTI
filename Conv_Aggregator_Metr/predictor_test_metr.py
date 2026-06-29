from predictor_datamodule_metr import PredictorDataModule
from predictor_lightning_module_metr import PredictorLightningModule 
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 2
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=100)


args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'metr-la'
config["seed"] = 42

#seed_everything(24)
#seed_everything(42)
seed_everything(35)
#seed_everything(70)

If_Check_Point = True
if If_Check_Point:
    checkpoint_path = "/home/duanlei/data/AccPriSTI/lightning_logs/version_18/checkpoints/epoch=15-step=95872.ckpt"
    predictor = PredictorLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=207,seq_len=24)
else:
    predictor = PredictorLightningModule(config=config,device=args.device,target_dim=207,seq_len=24)

predictor.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/metr_la/model.pth"))
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/Hybrid_MAE_9.09/model.pth"))
#ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/x0-predictor-aqi/model.pth"))
#ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240925_142238/model.pth"))


dm = PredictorDataModule()
#ufopri.showcoeff()

# 配置检查点回调
# checkpoint_callback = ModelCheckpoint(
#     dirpath="/path/to/checkpoints/",
#     filename="model-{epoch:02d}-{val_loss:.2f}",
#     monitor="val_loss",  # 监控验证集损失
#     save_top_k=-1,  # 保存所有检查点
#     mode="min",
# )
###########################################################################################

predictor.list1 = [49, 42, 41, 10]


trainer = pl.Trainer(
        #accelerator="auto",
        devices = [device_num],
        check_val_every_n_epoch=1
    )                     

#trainer.fit(model=predictor,train_dataloaders=dm.train_dataloader())
trainer.test(model=predictor,dataloaders=dm.test_dataloader()) 
#trainer.validate(model=predictor,dataloaders=dm.val_dataloader())
