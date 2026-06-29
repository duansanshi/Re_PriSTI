from predictor_datamodule_copy import PredictorDataModule
from predictor_lightning_module_copy import PredictorLightningModule 
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 2
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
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
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42

#seed_everything(24)
seed_everything(42)
#seed_everything(35)
#seed_everything(70)

If_Check_Point = True
if If_Check_Point:
    checkpoint_path = "/home/duanlei/data/AccPriSTI/lightning_logs/version_18/checkpoints/model-epoch=41-val_loss=0.05.ckpt"
    predictor = PredictorLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)
else:
    predictor = PredictorLightningModule(config=config,device=args.device,target_dim=36,seq_len=36)

predictor.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
# ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/Hybrid_MAE_9.09/model.pth"))
#ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/x0-predictor-aqi/model.pth"))
#ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/pm25_outsample_20240925_142238/model.pth"))


dm = PredictorDataModule()
#ufopri.showcoeff()

# 配置检查点回调
checkpoint_callback = ModelCheckpoint(
    #dirpath="/home/duanlei/data/AccPriSTI/checkpoints",
    filename="model-{epoch:02d}-{val_loss:.2f}",
    monitor="val_loss",  # 监控验证集损失
    save_top_k=1,  # 保存所有检查点
    mode="min",
    verbose=True
)
###########################################################################################

predictor.list1 = [99, 77, 48, 35, 34, 28, 7] #8.90/8.819
#predictor.list1 = [99, 85, 81, 41, 40, 25, 10]

trainer = pl.Trainer(
        #accelerator="auto",
        max_epochs=50,  # 例如，训练50个epoch
        devices = [device_num],
        check_val_every_n_epoch=1,
        callbacks=[checkpoint_callback]
    )                     

if If_Check_Point:
    trainer.test(model=predictor,dataloaders=dm) 
else:
    trainer.fit(model=predictor,train_dataloaders=dm)
#trainer.validate(model=predictor,dataloaders=dm)
