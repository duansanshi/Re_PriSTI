#from UfoPri_Datamodule import UfoPriDataModule
from aqi_student_datamodule_copy import UfoPriDataModule
from aqi_student_lightningmodule_copy import AqiStudentLightningModule1

import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch
import random

# device_num = random.randint(0,4)
device_num  = 0
xx  = 5
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)



args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42


seed = 42
print(f"Running with seed: {seed}")
config["seed"] = seed
seed_everything(seed)



alpha_1 = 1.0
alpha_2 = 0.05
is_initialized = True
train_flag = True
lr =  5e-4
epoch_num = 30
ddpm_ratio = 0.0
print("alpha_1:",alpha_1)
print("alpha_2",alpha_2)
print("epoch_num:",epoch_num)
print("lr:",lr)




if train_flag:
    
    student = AqiStudentLightningModule1(config=config,device=f'cuda:{device_num}',target_dim=36,seq_len=36,alpha_1=alpha_1,alpha_2=alpha_2,is_initialized=is_initialized)
else:
    checkpoint_path = "/home/duanlei/121/AccPriSTI/experiments/parameter_study/aqi_pristi/7vs3/last.ckpt"
    student = AqiStudentLightningModule1.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36,alpha_gt=alpha_gt,alpha_kd=alpha_kd)

dm = UfoPriDataModule()
# 定义 EarlyStopping
early_stopping = EarlyStopping(
    monitor='val_loss',
    min_delta=0,
    patience=10,
    verbose=True,
    mode='min'
)
# 定义 ModelCheckpoint，不指定 dirpath，依赖 Trainer 的 default_root_dir
checkpoint_callback = ModelCheckpoint(
    monitor='val_loss',                  # 监控验证集损失
    dirpath=f'./experiments/parameter_study/aqi_pristi/7vs3', # 保存路径
    filename='aqi-{alpha_gt:.4f}-{alpha_kd:.4f}-{lr:.4f}-{epoch:02d}-{val_loss:.4f}',  # 文件名格式
    save_top_k=1,                        # 保存最佳的2个模型
    save_last=True,
    mode='min',                          # 目标是最小化 val_loss
    verbose=True                         # 打印保存信息
)
trainer = pl.Trainer(
     
        devices = [device_num],
        max_steps = 329*300,
        max_epochs= -1,
        #max_epochs = epoch_num,
        #callbacks=[checkpoint_callback],
        #val_check_interval=5,
        check_val_every_n_epoch = 1,
    )
# trainer = pl.Trainer(
#     strategy="ddp",
#     devices = 4
# )
if train_flag:
    trainer.fit(model=student,train_dataloaders=dm.train_dataloader(),val_dataloaders=dm.val_dataloader())
trainer.test(model=student,dataloaders=dm.test_dataloader())                                            
#trainer.validate(model=ufopri,dataloaders=dm.test_dataloader())
print("alpha_gt:",alpha_gt)
print("alpha_kd",alpha_kd)
print("epoch_num:",epoch_num)
print("lr:",lr)
print("hybrid_ratio:",ddpm_ratio)