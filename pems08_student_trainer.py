#from UfoPri_Datamodule_Pems08 import UfoPriDataModule
from pems08_student_datamodule import UfoPriDataModule
from pems08_student_lightningmodule import Pems08StudentLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch
import random

# device_num = random.randint(0,4)
device_num = 1
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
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
config["diffusion"]["adj_file"] = 'pems-08'
config["seed"] = 42


seed = 42
print(f"Running with seed: {seed}")
config["seed"] = seed
seed_everything(seed)


alpha_gt = 0.05
alpha_kd = 1.0
epoch_num = 200
total_samples = 780*1
ddpm_ratio = 1.0
###########################
#check every time
is_init_flag = True
###########################
train_flag = False
print("alpha_gt:",alpha_gt)
print("alpha_kd",alpha_kd)
print("epoch_num:",epoch_num)

if train_flag:
    student = Pems08StudentLightningModule(config=config,device=args.device,target_dim=170,seq_len=24,alpha_gt=alpha_gt,alpha_kd=alpha_kd,is_init=is_init_flag)
else:
    checkpoint_path = "/home/duanlei/121/AccPriSTI/experiments/ablation_study/pems08_pristi/1_780/dominantGT/last-v24.ckpt"
    student = Pems08StudentLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=170,seq_len=24,alpha_gt=alpha_gt,alpha_kd=alpha_kd)


dm = UfoPriDataModule(batch_size=16,device=f'cuda:{device_num}',num_workers=16,data_type="hybrid",ddpm_ratio=ddpm_ratio,num_samples=total_samples)
# dm = UfoPriDataModule(num_samples=total_samples)
#dm = UfoPriDataModule()

checkpoint_callback = ModelCheckpoint(
    monitor='val_loss',                  # 监控验证集损失
    dirpath=f'./experiments/ablation_study/pems08_pristi/1_780/dominantGT', # 保存路径
    filename='pems08-{alpha_gt:.4f}-{alpha_kd:.4f}-{lr:.4f}-{epoch:02d}-{val_loss:.4f}',  # 文件名格式
    save_top_k=1,                        # 保存最佳的2个模型
    save_last=True,
    mode='min',                          # 目标是最小化 val_loss
    verbose=True                         # 打印保存信息
)

trainer = pl.Trainer(
        #accelerator="auto",
        devices = [device_num],
        #max_epochs = epoch_num,
        max_epochs = 200,
        #max_steps = 780*2*100,
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch = 1,
    )
# trainer = pl.Trainer(
#     strategy="ddp",
#     devices = 4
# )
if train_flag:
    trainer.fit(model=student,train_dataloaders=dm.train_dataloader())
trainer.test(model=student,dataloaders=dm.test_dataloader())
#trainer.validate(model=ufopri,dataloaders=dm.test_dataloader())
print("alpha_gt:",alpha_gt)
print("alpha_kd",alpha_kd)
print("epoch_num:",epoch_num)
print("ddpm_ratio:",ddpm_ratio)

