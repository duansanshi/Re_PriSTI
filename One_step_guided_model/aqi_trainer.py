from aqi_datamodule import AqiDataModule
from aqi_lightningmodule import AqiLightningModule
from aqi_student_lightningmodule import AqiStudentLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch
import random

# device_num = random.randint(0,4)
device_num  = 1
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


seed = 42
print(f"Running with seed: {seed}")
config["seed"] = seed
seed_everything(seed)


epoch_num = 200


checkpoint_path = "/home/duanlei/AccPriSTI/checkpoints_aqi/All_sample-epoch=49-val_loss=0.1448.ckpt"
aqistudent = AqiStudentLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)
guide_model = aqistudent.student

path = "/home/duanlei/data/AccPriSTI/lightning_logs/version_277/checkpoints/epoch=199-step=65800.ckpt"
#aqi_model = AqiLightningModule(guide_model,config=config,device=args.device,target_dim=36,seq_len=36)
aqi_model = AqiLightningModule.load_from_checkpoint(checkpoint_path=path,guide_model=guide_model,config=config,device=args.device,target_dim=36,seq_len=36)

dm = AqiDataModule()
# 定义 EarlyStopping
# early_stopping = EarlyStopping(
#     monitor='val_loss',
#     min_delta=0,
#     patience=10,
#     verbose=True,
#     mode='min'
# )
# # 定义 ModelCheckpoint，不指定 dirpath，依赖 Trainer 的 default_root_dir
# checkpoint_callback = ModelCheckpoint(
#     monitor='val_loss',                  # 监控验证集损失
#     dirpath='checkpoints_study_of_alpha/', # 保存路径
#     filename='{alpha_gt:.4f}-{alpha_kd:.4f}-{lr:.4f}-{epoch:02d}-{val_loss:.4f}',  # 文件名格式
#     save_top_k=3,                        # 保存最佳的3个模型
#     mode='min',                          # 目标是最小化 val_loss
#     verbose=True                         # 打印保存信息
# )
trainer = pl.Trainer(
        #accelerator="auto",
        devices = [device_num],
        max_epochs = epoch_num,
        #callbacks=[checkpoint_callback],
        #val_check_interval=5,
        check_val_every_n_epoch = 5,
    )
# trainer = pl.Trainer(
#     strategy="ddp",
#     devices = 4
# )
#trainer.fit(model=aqi_model,train_dataloaders=dm.train_dataloader(),val_dataloaders=dm.val_dataloader())
trainer.test(model=aqi_model,dataloaders=dm.test_dataloader())
#trainer.validate(model=ufopri,dataloaders=dm.test_dataloader())


