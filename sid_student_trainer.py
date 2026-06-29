from UfoPri_Datamodule import UfoPriDataModule
from sid_student_lightningmodule import SidStudentLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
from aqi_student_lightningmodule import AqiStudentLightningModule


device_num = 1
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

epoch_num = 1

checkpoint_path = "/home/duanlei/121/AccPriSTI/experiments/parameter_study/aqi_pristi/7vs3/last.ckpt"

model = AqiStudentLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36,alpha_gt=1.0,alpha_kd=1.0,map_location=f"cuda:{device_num}")

checkpoint_path = "/home/duanlei/data/AccPriSTI/lightning_logs/version_54/checkpoints/epoch=399-step=131600.ckpt"
#student = SidStudentLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)
student =  SidStudentLightningModule(config=config,device=args.device,target_dim=36,seq_len=36,student=model.student)



dm = UfoPriDataModule()

trainer = pl.Trainer(
        #accelerator="auto",
        devices = [device_num],
        max_epochs = epoch_num,
        #val_check_interval=5,
    )
# trainer = pl.Trainer(
#     strategy="ddp",
#     devices = 4
# )
trainer.fit(model=student,train_dataloaders=dm.train_dataloader())
trainer.test(model=student,dataloaders=dm.test_dataloader())
#trainer.validate(model=ufopri,dataloaders=dm.test_dataloader())
print("epoch_num:",epoch_num)

