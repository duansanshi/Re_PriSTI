#!/usr/bin/env python
import argparse
import datetime
import json
import random
from pathlib import Path


DATASETS = {
    "aqi": {
        "config": "base.yaml",
        "adj_file": "AQI36",
        "target_strategy": "hybrid",
        "teacher_ckpt": "save/aqi36/model.pth",
        "module": "aqi_student_lightningmodule",
        "class": "AqiStudentLightningModule",
        "dataset_module": "dataset_aqi36",
        "target_dim": 36,
        "seq_len": 36,
        "num_samples": 4277,
        "lr": 5e-4,
        "max_steps": 276360,
        "huber_q": 0.6,
        "ddpm_pattern": "sample_easyKD/sample_{}.pt",
        "cm_pattern": "sample_saved/sample_{}.pt",
    },
    "pems04": {
        "config": "traffic.yaml",
        "adj_file": "pems-04",
        "target_strategy": "hybrid",
        "missing_pattern": "point",
        "teacher_ckpt": "save/PEMS04_point_20241108_205556/model.pth",
        "module": "pems04_student_lightningmodule",
        "class": "Pems04StudentLightningModule",
        "dataset_module": "dataset_pems04",
        "target_dim": 307,
        "seq_len": 24,
        "num_samples": 742,
        "lr": 1e-4,
        "max_steps": 148400,
        "huber_q": 0.75,
        "ddpm_pattern": "sample_pems04_ddpm_pristi/0/sample_{}.pt",
        "cm_pattern": "sample_pems04_consistency_pristi/sample_{}.pt",
    },
    "pems08": {
        "config": "traffic.yaml",
        "adj_file": "pems-08",
        "target_strategy": "hybrid",
        "missing_pattern": "point",
        "teacher_ckpt": "save/PEMS08_point_20241108_205725/model.pth",
        "module": "pems08_student_lightningmodule",
        "class": "Pems08StudentLightningModule",
        "dataset_module": "dataset_pems08",
        "target_dim": 170,
        "seq_len": 24,
        "num_samples": 780,
        "lr": 1e-4,
        "max_steps": 156000,
        "huber_q": 0.75,
        "ddpm_pattern": "sample_pems08_ddpm_pristi/0/sample_{}.pt",
        "cm_pattern": "sample_pems08_consistency_pristi/sample_{}.pt",
    },
}


class TeacherSampleDataset:
    def __init__(self, num_samples, data_type, ddpm_ratio, ddpm_pattern, cm_pattern, seed=42):
        self.paths = []
        rng = random.Random(seed)
        for i in range(num_samples):
            if data_type == "ddpm":
                pattern = ddpm_pattern
            elif data_type == "ddim":
                pattern = cm_pattern
            elif data_type == "hybrid":
                pattern = ddpm_pattern if rng.random() < ddpm_ratio else cm_pattern
            else:
                raise ValueError(f"unknown data_type: {data_type}")
            self.paths.append(pattern.format(i))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        if not Path(path).is_file():
            raise FileNotFoundError(f"teacher sample not found: {path}")
        import torch
        data = torch.load(path, map_location="cpu", weights_only=True)
        return {
            "observed_data": data["observed_data"],
            "observed_mask": data["observed_mask"],
            "observed_tp": data["observed_tp"],
            "cond_mask": data["cond_mask"],
            "coeffs": data["coeffs"],
            "teacher_sample": data["teacher_sample"],
        }


def import_attr(module_name, attr):
    module = __import__(module_name, fromlist=[attr])
    return getattr(module, attr)


def override_config(config, args):
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["train"]["lr"] = args.lr
    if args.num_steps is not None:
        config["diffusion"]["num_steps"] = args.num_steps
    if args.beta_start is not None:
        config["diffusion"]["beta_start"] = args.beta_start
    if args.beta_end is not None:
        config["diffusion"]["beta_end"] = args.beta_end


def trainer_for_device(device, max_steps, max_epochs, callbacks):
    import pytorch_lightning as pl
    kwargs = {"callbacks": callbacks}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
        kwargs["max_epochs"] = -1
    elif max_epochs is not None:
        kwargs["max_epochs"] = max_epochs
    if device.startswith("cuda"):
        idx = int(device.split(":", 1)[1]) if ":" in device else 0
        return pl.Trainer(accelerator="gpu", devices=[idx], **kwargs)
    return pl.Trainer(accelerator="cpu", devices=1, **kwargs)


def main(args):
    import numpy as np
    import torch
    import yaml
    from pytorch_lightning import seed_everything
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    spec = DATASETS[args.dataset]
    seed_everything(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with (Path("config") / (args.config or spec["config"])).open("r") as f:
        config = yaml.safe_load(f)
    override_config(config, args)
    config["model"]["is_unconditional"] = False
    config["model"]["target_strategy"] = args.targetstrategy or spec["target_strategy"]
    config["diffusion"]["adj_file"] = spec["adj_file"]
    config["seed"] = args.seed

    get_dataloader = import_attr(spec["dataset_module"], "get_dataloader")
    test_kwargs = dict(
        batch_size=config["train"]["batch_size"],
        device=args.device,
        val_len=args.val_len,
        is_interpolate=True,
        num_workers=args.num_workers,
        target_strategy=config["model"]["target_strategy"],
    )
    if args.dataset == "aqi":
        test_kwargs["mask_sensor"] = config["model"].get("mask_sensor", [])
    else:
        test_kwargs["missing_pattern"] = args.missing_pattern or spec["missing_pattern"]
    _, valid_loader, test_loader, _, _ = get_dataloader(**test_kwargs)

    ddpm_pattern = args.ddpm_pattern or spec["ddpm_pattern"]
    cm_pattern = args.cm_pattern or spec["cm_pattern"]
    num_samples = args.num_samples or spec["num_samples"]
    train_dataset = TeacherSampleDataset(
        num_samples=num_samples,
        data_type=args.data_type,
        ddpm_ratio=args.ddpm_ratio,
        ddpm_pattern=ddpm_pattern,
        cm_pattern=cm_pattern,
        seed=args.seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=args.num_workers)

    module_cls = import_attr(spec["module"], spec["class"])
    teacher_ckpt = args.teacher_ckpt or spec["teacher_ckpt"]
    if not Path(teacher_ckpt).is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {teacher_ckpt}; pass --teacher_ckpt")

    common_kwargs = dict(
        config=config,
        device=args.device,
        target_dim=spec["target_dim"],
        seq_len=spec["seq_len"],
        alpha_gt=args.alpha_gt,
        alpha_kd=args.alpha_kd,
        teacher_ckpt=teacher_ckpt,
        init_ckpt=args.init_ckpt,
        huber_q=args.huber_q if args.huber_q is not None else spec["huber_q"],
        lr=args.lr if args.lr is not None else spec["lr"],
    )
    if args.dataset == "aqi":
        common_kwargs["is_initialized"] = args.is_initialized
        common_kwargs["epoch"] = args.epochs or 100
    else:
        common_kwargs["is_init"] = args.is_initialized

    if args.checkpoint and not args.fit:
        model = module_cls.load_from_checkpoint(args.checkpoint, **common_kwargs)
    else:
        model = module_cls(**common_kwargs)

    output_dir = Path(args.output_dir or f"runs/reproduce/s2_{args.dataset}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=str(output_dir / "checkpoints"),
        filename=f"{args.dataset}" + "-{epoch:02d}-{val_loss:.4f}",
        save_top_k=1,
        save_last=True,
        mode="min",
    )
    trainer = trainer_for_device(args.device, args.max_steps, args.epochs, [checkpoint_callback])
    if args.fit:
        trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
    trainer.test(model=model, dataloaders=test_loader)

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "alpha_kd": args.alpha_kd,
        "alpha_gt": args.alpha_gt,
        "is_initialized": args.is_initialized,
        "huber_q": common_kwargs["huber_q"],
        "lr": common_kwargs["lr"],
        "data_type": args.data_type,
        "ddpm_ratio": args.ddpm_ratio,
        "num_samples": num_samples,
        "teacher_ckpt": teacher_ckpt,
        "checkpoint": args.checkpoint,
        "mae": getattr(model, "MAE", None),
        "mse": getattr(model, "MSE", None),
        "config": config,
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: result[k] for k in ["dataset", "alpha_kd", "alpha_gt", "huber_q", "mae", "mse"]}, indent=2))
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified PriSTI TurboDTI Stage 2 runner")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--init_ckpt", default=None)
    parser.add_argument("--checkpoint", default=None, help="Student checkpoint for test-only mode")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targetstrategy", default=None)
    parser.add_argument("--missing_pattern", choices=["point", "block"], default=None)
    parser.add_argument("--val_len", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--is_initialized", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--alpha_kd", type=float, default=1.0)
    parser.add_argument("--alpha_gt", type=float, default=0.05)
    parser.add_argument("--huber_q", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--data_type", choices=["ddpm", "ddim", "hybrid"], default="ddpm")
    parser.add_argument("--ddpm_ratio", type=float, default=1.0)
    parser.add_argument("--ddpm_pattern", default=None)
    parser.add_argument("--cm_pattern", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--beta_start", type=float, default=None)
    parser.add_argument("--beta_end", type=float, default=None)
    main(parser.parse_args())
