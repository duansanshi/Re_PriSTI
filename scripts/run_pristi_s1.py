#!/usr/bin/env python
import argparse
import datetime
import json
from pathlib import Path


DATASETS = {
    "aqi": {
        "config": "base.yaml",
        "adj_file": "AQI36",
        "target_strategy": "hybrid",
        "checkpoint": "save/aqi36/model.pth",
        "path": [99, 85, 81, 41, 40, 25, 10],
        "dataset_module": "dataset_aqi36",
        "module": "UfoPri_LightningModule_x0_skip_test",
        "target_dim": 36,
        "seq_len": 36,
    },
    "pems04": {
        "config": "traffic.yaml",
        "adj_file": "pems-04",
        "target_strategy": "hybrid",
        "missing_pattern": "point",
        "checkpoint": "save/PEMS04_point_20241108_205556/model.pth",
        "path": [49, 42, 41, 10],
        "dataset_module": "dataset_pems04",
        "module": "UfoPri_LightningModule_Pems04",
        "target_dim": 307,
        "seq_len": 24,
    },
    "pems08": {
        "config": "traffic.yaml",
        "adj_file": "pems-08",
        "target_strategy": "hybrid",
        "missing_pattern": "point",
        "checkpoint": "save/PEMS08_point_20241108_205725/model.pth",
        "path": [49, 42, 41, 10],
        "dataset_module": "dataset_pems08",
        "module": "UfoPri_LightningModule_Pems08",
        "target_dim": 170,
        "seq_len": 24,
    },
}


def import_attr(module_name, attr):
    module = __import__(module_name, fromlist=[attr])
    return getattr(module, attr)


def parse_path(value):
    if value is None:
        return None
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def uniform_descending_list(length, max_step):
    if length <= 1:
        return [max_step]
    return [round(x) for x in reversed([i * (max_step / (length - 1)) for i in range(length)])]


def override_config(config, args):
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.num_steps is not None:
        config["diffusion"]["num_steps"] = args.num_steps
    if args.beta_start is not None:
        config["diffusion"]["beta_start"] = args.beta_start
    if args.beta_end is not None:
        config["diffusion"]["beta_end"] = args.beta_end


def trainer_for_device(device):
    import pytorch_lightning as pl
    if device.startswith("cuda"):
        idx = int(device.split(":", 1)[1]) if ":" in device else 0
        return pl.Trainer(accelerator="gpu", devices=[idx])
    return pl.Trainer(accelerator="cpu", devices=1)


def main(args):
    import numpy as np
    import torch
    import yaml
    from pytorch_lightning import seed_everything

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

    path = parse_path(args.path)
    if path is None and args.uniform_path_length is not None:
        path = uniform_descending_list(args.uniform_path_length, config["diffusion"]["num_steps"] - 1)
    if path is None:
        path = spec["path"]

    get_dataloader = import_attr(spec["dataset_module"], "get_dataloader")
    dataloader_kwargs = dict(
        batch_size=config["train"]["batch_size"],
        device=args.device,
        val_len=args.val_len,
        is_interpolate=config["model"].get("use_guide", True),
        num_workers=args.num_workers,
        target_strategy=config["model"]["target_strategy"],
    )
    if args.dataset == "aqi":
        dataloader_kwargs["mask_sensor"] = config["model"].get("mask_sensor", [])
    else:
        dataloader_kwargs["missing_pattern"] = args.missing_pattern or spec["missing_pattern"]
    _, _, test_loader, _, _ = get_dataloader(**dataloader_kwargs)

    module_cls = import_attr(spec["module"], "UfoPriLightningModule")
    checkpoint = args.teacher_ckpt or spec["checkpoint"]
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {checkpoint}; pass --teacher_ckpt")
    model = module_cls(
        config=config,
        device=args.device,
        target_dim=spec["target_dim"],
        seq_len=spec["seq_len"],
        teacher_ckpt=checkpoint,
    )
    model.list1 = path
    model.n_samples = args.nsample
    model.noise_mode = args.noise_mode

    trainer = trainer_for_device(args.device)
    trainer.test(model=model, dataloaders=test_loader)

    output_dir = Path(args.output_dir or f"runs/reproduce/s1_{args.dataset}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "path": path,
        "nsample": args.nsample,
        "noise_mode": args.noise_mode,
        "teacher_ckpt": checkpoint,
        "mae": getattr(model, "MAE", None),
        "mse": getattr(model, "MSE", None),
        "config": config,
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: result[k] for k in ["dataset", "path", "nsample", "mae", "mse"]}, indent=2))
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified PriSTI TurboDTI Stage 1 runner")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targetstrategy", default=None)
    parser.add_argument("--missing_pattern", choices=["point", "block"], default=None)
    parser.add_argument("--val_len", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--path", default=None, help="Comma-separated sampling path, e.g. 99,85,81,41,40,25,10")
    parser.add_argument("--uniform_path_length", type=int, default=None)
    parser.add_argument("--nsample", type=int, default=10)
    parser.add_argument("--noise_mode", choices=["snr", "uniform"], default="snr")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--beta_start", type=float, default=None)
    parser.add_argument("--beta_end", type=float, default=None)
    main(parser.parse_args())
