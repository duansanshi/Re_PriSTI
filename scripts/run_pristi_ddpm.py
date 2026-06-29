#!/usr/bin/env python
import argparse
import datetime
import json
import logging
import os
from pathlib import Path


DATASETS = {
    "aqi": {
        "config": "base.yaml",
        "adj_file": "AQI36",
        "target_strategy": "hybrid",
        "checkpoint": "save/aqi36/model.pth",
        "dataset_module": "dataset_aqi36",
        "model_module": "main_model",
        "model_class": "PriSTI_aqi36",
        "folder_prefix": "aqi36",
    },
    "pems04": {
        "config": "traffic.yaml",
        "adj_file": "pems-04",
        "target_strategy": "block",
        "missing_pattern": "point",
        "checkpoint": "save/PEMS04_point_20241108_205556/model.pth",
        "dataset_module": "dataset_pems04",
        "model_module": "main_model",
        "model_class": "PriSTI_Pems04",
        "folder_prefix": "PEMS04",
    },
    "pems08": {
        "config": "traffic.yaml",
        "adj_file": "pems-08",
        "target_strategy": "random",
        "missing_pattern": "point",
        "checkpoint": "save/PEMS08_point_20241108_205725/model.pth",
        "dataset_module": "dataset_pems08",
        "model_module": "main_model",
        "model_class": "PriSTI_Pems08",
        "folder_prefix": "PEMS08",
    },
}


def import_attr(module_name, attr):
    module = __import__(module_name, fromlist=[attr])
    return getattr(module, attr)


def set_seed(seed):
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def override_config(config, args):
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["train"]["lr"] = args.lr
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.num_steps is not None:
        config["diffusion"]["num_steps"] = args.num_steps
    if args.beta_start is not None:
        config["diffusion"]["beta_start"] = args.beta_start
    if args.beta_end is not None:
        config["diffusion"]["beta_end"] = args.beta_end


def main(args):
    import torch
    import yaml
    from utils import evaluate, train

    spec = DATASETS[args.dataset]
    set_seed(args.seed)

    config_path = Path("config") / (args.config or spec["config"])
    with config_path.open("r") as f:
        config = yaml.safe_load(f)
    override_config(config, args)
    config["model"]["is_unconditional"] = args.unconditional
    config["model"]["target_strategy"] = args.targetstrategy or spec["target_strategy"]
    config["diffusion"]["adj_file"] = spec["adj_file"]
    config["seed"] = args.seed

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"runs/reproduce/ddpm_{args.dataset}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    get_dataloader = import_attr(spec["dataset_module"], "get_dataloader")
    model_cls = import_attr(spec["model_module"], spec["model_class"])

    dataloader_kwargs = dict(
        batch_size=config["train"]["batch_size"],
        device=args.device,
        val_len=args.val_len,
        is_interpolate=config["model"]["use_guide"],
        num_workers=args.num_workers,
        target_strategy=config["model"]["target_strategy"],
    )
    if args.dataset == "aqi":
        dataloader_kwargs["mask_sensor"] = config["model"].get("mask_sensor", [])
    else:
        dataloader_kwargs["missing_pattern"] = args.missing_pattern or spec["missing_pattern"]

    train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(**dataloader_kwargs)
    model = model_cls(config, args.device).to(args.device)

    checkpoint = args.checkpoint or spec["checkpoint"]
    if args.train:
        train(model, config["train"], train_loader, valid_loader=valid_loader, foldername=str(output_dir))
    else:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}; pass --checkpoint")
        model.load_state_dict(torch.load(checkpoint, map_location=args.device))

    logging.basicConfig(filename=str(output_dir / "test_model.log"), level=logging.DEBUG)
    evaluate(
        model,
        test_loader,
        nsample=args.nsample,
        scaler=scaler,
        mean_scaler=mean_scaler,
        foldername=str(output_dir),
    )
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified PriSTI DDPM train/test runner")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targetstrategy", default=None)
    parser.add_argument("--missing_pattern", choices=["point", "block"], default=None)
    parser.add_argument("--val_len", type=float, default=0.1)
    parser.add_argument("--nsample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unconditional", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--beta_start", type=float, default=None)
    parser.add_argument("--beta_end", type=float, default=None)
    main(parser.parse_args())
