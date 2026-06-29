#!/usr/bin/env python
import argparse
import csv
import json
from pathlib import Path

DEFAULTS = {
    "csdi": {
        "aqi": {"ddpm_steps": 50, "ddpm_samples": 100, "s1_path_length": 7, "s1_samples": 10},
        "pems04": {"ddpm_steps": 50, "ddpm_samples": 100, "s1_path_length": 7, "s1_samples": 10},
        "pems08": {"ddpm_steps": 50, "ddpm_samples": 100, "s1_path_length": 7, "s1_samples": 10},
    },
    "pristi": {
        "aqi": {"ddpm_steps": 100, "ddpm_samples": 100, "s1_path_length": 7, "s1_samples": 10},
        "pems04": {"ddpm_steps": 50, "ddpm_samples": 100, "s1_path_length": 4, "s1_samples": 10},
        "pems08": {"ddpm_steps": 50, "ddpm_samples": 100, "s1_path_length": 4, "s1_samples": 10},
    },
    "score_cdm": {
        "aqi": {"ddpm_steps": 100, "ddpm_samples": 20, "s1_path_length": 7, "s1_samples": 5},
        "pems04": {"ddpm_steps": 50, "ddpm_samples": 20, "s1_path_length": 4, "s1_samples": 5},
        "pems08": {"ddpm_steps": 50, "ddpm_samples": 20, "s1_path_length": 4, "s1_samples": 5},
    },
}


def rows(backbones, datasets):
    out = []
    for backbone in backbones:
        for dataset in datasets:
            cfg = DEFAULTS[backbone][dataset]
            out.extend([
                {
                    "backbone": backbone,
                    "dataset": dataset,
                    "method": "DDPM",
                    "steps": cfg["ddpm_steps"],
                    "samples": cfg["ddpm_samples"],
                    "nfe": cfg["ddpm_steps"] * cfg["ddpm_samples"],
                },
                {
                    "backbone": backbone,
                    "dataset": dataset,
                    "method": "TurboDTI-S1",
                    "steps": cfg["s1_path_length"],
                    "samples": cfg["s1_samples"],
                    "nfe": cfg["s1_path_length"] * cfg["s1_samples"],
                },
                {
                    "backbone": backbone,
                    "dataset": dataset,
                    "method": "TurboDTI-S2",
                    "steps": 1,
                    "samples": 1,
                    "nfe": 1,
                },
            ])
    return out


def print_markdown(items):
    print("| Backbone | Dataset | Method | Steps | Samples | NFE |")
    print("|---|---|---|---:|---:|---:|")
    for r in items:
        print(f"| {r['backbone']} | {r['dataset']} | {r['method']} | {r['steps']} | {r['samples']} | {r['nfe']} |")


def main():
    parser = argparse.ArgumentParser(description="Generate NFE table from TurboDTI paper settings")
    parser.add_argument("--backbone", action="append", choices=DEFAULTS.keys(), help="Repeatable. Default: all")
    parser.add_argument("--dataset", action="append", choices=["aqi", "pems04", "pems08"], help="Repeatable. Default: all")
    parser.add_argument("--format", choices=["markdown", "json", "csv"], default="markdown")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    backbones = args.backbone or list(DEFAULTS.keys())
    datasets = args.dataset or ["aqi", "pems04", "pems08"]
    items = rows(backbones, datasets)

    if args.format == "json":
        text = json.dumps(items, indent=2)
    elif args.format == "csv":
        if args.output is None:
            raise SystemExit("--output is required for csv")
        with Path(args.output).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["backbone", "dataset", "method", "steps", "samples", "nfe"])
            writer.writeheader()
            writer.writerows(items)
        print(f"wrote {args.output}")
        return
    else:
        if args.output:
            lines = ["| Backbone | Dataset | Method | Steps | Samples | NFE |", "|---|---|---|---:|---:|---:|"]
            lines.extend(f"| {r['backbone']} | {r['dataset']} | {r['method']} | {r['steps']} | {r['samples']} | {r['nfe']} |" for r in items)
            text = "\n".join(lines)
        else:
            print_markdown(items)
            return

    if args.output:
        Path(args.output).write_text(text + "\n")
        print(f"wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
