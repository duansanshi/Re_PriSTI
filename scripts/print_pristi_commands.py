#!/usr/bin/env python
import argparse

S2_ABLATIONS = [
    ("s2_default", ["--alpha_kd", "1.0", "--alpha_gt", "0.05", "--is_initialized"]),
    ("s2_no_warmup", ["--alpha_kd", "1.0", "--alpha_gt", "0.05", "--no-is_initialized"]),
    ("s2_kd_only", ["--alpha_kd", "1.0", "--alpha_gt", "0.0", "--is_initialized"]),
    ("s2_gt_only", ["--alpha_kd", "0.0", "--alpha_gt", "1.0", "--is_initialized"]),
    ("s2_equal", ["--alpha_kd", "1.0", "--alpha_gt", "1.0", "--is_initialized"]),
    ("s2_gt_dominant", ["--alpha_kd", "0.05", "--alpha_gt", "1.0", "--is_initialized"]),
]

HUBER_Q = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIXUP = [1.0, 0.7, 0.5, 0.3, 0.0]
S1_PATH_LENGTHS = [1, 4, 7, 10, 15, 20]
S1_NSAMPLES = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def shell_join(parts):
    return " ".join(str(p) for p in parts)


def emit_s2_ablation(dataset, device):
    for name, args in S2_ABLATIONS:
        cmd = ["python", "scripts/run_pristi_s2.py", "--dataset", dataset, "--device", device, "--fit", "--output_dir", f"runs/reproduce/{name}_{dataset}"] + args
        print(shell_join(cmd))


def emit_huber_q(dataset, device):
    for q in HUBER_Q:
        cmd = ["python", "scripts/run_pristi_s2.py", "--dataset", dataset, "--device", device, "--fit", "--huber_q", q, "--output_dir", f"runs/reproduce/huber_q_{q}_{dataset}"]
        print(shell_join(cmd))


def emit_mixup(dataset, device):
    for ratio in MIXUP:
        cmd = ["python", "scripts/run_pristi_s2.py", "--dataset", dataset, "--device", device, "--fit", "--data_type", "hybrid", "--ddpm_ratio", ratio, "--output_dir", f"runs/reproduce/mixup_{ratio}_{dataset}"]
        print(shell_join(cmd))


def emit_s1_path_length(dataset, device):
    for length in S1_PATH_LENGTHS:
        cmd = ["python", "scripts/run_pristi_s1.py", "--dataset", dataset, "--device", device, "--uniform_path_length", length, "--output_dir", f"runs/reproduce/s1_pathlen_{length}_{dataset}"]
        print(shell_join(cmd))


def emit_s1_nsample(dataset, device):
    for n in S1_NSAMPLES:
        cmd = ["python", "scripts/run_pristi_s1.py", "--dataset", dataset, "--device", device, "--nsample", n, "--output_dir", f"runs/reproduce/s1_nsample_{n}_{dataset}"]
        print(shell_join(cmd))


def emit_s1_ablation(dataset, device):
    for mode in ["snr", "uniform"]:
        cmd = ["python", "scripts/run_pristi_s1.py", "--dataset", dataset, "--device", device, "--noise_mode", mode, "--output_dir", f"runs/reproduce/s1_noise_{mode}_{dataset}"]
        print(shell_join(cmd))


def main():
    parser = argparse.ArgumentParser(description="Print reproducibility commands without executing them")
    parser.add_argument("--experiment", choices=["s2_ablation", "huber_q", "mixup", "s1_path_length", "s1_nsample", "s1_ablation"], required=True)
    parser.add_argument("--dataset", choices=["aqi", "pems04", "pems08"], default="aqi")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    dispatch = {
        "s2_ablation": emit_s2_ablation,
        "huber_q": emit_huber_q,
        "mixup": emit_mixup,
        "s1_path_length": emit_s1_path_length,
        "s1_nsample": emit_s1_nsample,
        "s1_ablation": emit_s1_ablation,
    }
    dispatch[args.experiment](args.dataset, args.device)


if __name__ == "__main__":
    main()
