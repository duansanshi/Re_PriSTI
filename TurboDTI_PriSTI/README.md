# TurboDTI-PriSTI

This directory contains the necessary code for **TurboDTI** (NeurIPS 2026 Submission) with **PriSTI** backbone, organized by Stage 1 and Stage 2.

## Directory Structure

```
TurboDTI_PriSTI/
├── README.md
├── environment.yml                  # Conda environment
│
├── *.py                             # Shared backbone & utilities
│   ├── generate_adj.py              #   Adjacency matrix generation
│   ├── layers.py                    #   Network layers (GCN, attention, etc.)
│   ├── diff_models.py               #   Guide_diff noise predictor (ϵθ)
│   ├── main_model.py                #   Original PriSTI model
│   ├── main_model_UfoPri.py         #   PriSTI variant for TurboDTI
│   ├── main_model_itp.py            #   PriSTI with enhanced interpolation
│   ├── utils.py                     #   Training, evaluation, mask utils
│   ├── robust_estimate.py           #   Robust loss functions
│   └── dataset_*.py                 #   Dataset loaders
│
├── shared/config/
│   └── base.yaml                    #   Model configuration
│
├── s1/                              # Stage 1: Consistency Model Sampling
│   ├── evolutionary_search_new.py   #   ESPO (Evolutionary Path Optimization)
│   ├── UfoPri_LightningModule_x0_skip_test.py  # LEAP + RETREAT + SNR-NI
│   ├── UfoPri_Datamodule.py         #   Data module for Stage 1
│   ├── UfoPri_test.py               #   Stage 1 evaluation script
│   ├── dpm_solver_pytorch.py        #   DPM-Solver++ baseline
│   └── faststi_reference_sampler.py #   FastSTI baseline
│
└── s2/                              # Stage 2: One-pass Distilled Model
    ├── aqi_student_lightningmodule.py  # Teacher-Student KD (hybrid loss)
    ├── aqi_student_datamodule.py       # Mixed-up training data
    └── aqi_student_trainer.py          # Stage 2 training entry point
```

## Paper Mapping

| Paper Section | Stage | Key Files |
|---|---|---|
| Section 1.1, Backbone [6] | Shared | `main_model.py`, `diff_models.py`, `layers.py`, `generate_adj.py` |
| Section 2.1: CM Sampling (LEAP/RETREAT) | S1 | `UfoPri_LightningModule_x0_skip_test.py` |
| Section 2.1: ESPO | S1 | `evolutionary_search_new.py` |
| Section 2.1 / Algorithm 1: SNR-NI | S1 | `UfoPri_LightningModule_x0_skip_test.py` |
| Section 2.2: Knowledge Distillation | S2 | `aqi_student_lightningmodule.py` |
| Section 2.2 / Eq. 6: Mixed-up Training | S2 | `aqi_student_datamodule.py` |
| Section 2.2 / Eq. 7: Hybrid KD Loss | S2 | `aqi_student_lightningmodule.py` |
| Section 2.2 / Eq. 8: Dynamic Huber | S2 | `aqi_student_lightningmodule.py` (also `robust_estimate.py`) |
| Section 2.2 / Eq. A10: One-pass Param. | S2 | `aqi_student_lightningmodule.py` |

## Required Data & Checkpoints

Before running, ensure the following are in place (relative to this directory):

### Data
```
./data/
  pm25/
    SampleData/{pm25_ground.txt, pm25_missing.txt, pm25_latlng.txt}
    pm25_meanstd.pk
```

### Pre-trained PriSTI checkpoint
```
./save/aqi36/model.pth          # Pre-trained PriSTI backbone (teacher)
```

### Stage 2 Training Samples (pre-generated)
```
./sample_easyKD/                # DDPM teacher samples
./sample_saved/                 # Stage 1 CM samples
```

## Usage

All commands should be run from the `TurboDTI_PriSTI/` root directory.

### 1. Train PriSTI Backbone (or use pre-trained)

```bash
python exe_aqi36.py --device 'cuda:0' --num_workers 16
```

### 2. Stage 1: ESPO (Evolutionary Sampling Path Optimization)

```bash
python s1/evolutionary_search_new.py
```

### 3. Stage 1: CMS with SNR-NI Evaluation

```bash
python s1/UfoPri_test.py
```

### 4. Stage 2: Train One-pass Distilled Model

```bash
python s2/aqi_student_trainer.py
```

## Key Equations → Code

| Eq. | Description | Location |
|---|---|---|
| Eq. (3) | LEAP: X̂0(t) = (Xt − √(1−ᾱt)·ϵθ) / √(ᾱt) | `s1/UfoPri_LightningModule_x0_skip_test.py` |
| Eq. (4) | RETREAT: Xt′ = √ᾱt′·X̂0 + √(1−ᾱt′)·ϵ | `s1/UfoPri_LightningModule_x0_skip_test.py` |
| Eq. (5) | SNR(t) = ᾱt/(1−ᾱt) | `s1/evolutionary_search_new.py` |
| Eq. (7) | L = αKD·LH(fϕ, Xtarget) + αGT·LH(fϕ, X) | `s2/aqi_student_lightningmodule.py` |
| Eq. (8) | Dynamic Huber: δt = Quantile(E,q) | `s2/aqi_student_lightningmodule.py` |
| Eq. (A10) | fϕ(XT,T,C) = XT − oϕ(XT,T,C) | `s2/aqi_student_lightningmodule.py` |
