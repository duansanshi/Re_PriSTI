# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements **TurboDTI** (NeurIPS 2026 Submission): a two-stage acceleration framework for diffusion-based time series imputation (DTI). It uses **PriSTI** (ICDE 2023) as one of three backbone DTI models.

- **PriSTI** is a conditional diffusion framework for spatiotemporal imputation that leverages interpolated observations and geographic adjacency matrices as enhanced conditional information C.
- **TurboDTI Stage 1** (training-free): reduces denoising steps from ~100 to ≤10 via Consistency Model (CM) sampling with LEAP-and-RETREAT, optimized by ESPO and SNR-NI.
- **TurboDTI Stage 2** (time-of-test): compresses ensemble inference into single-step, single-sample via knowledge distillation (KD) with parameter warm-up and hybrid KD loss.

Paper file: `NeurIPS_2026_Submission_v3.pdf`

## Environment

```bash
conda env create -f environment.yml
conda activate mypogevon
```

Key dependencies: PyTorch 2.3.1 (CUDA 11.8), torchcde, torch-geometric, torch-scatter, torch-sparse, pytorch-lightning 2.3.3, DEAP.

---

## Paper-to-Code Mapping

### Part A: PriSTI Backbone — the original DTI model (Teacher ϵθ)

Corresponds to PriSTI described in paper Section 1.1 and cited as [6]. This is the pre-trained DDPM model used as teacher in both stages.

| Paper Concept | Code File(s) | Key Classes/Functions |
|---|---|---|
| **Overall PriSTI framework** (Eq. 1, conditional diffusion) | `main_model.py` | `PriSTI` (base class), `PriSTI_aqi36`, `PriSTI_MetrLA`, `PriSTI_PemsBAY`, `PriSTI_Pems04`, `PriSTI_Pems08`, `PriSTI_Weather`, `PriSTI_ETTm2`, `PriSTI_ExchangeRate` |
| **Noise predictor ϵθ** — the denoising network that receives (Xt, t, C) | `diff_models.py` | `Guide_diff` — predicts x0 (or noise ϵ); contains `GuidanceConstruct` for interpolation-based conditional info; contains `NoiseProject` residual layers |
| **Diffusion step embedding** (sinusoidal + MLP, used in Section 2.1 LEAP) | `layers.py` | `DiffusionEmbedding` — sinusoidal positional encoding for timesteps, supports continuous interpolation (`_lerp_embedding`) |
| **Temporal attention** (cross-attention over time dimension) | `layers.py` | `TemporalLearning` — uses `TransformerEncoderLayer_QKV` for cross-attention between interpolated features and noisy data |
| **Spatial attention + GCN** (spatial dependencies over sensor nodes) | `layers.py` | `SpatialLearning` → `SpaDependLearning` — combines `AdaptiveGCN` (local graph conv) + `Attn_spa` (global projected attention) |
| **Projected spatial attention** (key/value dimension reduction to k=16) | `layers.py` | `Attn_spa` — projects K,V to smaller dimension before attention computation |
| **Guidance construction** (interpolation feature extraction) | `layers.py` | `GuidanceConstruct` — GCN + spatial attention + temporal attention over interpolated coefficients |
| **Adaptive Graph Convolution** (learnable adjacency) | `layers.py` | `AdaptiveGCN` — supports `is_adp` mode with learnable `nodevec1`, `nodevec2` producing adaptive adjacency |
| **Adjacency matrix G** (sensor topology / geographic info) | `generate_adj.py` | `get_adj_AQI36()` (geographic), `get_similarity_metrla()`, `get_similarity_pemsbay()`, `get_similarity_pems04()`, `get_similarity_pems08()`, `generate_sparse_symmetric_matrix()`, `compute_support_gwn()` |
| **PriSTI variant for TurboDTI experiments** | `main_model_UfoPri.py` | Modified PriSTI used in evolutionary search and CM experiments |
| **PriSTI with enhanced interpolation** | `main_model_itp.py` | Variant with alternative interpolation features |

### Part B: TurboDTI Stage 1 — Consistency Model Sampling with Refinement (Section 2.1, Algorithm 1)

Training-free acceleration: reduces denoising steps via LEAP-and-RETREAT, optimized by evolutionary search.

| Paper Concept | Code File(s) | Key Details |
|---|---|---|
| **LEAP operator** (Eq. 3): Xt → X̂0 direct clean data estimation | `UfoPri_LightningModule_x0_skip_test.py` | Computes `(Xt − √(1−ᾱt)·ϵθ) / √(ᾱt)` via the teacher noise predictor |
| **RETREAT operator** (Eq. 4): X̂0 → Xt′ with controlled noise injection | `UfoPri_LightningModule_x0_skip_test.py` | Maps clean estimate back to noisy state at step t′ with `√ᾱt′·X̂0 + √(1−ᾱt′)·ϵ` |
| **CMS with SNR-NI** (Algorithm 1 in Appendix B) — the full LEAP+RETREAT loop with SNR-gated noise control | `UfoPri_LightningModule_x0_skip_test.py` | Implements Algorithm 1: LEAP → check SNR threshold → Exploration (add noise if SNR<10) or Refinement (identity if SNR≥10) → median aggregation |
| **ESPO — Evolutionary Sampling Path Optimization** (Section 2.1) | `evolutionary_search_new.py` | Uses DEAP library; defines Individual as sampling path SP=[s0,s1,...,sk]; applies phase-constrained crossover/mutation/repair; fitness = validation MAE |
| **SNR-based phase division** (Eq. 5): SNR(t)=ᾱt/(1−ᾱt) | `evolutionary_search_new.py` | Three phases: coarse (SNR<10⁻², τ1 steps), content (10⁻²≤SNR<10¹, τ2 steps), clean-up (SNR≥10¹, τ3 steps) |
| **ESPO variants** for different datasets | `evolutionary_search.py`, `evolutionary_search_Metr.py`, `evolutionary_search_Pems.py`, `evolutionary_search_only_mutate.py`, `evolutionary_pems08_new.py`, `evolutiaonary_search_pems08.py` | Dataset-specific ESPO configurations |
| **Stage 1 LightningModules** (various CMS experiments) | `UfoPri_LightningModule.py`, `UfoPri_LightningModule_noise.py`, `UfoPri_LightningModule_test.py`, `UfoPri_LightningModule_tmp.py` | GAN-style and other CMS variants |
| **Stage 1 LightningModules** (METR-LA, PeMS) | `UfoPri_LightningModule_Metrla.py`, `UfoPri_LightningModule_Pems.py`, `UfoPri_LightningModule_Pems04.py`, `UfoPri_LightningModule_Pems08.py` | Dataset-specific Stage 1 implementations |
| **Stage 1 DataModules** | `UfoPri_Datamodule.py`, `UfoPri_Datamodule_Metrla.py`, `UfoPri_DataModule_Pems.py`, `UfoPri_Datamodule_Pems04.py`, `UfoPri_Datamodule_Pems08.py` | Data loading for CMS evaluation |
| **Stage 1 evaluation scripts** | `UfoPri_test.py`, `UfoPri_test_Metrla.py`, `UfoPri_test_Pems.py`, `UfoPri_test_Pems04.py`, `UfoPri_test_Pems08.py` | Evaluation producing Table 1 results (TurboDTI-S1 rows) |
| **Stage 1 trainer** | `UfoPri_train.py` | Training orchestrator |
| **Hybrid CMS + DDPM experiments** | `Hybrid_LightningModule.py`, `Hybrid_test.py` | Combining CM and DDPM sampling strategies |
| **Monte Carlo evaluation** | `Monte_Carlo.py` | Statistical robustness analysis via repeated sampling |
| **FastSTI baseline** (Appendix D comparison) | `faststi_reference_sampler.py` | FastSTI sampler reference implementation |
| **DPM-Solver++ baseline** (Appendix A comparison) | `dpm_solver_pytorch.py` | `NoiseScheduleVP`, `model_wrapper`, `DPM_Solver` — higher-order ODE solver for diffusion |

### Part C: TurboDTI Stage 2 — One-pass Distilled Model (Section 2.2)

Time-of-test acceleration: trains a student model for single-step, single-sample inference via knowledge distillation.

| Paper Concept | Code File(s) | Key Details |
|---|---|---|
| **Student model training** — teacher-student KD with hybrid loss | **`aqi_student_lightningmodule.py`** | `AqiStudentLightningModule`: **(1)** Teacher = ϵθ (frozen), Student = fϕ (trained); **(2)** Parameter warm-up: `student.load_state_dict(teacher_ckpt)` (line 92) — inherits teacher weights per Section 2.2; **(3)** Single-step inference: `predicted_x0 = x_T - predicted` (line 132) — Eq. (A10) parameterization fϕ = XT − oϕ; **(4)** Hybrid KD loss (Eq. 7): `loss = α_gt*loss_gt + α_kd*loss_kd` |
| **Parameter warm-up** (Section 2.2) | `aqi_student_lightningmodule.py:92` | Student initialized from teacher checkpoint: `self.student.load_state_dict(torch.load("...model.pth"))`. Controlled by `is_initialized` flag |
| **Hybrid KD loss** (Eq. 7): L = αKD·LH(fϕ, Xtarget) + αGT·LH(fϕ, X) | `aqi_student_lightningmodule.py:135-152` | `loss_kd`: MSE between student output and teacher's pre-generated samples; `loss_gt`: dynamic Huber loss against ground truth. αKD, αGT configurable via `alpha_kd`, `alpha_gt` |
| **Dynamic Huber loss** (Eq. 8): δt = Quantile(E, q) | `aqi_student_lightningmodule.py:44-78` | `compute_dynamic_huber_loss()` — computes P60 of absolute errors as threshold δt, applies quadratic penalty below δt and linear above |
| **Single-step inference** at test time (Eq. A10/A11) | `aqi_student_lightningmodule.py:270-274` | `x_T = torch.randn_like(observed_data)` → `predicted = student.diffmodel(...)` → `sample = x_T - predicted` — one NFE only |
| **Mixed-up training sample preparation** (Eq. 6, Section 2.2) | **`aqi_student_datamodule.py`** | `AQIDataset`: loads pre-generated training samples from disk. Supports three modes: `"ddpm"` (teacher DDPM samples from `sample_easyKD/`), `"ddim"` (Stage 1 CM samples from `sample_saved/`), `"hybrid"` (mixes both with ratio `ddpm_ratio`) — each sample contains `teacher_sample` = Xtarget = median of ensemble |
| **Stage 2 trainer** (training entry point) | **`aqi_student_trainer.py`** | Configures αKD, αGT, is_initialized (parameter warm-up), ddpm_ratio (mixed-up). Uses PyTorch Lightning Trainer with EarlyStopping and ModelCheckpoint |
| **Backup copies** of Stage 2 files | `aqi_student_lightningmodule_copy.py`, `aqi_student_datamodule_copy.py`, `aqi_student_trainer_copy.py` | Experimental variants / backups of the main Stage 2 implementation |
| **Robust loss utilities** (used by Stage 2) | `robust_estimate.py` | Additional robust loss functions (Huber, Tukey biweight variants) |

### Part D: Experimental / Alternative Approaches (not the main pipeline)

These directories contain alternative implementations explored during development but are not the primary Stage 2 implementation:

| Directory | Description |
|---|---|
| `Conv_Aggregator/` | Alternative predictor architecture with convolutional aggregation; `ppredictor.py` implements a `Predictor` class structurally similar to `Guide_diff` |
| `Conv_Aggregator_Metr/` | Conv_Aggregator variant for METR-LA dataset |
| `One_step_guided_model/` | GAN-style one-step model with generator + discriminator; alternative Stage 2 approach |
| `Tukey_Biweighter/` | Experiments with Tukey biweight robust loss as alternative to dynamic Huber |

### Part E: Training & Evaluation Infrastructure

| Paper Concept | Code File(s) | Key Details |
|---|---|---|
| **DDPM training** (original PriSTI) | `utils.py` | `train()` — Adam optimizer, MultiStepLR decay at 75%/90% epochs; `evaluate()` — RMSE, MAE, MRE, CRPS; mask generation: `get_randmask()`, `get_hist_mask()`, `get_block_mask()` |
| **Dataset loading** | `dataset_aqi36.py`, `dataset_metrla.py`, `dataset_pemsbay.py`, `dataset_pems04.py`, `dataset_pems08.py`, `dataset_weather.py`, `dataset_ettm2.py`, `dataset_exchangerate.py` | Each provides `get_dataloader()` → (train, valid, test, scaler, mean_scaler) |
| **Configuration** | `config/base.yaml` | `train`: epochs/batch_size/lr; `diffusion`: layers/channels/nheads/beta schedule/is_adp/proj_t; `model`: timeemb/featureemb/is_unconditional/target_strategy/use_guide |
| **Entry points** (training/inference) | `exe_aqi36.py`, `exe_metrla.py`, `exe_pemsbay.py`, `exe_pems04.py`, `exe_pems08.py`, `exe_weather.py`, `exe_ettm2.py`, `exe_exchange_rate.py` | CLI for training, evaluation, and loading pre-trained models |
| **Visualization** | `draw.py` | Plotting utilities for paper figures |

---

## Key Equations → Code Quick Reference

| Paper Eq. | Description | Where Implemented |
|---|---|---|
| Eq. (1): X̂ = Xobs + X̃ ⊙ (1−M) | Imputation definition | `main_model.py`: `PriSTI.evaluate()` |
| Eq. (3): X̂0(t) = (Xt − √(1−ᾱt)·ϵθ) / √(ᾱt) | LEAP / clean data estimator | `UfoPri_LightningModule_x0_skip_test.py` |
| Eq. (4): Xt′ = √ᾱt′·X̂0(t) + √(1−ᾱt′)·ϵ | RETREAT / noise re-injection | `UfoPri_LightningModule_x0_skip_test.py` |
| Eq. (5): SNR(t) = ᾱt/(1−ᾱt) | SNR-based phase division | `evolutionary_search_new.py` |
| Eq. (6): Xtarget = median(X̂0(1),...,X̂0(n′)) | Mixed-up training target | `aqi_student_datamodule.py` (pre-generated samples) |
| Eq. (7): L = αKD·LH(fϕ, Xtarget) + αGT·LH(fϕ, X) | Hybrid KD loss | `aqi_student_lightningmodule.py:135-152` |
| Eq. (8): Dynamic Huber loss, δt = Quantile(E,q) | Robust regression loss | `aqi_student_lightningmodule.py:44-78` (`compute_dynamic_huber_loss`) |
| Eq. (A10): fϕ(XT,T,C) = XT − oϕ(XT,T,C) | One-pass parameterization | `aqi_student_lightningmodule.py:132,274` |
| Eq. (A11): X̂0(T) = (XT − √(1−ᾱT)·ϵθ) / √(ᾱT) | Initial estimation from pure noise | `aqi_student_lightningmodule.py:132` |
| Algorithm 1: CMS with SNR-NI | Full LEAP+RETREAT algorithm | `UfoPri_LightningModule_x0_skip_test.py` |

---

## Training & Evaluation Commands

### PriSTI Backbone (DDPM — baseline "PriSTI-DDPM" in Table 1)

```bash
python exe_aqi36.py --device 'cuda:0' --num_workers 16
python exe_metrla.py --device 'cuda:0' --num_workers 16
python exe_pemsbay.py --device 'cuda:0' --num_workers 16
python exe_pems04.py --device 'cuda:0' --num_workers 16
python exe_pems08.py --device 'cuda:0' --num_workers 16
```

Common arguments: `--config base.yaml`, `--targetstrategy hybrid|random|historical`, `--unconditional`, `--nsample 100`, `--seed 42`

### Inference with Pre-trained PriSTI

```bash
python exe_aqi36.py --device 'cuda:0' --modelfolder 'aqi36'
```

### TurboDTI Stage 1 — ESPO (Evolutionary Sampling Path Optimization)

```bash
python evolutionary_search_new.py    # AQI: optimize SP* via DEAP genetic algorithm
```

### TurboDTI Stage 1 — CMS Evaluation

```bash
python UfoPri_test.py                # AQI Stage 1 evaluation
python UfoPri_test_Metrla.py         # METR-LA
python UfoPri_test_Pems04.py         # PeMS04
python UfoPri_test_Pems08.py         # PeMS08
```

### TurboDTI Stage 2 — One-pass Distilled Model

```bash
python aqi_student_trainer.py        # Train/evaluate student model
```

Key hyperparameters in `aqi_student_trainer.py`: `alpha_gt` (αGT), `alpha_kd` (αKD), `is_initialized` (parameter warm-up), `data_type` ("ddpm"/"ddim"/"hybrid"), `ddpm_ratio` (η%).

---

## Data Directory Structure

```
./data/
  pm25/                    # AQI dataset (36 nodes, 8759 timesteps, 1h, 13.25% missing)
    SampleData/
      pm25_ground.txt      # ground truth values
      pm25_missing.txt     # with synthetic missing patterns
      pm25_latlng.txt      # sensor coordinates → adjacency matrix
    pm25_meanstd.pk        # precomputed normalization scaler
  metr_la/                 # METR-LA (207 nodes)
  pems_bay/                # PEMS-BAY (325 nodes)
  PEMS04/                  # PeMS04 (307 nodes, 16992 timesteps, 5min, 1.6% missing)
  PEMS08/                  # PeMS08 (170 nodes, 17856 timesteps, 5min, 0.35% missing)
```

Model checkpoints: `./save/{experiment}/model.pth`

### Stage 2 Pre-generated Training Samples

```
./sample_easyKD/           # DDPM teacher samples (sample_{i}.pt)
./sample_saved/            # Stage 1 CM samples (sample_{i}.pt)
./sample_AQI_DDPM/         # Alternative DDPM sample directory
./sample_aqi_hybrid/       # Hybrid sample directory
```

Each `.pt` file contains: `observed_data`, `observed_mask`, `observed_tp`, `cond_mask`, `coeffs`, `teacher_sample` (= Xtarget = median of ensemble samples).

---

## Architecture Summary (PriSTI Backbone)

```
Input: observed_data [B,K,L], observed_mask, cond_mask, timepoints
                    │
    ┌───────────────┼───────────────┐
    │ Side Info C   │ Itp Info      │ Noise Schedule
    │ (time emb +   │ (torchcde     │ (ᾱt, βt,
    │  feature emb) │  linear interp)│  T=100 steps)
    └───────┬───────┴───────┬───────┘
            │               │
    ┌───────▼───────────────▼───────┐
    │         Guide_diff (ϵθ)       │
    │  ┌────────────────────────┐   │
    │  │ GuidanceConstruct      │   │ ← interpolation feature extraction
    │  │ (GCN→SpatialAttn→      │   │   (only when use_guide=True)
    │  │  TemporalAttn)         │   │
    │  └────────────────────────┘   │
    │  ┌────────────────────────┐   │
    │  │ NoiseProject × N (N=4) │   │ ← residual layers
    │  │ (TemporalLearning→     │   │   each: diffusion emb + temporal
    │  │  SpatialLearning→      │   │   cross-attn + spatial GCN+attn
    │  │  gated fusion)         │   │   + side-info gating
    │  └────────────────────────┘   │
    │  → predicted x0 [B,K,L]       │
    └───────────────────────────────┘
```

### TurboDTI Stage 2 Student Inference Flow

```
Input: observed_data, cond_mask, timepoints
                    │
    ┌───────────────┼───────────────┐
    │ Side Info C   │ Itp Info      │
    └───────┬───────┴───────┬───────┘
            │               │
    ┌───────▼───────────────▼───────┐
    │   x_T ~ N(0,I)               │  ← pure noise (single sample)
    │   diff_input = (1-mask)*x_T   │
    │   predicted = student(x_T,T,C)│  ← one NFE (Eq. A10)
    │   x̂0 = x_T - predicted        │  ← Eq. (A10) parameterization
    │   → final imputation          │  ← single-step, single-sample
    └───────────────────────────────┘
```

## Key Modifications from Original ICDE 2023 PriSTI Paper

1. Loss function: noise (ϵ) prediction → x0 prediction with threshold-adjusted MAE
2. DDIM imputation method added (`DDIMimpute()` in `main_model.py`)
3. Extended datasets: PEMS04, PEMS08, Weather, ETTm2, Exchange Rate
4. Information richness + rank-based mask generation in `utils.py`
5. TurboDTI acceleration framework: Stage 1 CMS + Stage 2 KD distillation
