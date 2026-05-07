# Temporal Difference Learning for RUL Prediction and Fault Mode Classification

A research codebase comparing **Temporal Difference (TD) learning variants** against supervised baselines for **Remaining Useful Life (RUL) prediction** of aircraft engines. The project extends pure RUL regression with an optional multi-task branch that jointly predicts **fault mode (FM) classification**, using the NASA C-MAPSS benchmark dataset.

---

## Overview

Predicting when a machine will fail — and why — is a core challenge in predictive maintenance. This repository frames RUL prediction as a **reinforcement learning** problem: instead of fitting directly to RUL labels, TD algorithms learn value functions over engine degradation trajectories and bootstrap future value estimates during training.

**Key ideas:**
- A 1D-CNN backbone extracts features from sliding windows of sensor time-series.
- Multiple TD variants (TD(0), TD(n), TD(λ), weighted blends) are benchmarked against a supervised Monte Carlo (MC) baseline.
- An optional second head jointly predicts fault mode (HPC vs. Fan degradation) via multi-task learning.
- Terminal state oversampling addresses class imbalance near end-of-life.

---

## Repository Structure

```
Classification_MC3/
├── CMAPSSData/                         # Raw C-MAPSS dataset (NASA)
│   ├── train_FD001.txt ... train_FD004.txt
│   └── test_FD001.txt  ... test_FD004.txt
│
├── Data/                               # Augmented dataset with fault mode labels
│   ├── FD003-train_with_FMlabel.csv
│   ├── FD003-test_with_FMlabel.csv
│   ├── FD004-train_with_FMlabel.csv
│   └── FD004-test_with_FMlabel.csv
│
├── TD/                                 # RUL-only models
│   ├── train.py                        # CNN1D model and training loops
│   ├── TDRareEventPredictionPreprocessing.py   # Data loading & sliding windows
│   ├── mc_algorithm.py                 # Monte Carlo (supervised) baseline
│   ├── td_algorithm_zero.py            # TD(0)
│   ├── tdn_algorithm.py                # TD(n)
│   ├── tdn_weighted.py                 # TD(n) with true-RUL weight blending
│   ├── tdn_lambda_batched.py           # TD(λ) with eligibility traces
│   ├── tdn_weighted_lambda.py          # Weighted TD(λ)
│   ├── benchmark_utils.py              # RMSE, S-score, capping utilities
│   ├── plot_utils.py                   # Visualization helpers
│   ├── oversample_terminal.py          # WeightedRandomSampler for terminal states
│   └── cmapss_paths.py                 # Dataset path resolution
│
├── TD and Classification/              # Joint RUL + fault mode models
│   ├── mc_algorithm - full labels.py   # MC baseline (joint)
│   ├── td_algorithm_zero.py            # TD(0) (joint)
│   ├── tdn_algorithm.py                # TD(n) (joint)
│   ├── tdn_weighted.py                 # Weighted TD(n) (joint)
│   ├── tdn_lambda_batched.py           # TD(λ) (joint)
│   ├── evaluate_full_suite.py          # Multi-seed evaluation harness
│   └── class_balance_analysis.py       # Fault mode class distribution analysis
│
├── run_fd003_batch.py                  # Batch experiment runner — FD003
├── run_fd004_batch.py                  # Batch experiment runner — FD004
├── merge_eval_results.py               # Aggregate results across seeds/runs
│
├── results/                            # Output CSVs and run logs (auto-generated)
│   └── seed_<N>/
│       ├── merged_eval_results_paper_last.csv
│       ├── td_full_suite_fd003.csv
│       └── tdc_full_suite_fd003.csv
│
└── saved_models/                       # Trained model checkpoints (auto-generated)
```

---

## Dataset

This project uses the **C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)** dataset from NASA. Four sub-datasets cover combinations of operating conditions and fault modes:

| Dataset | Train Engines | Test Engines | Operating Conditions | Fault Modes |
|---------|:---:|:---:|:---:|---|
| FD001 | 100 | 100 | 1 | HPC Degradation |
| FD002 | 260 | 259 | 6 | HPC Degradation |
| FD003 | 100 | 100 | 1 | HPC + Fan Degradation |
| FD004 | 248 | 249 | 6 | HPC + Fan Degradation |

Each record contains unit ID, cycle number, 3 operational settings, and 21 sensor readings. The augmented `Data/` files additionally include derived physical features and a `fm_label` column for fault mode classification.

---

## Methods

### Model Architecture

All variants share a **1D-CNN backbone** operating on sliding windows (default: 30 cycles):

```
Input [batch, channels, window]
  → Conv1d(in, 256, k=7) → ReLU
  → Conv1d(256, 96, k=7) → ReLU
  → Conv1d(96, 32, k=7)  → ReLU
  → Global Average Pool
  → FC(32 → 64 → 128)
  → RUL head:   FC(128 → 1)          [regression]
  → Class head: FC(128 → num_classes) [classification, optional]
```

### Learning Algorithms

| Method | Description |
|--------|-------------|
| **MC** | Supervised MSE baseline — fits directly to RUL targets |
| **TD(0)** | One-step temporal difference with piecewise rewards |
| **TD(n)** | n-step lookahead bootstrapping (default n=4) |
| **TD(n) Weighted** | Blends MC supervision with TD bootstrap via `true_rul_weight` |
| **TD(λ)** | Eligibility traces over full trajectories |
| **TD(n,λ)** | Combined n-step and λ-weighted updates |

For joint models, total loss is:

```
L = λ_rul · L_RUL + λ_class · L_classification
```

Classification loss can be MSE or cross-entropy over fault mode labels.

### Training Details

- **Terminal oversampling**: Samples with RUL ≤ 10 cycles are upweighted via `WeightedRandomSampler`.
- **Engine-wise split**: Training and test data come from disjoint engine units.
- **RUL capping**: Evaluation clips predictions to a realistic maximum (125 for FD001/FD003, 130 for FD002/FD004).
- **Device support**: Automatically selects CUDA, Apple MPS, or CPU.

---

## Installation

No `requirements.txt` is included. Install the standard Python ML stack:

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib tqdm
```

Python 3.8+ is recommended. A CUDA-enabled GPU is optional but significantly speeds up training.

---

## Usage

### Single-script runs

**RUL-only (TD folder):**

```bash
# Monte Carlo baseline
python TD/mc_algorithm.py \
  --dataset FD003 --epochs 20 --batch_size 64 \
  --lr 0.001 --window_length 30 --seed 169 \
  --full_traj_percentage 1.0

# TD(n)
python TD/tdn_algorithm.py \
  --dataset FD003 --n_steps 4 --window_size 30 \
  --gamma 0.995 --epochs 20 --seed 169

# Weighted TD(n)
python TD/tdn_weighted.py \
  --dataset FD003 --n_steps 4 --true_rul_weight 0.5 \
  --gamma 0.995 --epochs 20 --seed 169
```

**Joint RUL + fault mode classification:**

```bash
python "TD and Classification/tdn_weighted.py" \
  --dataset FD003 \
  --train_path ./Data/FD003-train_with_FMlabel.csv \
  --test_path  ./Data/FD003-test_with_FMlabel.csv \
  --n_steps 4 --window_size 30 --seed 169 \
  --true_rul_weight 0.3 --true_class_weight 0.3 \
  --lambda_rul 1.0 --lambda_class 0.5
```

### Batch experiments

```bash
# Run all FD003 experiments across data fractions
python run_fd003_batch.py --seed 169 --include_full --include_partial

# Run all FD004 experiments
python run_fd004_batch.py --seed 169 --include_full --include_partial

# Aggregate results across seeds
python merge_eval_results.py --output results/final_results.csv
```

### Key CLI arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | — | `FD001` / `FD002` / `FD003` / `FD004` |
| `--seed` | — | Random seed for reproducibility |
| `--epochs` | `20` | Training epochs |
| `--batch_size` | `64` | Mini-batch size |
| `--lr` | `0.001` | Learning rate |
| `--window_size` | `30` | Sliding window length (cycles) |
| `--gamma` | `0.995` | TD discount factor |
| `--n_steps` | `4` | Lookahead steps for TD(n) |
| `--full_traj_percentage` | `1.0` | Fraction of full engine trajectories used |
| `--partial_traj_ratio` | `0.0` | Fraction of partial trajectories |
| `--true_rul_weight` | — | MC-blend weight for weighted TD variants (`0.3`, `0.5`, `0.8`) |
| `--true_class_weight` | — | MC-blend weight for fault mode in joint models |
| `--lambda_rul` | `1.0` | Multi-task weight for RUL loss |
| `--lambda_class` | `0.5` | Multi-task weight for classification loss |

---

## Evaluation

### Metrics

- **RMSE** (capped and raw) — primary regression metric
- **MAE** (capped and raw) — secondary regression metric
- **S-score** — asymmetric penalty: late predictions are penalized more than early ones

  ```
  s_i = exp(-d/13) − 1   if d < 0  (early prediction)
      = exp( d/10) − 1   if d ≥ 0  (late prediction)
  ```

- **Accuracy / F1** — for joint models with fault mode classification

### Results structure

After running experiments, results are saved to:

```
results/seed_<N>/
├── merged_eval_results_paper_last.csv   # Aggregated across all models & fractions
├── td_full_suite_fd003.csv              # RUL-only results for FD003
├── tdc_full_suite_fd003.csv             # Joint model results for FD003
└── run_logs_fd003/seed_<N>/             # Per-run parameter logs
```

Each results CSV contains columns: `model`, `fraction`, `seed`, `RMSE_capped`, `RMSE_raw`, `MAE_capped`, `S_score_capped`, `S_score_raw`, plus `Accuracy` and `F1` for joint models.

---

## Citation

If you use this code in your research, please cite accordingly. This codebase was developed for submission to **NeurIPS**.

---

## License

This project is released for research purposes. The C-MAPSS dataset is provided by NASA and is publicly available.
