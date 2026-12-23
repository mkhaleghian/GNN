# TA-GNN: Temporal-Adaptive Graph Neural Networks for Cold-Start Spatiotemporal Forecasting

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official implementation of **"Cold-Start Spatiotemporal Forecasting via Temporal-Adaptive Graph Neural Networks"**.

## Abstract

Spatiotemporal forecasting with graph neural networks typically assumes all nodes have substantial historical data. However, real-world sensor networks continuously expand, introducing new nodes with little to no history—the *cold-start* problem. We propose **TA-GNN (Temporal-Adaptive Graph Neural Network)**, which explicitly models station operational age through:

1. **Age-modulated graph attention** with directional bias enabling knowledge transfer from mature to young stations
2. **Monotonic age-gated fusion** that smoothly interpolates between spatial transfer (for new stations) and temporal pattern learning (for mature stations)
3. **Hurdle architecture** for zero-inflated demand prediction

On a multi-provider EV charging dataset spanning 118 stations over 7 years, TA-GNN reduces error on cold-start positive demand by **28.5%** relative to the strongest baseline (LSTM-Hurdle).

## Key Features

- 🚀 **Cold-start specialized**: Designed for forecasting on newly deployed sensors/stations
- 🔄 **Adaptive fusion**: Automatically balances spatial vs. temporal information based on station age
- 📊 **Zero-inflation handling**: Hurdle model architecture for sparse demand data
- 🔗 **Knowledge transfer**: Age-directional attention enables mature→young station transfer
- 📈 **Interpretable**: Learned gate parameters reveal model behavior

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │              TA-GNN Architecture             │
                    └─────────────────────────────────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    │                                         │
              ┌─────▼─────┐                           ┌───────▼───────┐
              │  Spatial  │                           │   Temporal    │
              │  Pathway  │                           │   Pathway     │
              │           │                           │               │
              │ Age-Mod.  │                           │     GRU       │
              │ Graph     │                           │   Encoder     │
              │ Attention │                           │               │
              └─────┬─────┘                           └───────┬───────┘
                    │                                         │
                    └──────────────┬──────────────────────────┘
                                   │
                           ┌───────▼───────┐
                           │  Age-Gated    │
                           │    Fusion     │
                           │               │
                           │ g(age)·h_T +  │
                           │ (1-g)·h_S     │
                           └───────┬───────┘
                                   │
                    ┌──────────────┴──────────────┐
                    │                             │
              ┌─────▼─────┐                 ┌─────▼─────┐
              │  Prob.    │                 │  Count    │
              │  Head     │                 │  Head     │
              │ (Binary)  │                 │ (Intensity)│
              └─────┬─────┘                 └─────┬─────┘
                    │                             │
                    └──────────────┬──────────────┘
                                   │
                           ┌───────▼───────┐
                           │   Expected    │
                           │   Demand      │
                           │   p(y>0)·μ    │
                           └───────────────┘
```

## Installation

```bash
# Clone repository
git clone https://github.com/mkhaleghian/GNN.git
cd GNN

# Create environment
conda create -n tagnn python=3.10
conda activate tagnn

# Install dependencies
pip install torch>=2.0 numpy pandas scikit-learn tqdm matplotlib
```

## Project Structure

```
GNN/
├── data/
│   ├── processed/
│   │   ├── tensors/
│   │   │   └── data_v4.pt          # Processed tensors (Y, M, features)
│   │   └── unified/
│   │       └── station_metadata.csv
│   └── graphs/
│       └── adjacency_v4.pt         # Spatial adjacency matrix
├── scripts/
│   ├── training/
│   │   ├── train_tagnn_dynamic_v4.py   # Main training script
│   │   └── run_baselines_v4.py         # Baseline models
│   ├── sensitivity/
│   │   ├── quick_coldstart_eval.py     # Fast sensitivity analysis
│   │   └── run_sensitivity_full.py     # Full sensitivity experiments
│   └── visualization/
│       └── generate_icml_figures.py
├── checkpoints/
│   └── tagnn_dynamic_v4/
│       ├── best_model_cs_pos.pt    # Best cold-start model
│       └── best_model_overall.pt   # Best overall model
├── results/
│   └── sensitivity/
└── README.md
```

## Quick Start

### Training

```bash
# Train TA-GNN with default settings
python scripts/training/train_tagnn_dynamic_v4.py --epochs 100

# Train with cold-start augmentation
python scripts/training/train_tagnn_dynamic_v4.py --epochs 100 --cold_start_augment 0.2
```

### Evaluation

```bash
# Run sensitivity analysis (no retraining, ~5 min)
python scripts/sensitivity/quick_coldstart_eval.py

# Full sensitivity experiments (~2-3 hours)
python scripts/sensitivity/run_sensitivity_full.py --experiment all
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 100 | Training epochs |
| `--hidden_dim` | 64 | Hidden dimension |
| `--num_gnn_layers` | 2 | Number of graph attention layers |
| `--num_heads` | 4 | Attention heads |
| `--cold_start_augment` | 0.2 | Cold-start augmentation probability |
| `--cold_start_days` | 14 | Cold-start window (days) |
| `--pos_weight` | 16.0 | BCE positive class weight |

## Dataset

Our dataset combines session-level EV charging data from multiple providers:

| Statistic | Value |
|-----------|-------|
| Stations | 118 |
| Time span | 2018-2025 (7 years) |
| Temporal resolution | Hourly |
| Total sessions | ~83,000 |
| Observed station-hours | ~1.1M |
| Zero-inflation | 94.2% zeros |
| Providers | ChargePoint, ZEFNET, EV Connect, Electric Era, Kempower |

## Results

### Main Results (Test Set)

| Model | Overall MAE | Pos-MAE | CS-Pos MAE | AUPRC |
|-------|-------------|---------|------------|-------|
| Historical Average | 0.142 | 1.130 | 0.941 | 0.202 |
| Last Value | **0.141** | 1.159 | 0.931 | 0.080 |
| LSTM-Hurdle | 0.485 | **0.551** | 0.362 | 0.221 |
| GCN-Hurdle | 0.430 | 0.590 | 0.474 | **0.263** |
| GAT-Hurdle | 0.441 | 0.574 | 0.437 | 0.262 |
| **TA-GNN (ours)** | 0.467 | 0.555 | **0.259** | 0.242 |

Bold marks the best value in each column. Pos-MAE covers hours with nonzero demand. CS-Pos MAE covers nonzero-demand hours in a station's first 14 days (562 station-hours). Values come from `results/baseline_comparison_v4.json`.

**TA-GNN reduces CS-Pos MAE by 28.5% relative to LSTM-Hurdle**, the strongest baseline on that metric. Other models score better on overall MAE, Pos-MAE, and AUPRC.

### Learned Gate Behavior

The age-gated fusion learns interpretable behavior:
- **Cold-start stations** (age < 14 days): gate ≈ 0.34 → relies on spatial transfer
- **Mature stations** (age > 1 year): gate ≈ 0.85 → relies on temporal patterns

## Acknowledgments

- EV charging data providers: ChargePoint, ZEFNET, EV Connect, Electric Era, Kempower

## Contact

For questions or issues, please open a GitHub issue or contact Mehdi Khaleghian at mehdi-khaleghian@utc.edu.
