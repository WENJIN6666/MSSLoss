<div align="center">

# MSSLoss

### Multi-Scale Structural Supervision for Time-Series Forecasting

**Forecast the values. Preserve the shape.**

[![TMLR 2026](https://img.shields.io/badge/TMLR-2026-243447?style=for-the-badge)](https://openreview.net/forum?id=zbV0nIOSIA)
[![Licenses](https://img.shields.io/badge/Licenses-See_details-6A4C93?style=for-the-badge)](#license)

[Paper](https://openreview.net/forum?id=zbV0nIOSIA) · [Overview](#overview) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Citation](#citation) · [License](#license)

</div>

---

## Overview

**MSSLoss** is a plug-and-play training objective for time-series forecasting. It separates numerical fidelity and structural agreement across temporal resolutions:

| Fine scale | Coarse scale | Dynamic balance |
|:---:|:---:|:---:|
| LSE magnitude supervision on the original forecast | Pearson-correlation supervision after moving-average smoothing | Inverse gradient-norm weighting between the two objectives |

<p align="center">
  <img src="assets/figure2-window-sweep.gif" width="100%" alt="Figure 2 animation showing the moving-average window increasing from 2 to 24 and the corresponding coarse-scale trajectories and Pearson correlations.">
</p>

<p align="center"><sub>The moving-average window increases by one every second; the coarse-scale trajectories and Pearson correlations update accordingly.</sub></p>

The repository provides one command interface for paired **MSE** and **MSSLoss** experiments while preserving each backbone's experiment configuration.

## Experiment matrix

| Component | Available options |
|---|---|
| Backbones | `DLinear`, `Transformer`, `CycleNet`, `PatchTST`, `iTransformer`, `SimpleTM` |
| Datasets | `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `ECL`, `Traffic`, `Weather` |
| Forecast horizons | `96`, `192`, `336`, `720` |
| Random seeds | `2023`, `2024`, `2025` |
| Training objectives | `MSE`, `MSSLoss`, or paired execution with `both` |

## Environment

Python 3.9 and a CUDA-capable GPU are recommended.

```bash
git clone https://github.com/WENJIN6666/MSSLoss.git
cd MSSLoss

conda create -n mssloss python=3.9 -y
conda activate mssloss

pip install torch==2.0.0 numpy==1.23.5 pandas==1.5.3 \
  scikit-learn==1.2.2 matplotlib==3.7.0 scipy==1.13.1 \
  sympy==1.13.3 einops==0.8.1 reformer-pytorch==1.4.4 PyWavelets
```

## Data

Place the datasets under `dataset/` using the following structure:

```text
dataset/
├── ETT-small/
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── electricity/
│   └── electricity.csv
├── traffic/
│   └── traffic.csv
└── weather/
    └── weather.csv
```

You can also keep the data elsewhere and pass its location with `--data-root`.

## Quick start

Run matched MSE and MSSLoss experiments for one setting:

```bash
python run.py \
  --backbone DLinear \
  --dataset ETTh1 \
  --horizon 96 \
  --seed 2023 \
  --loss both
```

Preview the generated backbone commands without starting training:

```bash
python run.py \
  --backbone DLinear \
  --dataset ETTh1 \
  --horizon 96 \
  --seed 2023 \
  --loss both \
  --dry-run
```

## Reproduction

Reproduce the complete main experiment matrix:

```bash
python run.py \
  --backbone all \
  --dataset all \
  --horizon all \
  --seed all \
  --loss both
```

Select a GPU and use a custom dataset directory:

```bash
python run.py \
  --backbone iTransformer \
  --dataset Weather \
  --horizon all \
  --seed all \
  --loss both \
  --data-root /path/to/dataset \
  --gpu 0
```

### Runner options

| Argument | Description | Default |
|---|---|---:|
| `--backbone` | Backbone name or `all` | required |
| `--dataset` | Dataset name or `all` | `all` |
| `--horizon` | Forecast horizon or `all` | `all` |
| `--seed` | Random seed or `all` | `all` |
| `--loss` | `MSE`, `MSSLoss`, or `both` | `both` |
| `--data-root` | Shared dataset directory | `dataset/` |
| `--output-root` | Experiment output directory | `outputs/` |
| `--gpu` | Value assigned to `CUDA_VISIBLE_DEVICES` | unset |
| `--dry-run` | Print generated commands without training | off |
| `--keep-going` | Continue the experiment matrix after a failed run | off |

## Outputs

Runs are isolated by backbone, dataset, horizon, seed, and objective:

```text
outputs/
└── <backbone>/
    └── <dataset>/
        └── <horizon>/
            └── seed<seed>/
                ├── MSE/
                │   ├── checkpoints/
                │   └── train.log
                └── MSSLoss/
                    ├── checkpoints/
                    └── train.log
```

## Repository structure

```text
MSSLoss/
├── run.py              # Unified experiment runner
├── DLinear/            # DLinear and vanilla Transformer experiments
├── CycleNet/           # CycleNet experiments
├── PatchTST/           # PatchTST experiments
├── iTransformer/       # iTransformer experiments
├── SimpleTM/           # SimpleTM experiments
└── tests/              # Loss and runner consistency checks
```

## Tests

Run the release checks with:

```bash
python -m unittest discover -s tests -v
```

The tests verify that every backbone ships the same MSSLoss implementation, the MSE path matches PyTorch, MSSLoss remains finite and differentiable, and paired runs differ only in their objective-specific arguments and artifact paths.

## Citation

If you find this work useful, please cite:

```bibtex
@article{leng2026mssloss,
  title   = {Multi-Scale Structural Supervision for Time-Series Forecasting},
  author  = {Leng, Yunfan and Sun, Haijian and An, Zhenlin},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=zbV0nIOSIA}
}
```

## License

This repository contains adapted implementations of several forecasting backbones. Licensing information for the bundled upstream code is retained in the corresponding subdirectories:

- [`DLinear/LICENSE`](DLinear/LICENSE)
- [`CycleNet/LICENSE`](CycleNet/LICENSE)
- [`PatchTST/LICENSE`](PatchTST/LICENSE)
- [`iTransformer/LICENSE`](iTransformer/LICENSE)

A repository-wide license for the release-specific runner and MSSLoss integration has not yet been declared. Please review the applicable upstream licenses before reuse.

---

<div align="center">

Built for reproducible comparisons between pointwise and multi-scale supervision.

</div>
