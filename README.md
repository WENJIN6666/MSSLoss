# MSSLoss

Code for reproducing the main MSE and MSSLoss forecasting experiments.

## Environment

Python 3.9 and CUDA are recommended.

```bash
conda create -n mssloss python=3.9 -y
conda activate mssloss
pip install torch==2.0.0 numpy==1.23.5 pandas==1.5.3 \
  scikit-learn==1.2.2 matplotlib==3.7.0 scipy==1.13.1 \
  sympy==1.13.3 einops==0.8.1 reformer-pytorch==1.4.4 PyWavelets
```

## Data

Put the datasets in the following structure:

```text
dataset/
├── ETT-small/
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── electricity/electricity.csv
├── traffic/traffic.csv
└── weather/weather.csv
```

## Reproduction

Run a paired MSE and MSSLoss experiment:

```bash
python run.py --backbone DLinear --dataset ETTh1 --horizon 96 --seed 2023 --loss both
```

Available backbones are `DLinear`, `Transformer`, `CycleNet`, `PatchTST`,
`iTransformer`, and `SimpleTM`. Available horizons are `96`, `192`, `336`, and
`720`. Available seeds are `2023`, `2024`, and `2025`.

Use `all` to reproduce the complete main table:

```bash
python run.py --backbone all --dataset all --horizon all --seed all --loss both
```

Use another dataset directory or select a GPU as follows:

```bash
python run.py --backbone iTransformer --dataset Weather --horizon all \
  --seed all --loss both --data-root /path/to/dataset --gpu 0
```

Results are saved in `outputs/`.
