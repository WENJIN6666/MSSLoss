from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BACKBONES = ("DLinear", "Transformer", "CycleNet", "PatchTST", "iTransformer", "SimpleTM")
DATASET_NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "ECL", "Traffic", "Weather")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2023, 2024, 2025)

DATASETS = {
    "ETTh1": {"data": "ETTh1", "file": "ETTh1.csv", "channels": 7, "folder": "ETT-small"},
    "ETTh2": {"data": "ETTh2", "file": "ETTh2.csv", "channels": 7, "folder": "ETT-small"},
    "ETTm1": {"data": "ETTm1", "file": "ETTm1.csv", "channels": 7, "folder": "ETT-small"},
    "ETTm2": {"data": "ETTm2", "file": "ETTm2.csv", "channels": 7, "folder": "ETT-small"},
    "ECL": {"data": "custom", "file": "electricity.csv", "channels": 321, "folder": "electricity"},
    "Traffic": {"data": "custom", "file": "traffic.csv", "channels": 862, "folder": "traffic"},
    "Weather": {"data": "custom", "file": "weather.csv", "channels": 21, "folder": "weather"},
}


DLINEAR = {
    "ETTh1": {"batch_size": 32, "learning_rate": 0.005},
    "ETTh2": {"batch_size": 32, "learning_rate": 0.05},
    "ETTm1": {"batch_size": 8, "learning_rate": 0.0001},
    "ETTm2": {"batch_size": 32},
    "ECL": {"batch_size": 16, "learning_rate": 0.001},
    "Traffic": {"batch_size": 16, "learning_rate": 0.05},
    "Weather": {"batch_size": 16},
}

PATCHTST = {
    "ETTh1": {"batch_size": 128, "d_ff": 128, "d_model": 16, "dropout": 0.3, "e_layers": 3,
              "fc_dropout": 0.3, "head_dropout": 0, "learning_rate": 0.0001, "n_heads": 4,
              "patch_len": 16, "stride": 8, "train_epochs": 100},
    "ETTh2": {"batch_size": 128, "d_ff": 128, "d_model": 16, "dropout": 0.3, "e_layers": 3,
              "fc_dropout": 0.3, "head_dropout": 0, "learning_rate": 0.0001, "n_heads": 4,
              "patch_len": 16, "stride": 8, "train_epochs": 100},
    "ETTm1": {"batch_size": 128, "d_ff": 256, "d_model": 128, "dropout": 0.2, "e_layers": 3,
              "fc_dropout": 0.2, "head_dropout": 0, "learning_rate": 0.0001, "lradj": "TST",
              "n_heads": 16, "patch_len": 16, "patience": 20, "pct_start": 0.4, "stride": 8,
              "train_epochs": 100},
    "ETTm2": {"batch_size": 128, "d_ff": 256, "d_model": 128, "dropout": 0.2, "e_layers": 3,
              "fc_dropout": 0.2, "head_dropout": 0, "learning_rate": 0.0001, "lradj": "TST",
              "n_heads": 16, "patch_len": 16, "patience": 20, "pct_start": 0.4, "stride": 8,
              "train_epochs": 100},
    "ECL": {"batch_size": 32, "d_ff": 256, "d_model": 128, "dropout": 0.2, "e_layers": 3,
            "fc_dropout": 0.2, "head_dropout": 0, "learning_rate": 0.0001, "lradj": "TST",
            "n_heads": 16, "patch_len": 16, "patience": 10, "pct_start": 0.2, "stride": 8,
            "train_epochs": 100},
    "Traffic": {"batch_size": 24, "d_ff": 256, "d_model": 128, "dropout": 0.2, "e_layers": 3,
                "fc_dropout": 0.2, "head_dropout": 0, "learning_rate": 0.0001, "lradj": "TST",
                "n_heads": 16, "patch_len": 16, "patience": 10, "pct_start": 0.2, "stride": 8,
                "train_epochs": 100},
    "Weather": {"batch_size": 128, "d_ff": 256, "d_model": 128, "dropout": 0.2, "e_layers": 3,
                "fc_dropout": 0.2, "head_dropout": 0, "learning_rate": 0.0001, "n_heads": 16,
                "patch_len": 16, "patience": 20, "stride": 8, "train_epochs": 100},
}

CYCLENET = {
    "ETTh1": {"batch_size": 256, "cycle": 24, "learning_rate": 0.005},
    "ETTh2": {"batch_size": 256, "cycle": 24, "learning_rate": 0.005},
    "ETTm1": {"batch_size": 256, "cycle": 96, "learning_rate": 0.005},
    "ETTm2": {"batch_size": 256, "cycle": 96, "learning_rate": 0.005},
    "ECL": {"batch_size": 64, "cycle": 168, "learning_rate": 0.005},
    "Traffic": {"batch_size": 64, "cycle": 168, "learning_rate": 0.002},
    "Weather": {"batch_size": 256, "cycle": 144, "learning_rate": 0.005},
}

ITRANSFORMER = {
    "ETTh1": {"e_layers": 2},
    "ETTh2": {"d_ff": 128, "d_model": 128, "e_layers": 2},
    "ETTm1": {"d_ff": 128, "d_model": 128, "e_layers": 2},
    "ETTm2": {"d_ff": 128, "d_model": 128, "e_layers": 2},
    "ECL": {"batch_size": 16, "d_ff": 512, "d_model": 512, "e_layers": 3, "learning_rate": 0.0005},
    "Traffic": {"batch_size": 16, "d_ff": 512, "d_model": 512, "e_layers": 4, "learning_rate": 0.001},
    "Weather": {"d_ff": 512, "d_model": 512, "e_layers": 3},
}

SIMPLETM_COMMON = {
    "ETTh1": {"batch_size": 256, "lradj": "TST", "patience": 3, "use_norm": 1, "wv": "db1"},
    "ETTh2": {"batch_size": 256, "d_ff": 32, "d_model": 32, "e_layers": 1, "lradj": "TST",
              "m": 1, "patience": 3, "use_norm": 1},
    "ETTm1": {"alpha": 0.1, "batch_size": 256, "d_ff": 32, "d_model": 32, "e_layers": 1,
              "l1_weight": 0.005, "learning_rate": 0.02, "lradj": "TST", "patience": 3,
              "use_norm": 1, "wv": "db1"},
    "ETTm2": {"e_layers": 1, "lradj": "TST", "patience": 3, "use_norm": 1},
    "ECL": {"alpha": 0.0, "batch_size": 256, "d_ff": 1024, "d_model": 256, "e_layers": 1,
            "lradj": "TST", "m": 3, "patience": 3, "use_norm": 1, "wv": "db1"},
    "Traffic": {"alpha": 0.1, "l1_weight": 0.0, "lradj": "TST", "patience": 3,
                "use_norm": 1, "wv": "db1"},
    "Weather": {"batch_size": 256, "d_ff": 32, "d_model": 32, "lradj": "TST",
                "patience": 3, "use_norm": 1, "wv": "db4"},
}

SIMPLETM_HORIZON = {
    "ETTh1": {
        96: {"alpha": 0.3, "d_ff": 32, "d_model": 32, "e_layers": 1, "l1_weight": 0.0005, "learning_rate": 0.02, "m": 3},
        192: {"alpha": 1.0, "d_ff": 32, "d_model": 32, "e_layers": 1, "l1_weight": 0.00005, "learning_rate": 0.02, "m": 3},
        336: {"alpha": 0.0, "d_ff": 64, "d_model": 64, "e_layers": 4, "l1_weight": 0.0, "learning_rate": 0.002, "m": 3},
        720: {"alpha": 0.9, "d_ff": 32, "d_model": 32, "e_layers": 1, "l1_weight": 0.0005, "learning_rate": 0.009, "m": 1},
    },
    "ETTh2": {
        96: {"alpha": 0.1, "l1_weight": 0.0005, "learning_rate": 0.006, "wv": "bior3.1"},
        192: {"alpha": 0.1, "l1_weight": 0.005, "learning_rate": 0.006, "wv": "db1"},
        336: {"alpha": 0.9, "l1_weight": 0.0, "learning_rate": 0.003, "wv": "db1"},
        720: {"alpha": 1.0, "l1_weight": 0.00005, "learning_rate": 0.003, "wv": "db1"},
    },
    "ETTm1": {96: {"m": 3}, 192: {"m": 3}, 336: {"m": 1}, 720: {"m": 3}},
    "ETTm2": {
        96: {"alpha": 0.3, "batch_size": 256, "d_ff": 32, "d_model": 32, "l1_weight": 0.0005, "learning_rate": 0.006, "m": 3, "wv": "bior3.1"},
        192: {"alpha": 0.0, "batch_size": 256, "d_ff": 32, "d_model": 32, "l1_weight": 0.005, "learning_rate": 0.006, "m": 1, "wv": "bior3.1"},
        336: {"alpha": 0.6, "batch_size": 128, "d_ff": 64, "d_model": 64, "l1_weight": 0.00005, "learning_rate": 0.006, "m": 1, "wv": "bior3.3"},
        720: {"alpha": 1.0, "batch_size": 256, "d_ff": 96, "d_model": 96, "l1_weight": 0.0, "learning_rate": 0.003, "m": 3, "wv": "db1"},
    },
    "ECL": {
        96: {"l1_weight": 0.0, "learning_rate": 0.01},
        192: {"l1_weight": 0.0, "learning_rate": 0.006},
        336: {"l1_weight": 0.00005, "learning_rate": 0.006},
        720: {"l1_weight": 0.00005, "learning_rate": 0.006},
    },
    "Traffic": {
        96: {"batch_size": 24, "d_ff": 1024, "d_model": 512, "e_layers": 2, "learning_rate": 0.003, "m": 3},
        192: {"batch_size": 32, "d_ff": 2048, "d_model": 1024, "e_layers": 1, "learning_rate": 0.0005, "m": 1},
        336: {"batch_size": 32, "d_ff": 2048, "d_model": 1024, "e_layers": 1, "learning_rate": 0.0005, "m": 1},
        720: {"batch_size": 32, "d_ff": 2048, "d_model": 1024, "e_layers": 1, "learning_rate": 0.0005, "m": 1},
    },
    "Weather": {
        96: {"alpha": 0.3, "e_layers": 4, "l1_weight": 0.00005, "learning_rate": 0.01, "m": 1},
        192: {"alpha": 0.3, "e_layers": 4, "l1_weight": 0.0, "learning_rate": 0.009, "m": 1},
        336: {"alpha": 1.0, "e_layers": 1, "l1_weight": 0.00005, "learning_rate": 0.009, "m": 3},
        720: {"alpha": 0.9, "e_layers": 1, "l1_weight": 0.005, "learning_rate": 0.02, "m": 1},
    },
}


def model_options(backbone: str, dataset: str, horizon: int) -> tuple[Path, Path, dict[str, object]]:
    meta = DATASETS[dataset]
    channels = meta["channels"]
    options: dict[str, object] = {
        "is_training": 1,
        "data_path": meta["file"],
        "data": meta["data"],
        "features": "M",
        "seq_len": 96,
        "pred_len": horizon,
        "enc_in": channels,
        "des": "Exp",
        "itr": 1,
    }

    if backbone == "DLinear":
        workdir, entrypoint = ROOT / "DLinear", Path("run_longExp.py")
        options.update(model="DLinear", seq_len=336)
        options.update(DLINEAR[dataset])
        if dataset == "ETTm2":
            options["learning_rate"] = 0.001 if horizon < 336 else 0.01
    elif backbone == "Transformer":
        workdir, entrypoint = ROOT / "DLinear", Path("run_longExp.py")
        epochs = 3 if dataset == "Traffic" else 2 if dataset == "Weather" else 10
        options.update(model="Transformer", label_len=48, e_layers=2, d_layers=1, factor=3,
                       dec_in=channels, c_out=channels, train_epochs=epochs)
    elif backbone == "PatchTST":
        workdir, entrypoint = ROOT / "PatchTST", Path("run_longExp.py")
        options.update(model="PatchTST", seq_len=336)
        options.update(PATCHTST[dataset])
    elif backbone == "CycleNet":
        workdir, entrypoint = ROOT / "CycleNet", Path("run.py")
        options.update(model="CycleNet", model_type="mlp", train_epochs=30, patience=5)
        options.update(CYCLENET[dataset])
    elif backbone == "iTransformer":
        workdir, entrypoint = ROOT / "iTransformer", Path("run.py")
        options.update(model="iTransformer", dec_in=channels, c_out=channels)
        options.update(ITRANSFORMER[dataset])
        if dataset == "ETTh1":
            size = 256 if horizon < 336 else 512
            options.update(d_model=size, d_ff=size)
    elif backbone == "SimpleTM":
        workdir, entrypoint = ROOT / "SimpleTM", Path("run.py")
        options.update(model="SimpleTM", dec_in=channels, c_out=channels)
        options.update(SIMPLETM_COMMON[dataset])
        options.update(SIMPLETM_HORIZON[dataset][horizon])
    else:
        raise ValueError(backbone)
    return workdir, entrypoint, options


def resolve_data_root(base: Path, dataset: str, *, must_exist: bool) -> Path:
    meta = DATASETS[dataset]
    candidates = (base, base / str(meta["folder"]), base / dataset)
    for candidate in candidates:
        if (candidate / str(meta["file"])).is_file():
            return candidate.resolve()
    if must_exist:
        searched = ", ".join(str(path / str(meta["file"])) for path in candidates)
        raise FileNotFoundError(f"dataset file not found; searched: {searched}")
    return base.resolve()


def command_for(backbone: str, dataset: str, horizon: int, loss: str, seed: int,
                data_root: Path, output_root: Path, *, must_find_data: bool) -> tuple[Path, list[str], Path]:
    workdir, entrypoint, options = model_options(backbone, dataset, horizon)
    run_name = f"{backbone}_{dataset}_{horizon}_{loss}_seed{seed}"
    run_dir = output_root / backbone / dataset / str(horizon) / f"seed{seed}" / loss
    options["root_path"] = str(resolve_data_root(data_root, dataset, must_exist=must_find_data)) + os.sep
    options["model_id"] = run_name
    options["loss"] = loss
    options["random_seed" if backbone in {"DLinear", "Transformer", "PatchTST", "CycleNet"} else "fix_seed"] = seed
    options["checkpoints"] = str(run_dir / "checkpoints") + os.sep
    command = [sys.executable, "-u", str(entrypoint)]
    for key, value in options.items():
        command.extend((f"--{key}", str(value)))
    return workdir, command, run_dir


def selections(value: str, allowed: tuple, cast=str) -> tuple:
    return allowed if value == "all" else (cast(value),)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=(*BACKBONES, "all"))
    parser.add_argument("--loss", default="both", choices=("MSE", "MSSLoss", "both"))
    parser.add_argument("--seed", default="all", choices=(*(str(x) for x in SEEDS), "all"))
    parser.add_argument("--dataset", default="all", choices=(*DATASET_NAMES, "all"))
    parser.add_argument("--horizon", default="all", choices=(*(str(x) for x in HORIZONS), "all"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset",
                        help="shared dataset directory (flat or standard subdirectories)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    backbones = selections(args.backbone, BACKBONES)
    datasets = selections(args.dataset, DATASET_NAMES)
    horizons = selections(args.horizon, HORIZONS, int)
    seeds = selections(args.seed, SEEDS, int)
    losses = ("MSE", "MSSLoss") if args.loss == "both" else (args.loss,)
    failures = 0

    for backbone in backbones:
        for dataset in datasets:
            for horizon in horizons:
                for seed in seeds:
                    for loss in losses:
                        try:
                            workdir, command, run_dir = command_for(
                                backbone, dataset, horizon, loss, seed,
                                args.data_root, args.output_root,
                                must_find_data=not args.dry_run,
                            )
                        except FileNotFoundError as error:
                            print(f"error: {error}", file=sys.stderr)
                            return 2
                        label = f"{backbone}/{dataset}/h{horizon}/seed{seed}/{loss}"
                        print(f"[{label}]", flush=True)
                        print(f"  cd {shlex.quote(str(workdir))} && {shlex.join(command)}", flush=True)
                        if args.dry_run:
                            continue
                        run_dir.mkdir(parents=True, exist_ok=True)
                        env = os.environ.copy()
                        if args.gpu is not None:
                            env["CUDA_VISIBLE_DEVICES"] = args.gpu
                        with (run_dir / "train.log").open("w", encoding="utf-8") as log:
                            process = subprocess.Popen(
                                command, cwd=workdir, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            )
                            assert process.stdout is not None
                            for line in process.stdout:
                                print(line, end="")
                                log.write(line)
                            return_code = process.wait()
                        if return_code:
                            failures += 1
                            print(f"failed ({return_code}): {label}", file=sys.stderr)
                            if not args.keep_going:
                                return return_code
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
