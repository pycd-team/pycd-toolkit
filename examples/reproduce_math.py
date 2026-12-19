"""Train a math model from a per-model Best Hyper Results CSV, offline."""

import argparse
import csv
from math import isfinite
from pathlib import Path

import pandas as pd

from pycd.data.embeddings import MATH_DATASETS
from math_config import MATH_MODELS
from wandb_train_test import main as run

COMMON = dict(
    fold=int,
    seed=int,
    lr=float,
    batch_size=int,
    epochs=int,
    emb_dim=int,
    tf32=int,
)
METRICS = ["test_auc", "test_acc", "test_rmse", "test_doa"]


def read_configs(path, model, dataset, fold=None):
    """Read only model hyperparameters, never paths or metrics from the table."""
    fields = {**COMMON, **MATH_MODELS[model].fields}
    configs = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("dataset") != dataset:
                continue
            try:
                params = {key: cast(row[key]) for key, cast in fields.items()}
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid {model} parameters in {path} for {dataset}: {exc}"
                ) from exc
            if not all(isfinite(v) for v in params.values()):
                raise ValueError(f"Non-finite parameters for {dataset} in {path}")
            if any(params[key] <= 0 for key in ("lr", "batch_size", "epochs", "emb_dim")):
                raise ValueError(f"Expected positive training settings for {dataset} in {path}")
            if params["tf32"] not in (0, 1):
                raise ValueError(f"tf32 must be 0 or 1 in {path}")
            schedule = row.get("lr_schedule", MATH_MODELS[model].csv_schedule)
            if schedule not in MATH_MODELS[model].schedules:
                raise ValueError(f"Invalid lr_schedule for {model} in {path}: {schedule!r}")
            params["lr_schedule"] = schedule
            index = params["fold"]
            if index not in range(5) or index in configs:
                raise ValueError(f"Invalid or duplicate {dataset} fold {index} in {path}")
            configs[index] = dict(model_name=model, dataset=dataset, **params)
    expected = [fold] if fold is not None else list(range(5))
    missing = set(expected) - configs.keys()
    if missing:
        raise ValueError(f"Missing {dataset} folds {sorted(missing)} in {path}")
    return [configs[i] for i in expected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MATH_MODELS, required=True)
    parser.add_argument("--params_csv", type=Path, required=True)
    parser.add_argument("--dataset", choices=MATH_DATASETS, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), help="Default: all five")
    parser.add_argument("--device", help="Default: CUDA if available, else CPU")
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    configs = read_configs(args.params_csv, args.model, args.dataset, args.fold)
    dest = args.out_dir / args.model / args.dataset
    results = []
    for params in configs:
        metrics = run(dict(params, device=args.device, save_dir=str(dest), use_wandb=0, log_test=0))
        row = dict(
            model=args.model,
            dataset=args.dataset,
            fold=params["fold"],
            best_valid_auc=metrics["best_valid_auc"],
            best_epoch=metrics["best_epoch"],
        )
        row.update({k: metrics[k] for k in METRICS})
        results.append(row)
        name = "folds.csv" if args.fold is None else f"fold_{args.fold}.csv"
        pd.DataFrame(results).to_csv(dest / name, index=False)

    if args.fold is None:
        summary = pd.DataFrame(results)[METRICS].agg(["mean", "std"])
        summary.to_csv(dest / "summary.csv", index_label="statistic")
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
