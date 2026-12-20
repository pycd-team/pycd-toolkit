"""Run a small five-fold parameter grid locally without a tracking service."""

import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def combinations(grid):
    reserved = {"model_name", "dataset", "fold", "use_wandb", "log_test", "save_dir"}
    if not isinstance(grid, dict):
        raise ValueError("Use a JSON object mapping model parameters to lists of values.")
    for key, values in grid.items():
        # argparse accepts long option prefixes. Reserve these too, so a grid
        # cannot change the run directory, enable tracking or skip a fold.
        if not key.isidentifier() or any(name.startswith(key) for name in reserved):
            raise ValueError(f"Invalid or reserved grid parameter: {key!r}")
        if not isinstance(values, list) or not values or any(
                not isinstance(v, (str, int, float)) or isinstance(v, bool) or
                (isinstance(v, float) and not math.isfinite(v)) for v in values):
            raise ValueError(f"Expected a nonempty list of numbers or strings for {key!r}")
    return ([f"--{key}={value}" for key, value in zip(grid, values)]
            for values in itertools.product(*grid.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="neuralcdm",
                        choices=sorted(p.stem[8:] for p in HERE.glob("example_*.py")))
    parser.add_argument("--dataset", default="math1")
    parser.add_argument("--grid", type=json.loads, default={},
                        help='JSON object with candidate lists, e.g. \'{"lr":[0.001,0.005]}\'')
    parser.add_argument("--protocol", choices=["per_fold", "mean_over_folds"], default="per_fold")
    parser.add_argument("--out_dir", required=True, type=Path, help="New directory for this experiment")
    args = parser.parse_args()
    target = args.out_dir.resolve()
    runs = target / "runs"
    try:
        configurations = combinations(args.grid)
    except ValueError as exc:
        parser.error(str(exc))
    count = math.prod(len(values) for values in args.grid.values())
    try:
        target.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Choose a new --out_dir to avoid mixing experiments with {target}")
    for index, options in enumerate(configurations):
        for fold in range(5):
            print(f"[{5 * index + fold + 1}/{5 * count}] {args.model} on {args.dataset}, "
                  f"fold {fold} {' '.join(options)}", flush=True)
            subprocess.run([
                sys.executable, str(HERE / f"example_{args.model}.py"), *options,
                "--dataset", args.dataset, "--fold", str(fold), "--save_dir", str(runs),
                "--use_wandb", "0", "--log_test", "0",
            ], check=True)

    subprocess.run([
        sys.executable, str(HERE / "select_and_report.py"), "--runs_dir", str(runs),
        "--protocol", args.protocol, "--require_complete", "--out_dir", str(target),
    ], check=True)


if __name__ == "__main__":
    main()
