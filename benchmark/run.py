#!/usr/bin/env python
"""Run a single (model, dataset, fold) benchmark experiment.

Usage:
    python benchmark/run.py --model neuralcdm --dataset assist2009 --fold 0
    python benchmark/run.py --model rcd --dataset assist2017 --fold 2 --seed 3407
    python benchmark/run.py --model irt --dataset assist2009 --fold 0 --lr 0.0005
"""
import argparse
import os
import sys
import time

# Ensure project root is on path
_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from pycd.preprocess.utils import set_seed
from benchmark.config_loader import build_params
from benchmark.runners import get_runner
from benchmark.runners.base import ModelRunner


def run_single(model_name: str, dataset_name: str, fold: int = 0,
               seed: int = 42, results_dir: str = 'results',
               overrides: dict | None = None) -> dict:
    """Run one experiment and return the test-set metrics dict."""
    params = build_params(model_name, dataset_name, fold=fold,
                          seed=seed, overrides=overrides)
    set_seed(seed)

    runner_cls = get_runner(model_name)
    runner = runner_cls(params)

    print(f"=== {model_name} / {dataset_name} / fold {fold} / seed {seed} ===")
    print("Setting up...")
    runner.setup()

    print("Training...")
    t0 = time.time()
    train_result = runner.train()
    train_time = time.time() - t0
    print(f"Training done in {train_time:.1f}s  "
          f"(best_valid={train_result.get('best_valid_metric'):.4f} "
          f"@ epoch {train_result.get('best_epoch')})")

    print("Evaluating on test set...")
    test_result = runner.evaluate()
    print(f"Test results: {test_result}")

    results_dir = os.path.join(_PROJ_ROOT, results_dir)
    ModelRunner.save_result(results_dir, model_name, dataset_name,
                            fold, test_result, params, train_time)
    return test_result


def main():
    parser = argparse.ArgumentParser(description='Run a single benchmark experiment')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (e.g. neuralcdm, irt, rcd)')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (e.g. assist2009, assist2017)')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--results_dir', type=str, default='results')
    # Allow arbitrary overrides as key=value pairs
    parser.add_argument('--override', nargs='*', default=[],
                        help='Override params as key=value, e.g. --override lr=0.001 epochs=50')
    args = parser.parse_args()

    overrides = {}
    for kv in args.override:
        k, v = kv.split('=', 1)
        # Try to parse numeric values
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        overrides[k] = v

    run_single(args.model, args.dataset, args.fold, args.seed,
               args.results_dir, overrides or None)


if __name__ == '__main__':
    main()
