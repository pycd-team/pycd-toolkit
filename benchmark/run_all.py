#!/usr/bin/env python
"""Run the full benchmark: all (model, dataset, fold) combinations.

Usage:
    # Run everything
    python benchmark/run_all.py

    # Specific models / datasets / folds
    python benchmark/run_all.py --models neuralcdm,irt --datasets assist2009 --folds 0,1,2

    # Parallel execution (requires joblib)
    python benchmark/run_all.py --parallel 4
"""
import argparse
import os
import sys
import traceback

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from benchmark.config_loader import list_models, list_datasets
from benchmark.run import run_single


def run_all(models: list[str] | None = None,
            datasets: list[str] | None = None,
            folds: list[int] | None = None,
            seed: int = 42,
            results_dir: str = 'results',
            parallel: int = 1):
    """Run all requested (model, dataset, fold) combinations."""
    models = models or list_models()
    datasets = datasets or list_datasets()
    folds = folds if folds is not None else [0, 1, 2, 3, 4]

    combos = [(m, d, f) for m in models for d in datasets for f in folds]
    print(f"Benchmark: {len(combos)} runs "
          f"({len(models)} models × {len(datasets)} datasets × {len(folds)} folds)")

    if parallel > 1:
        try:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=parallel)(
                delayed(_safe_run)(m, d, f, seed, results_dir)
                for m, d, f in combos)
        except ImportError:
            print("joblib not installed, falling back to sequential execution")
            results = [_safe_run(m, d, f, seed, results_dir) for m, d, f in combos]
    else:
        results = [_safe_run(m, d, f, seed, results_dir) for m, d, f in combos]

    # Summary
    succeeded = sum(1 for r in results if r is not None)
    print(f"\nBenchmark complete: {succeeded}/{len(combos)} runs succeeded")
    return results


def _safe_run(model, dataset, fold, seed, results_dir):
    """Run a single experiment, catching and logging errors."""
    try:
        return run_single(model, dataset, fold, seed, results_dir)
    except Exception:
        print(f"\n!!! FAILED: {model}/{dataset}/fold{fold}")
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description='Run full benchmark suite')
    parser.add_argument('--models', type=str, default='all',
                        help='Comma-separated model names, or "all"')
    parser.add_argument('--datasets', type=str, default='all',
                        help='Comma-separated dataset names, or "all"')
    parser.add_argument('--folds', type=str, default='0,1,2,3,4',
                        help='Comma-separated fold indices')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--parallel', type=int, default=1,
                        help='Number of parallel workers (default: 1 = sequential)')
    args = parser.parse_args()

    models = None if args.models == 'all' else args.models.split(',')
    datasets = None if args.datasets == 'all' else args.datasets.split(',')
    folds = [int(f) for f in args.folds.split(',')]

    run_all(models, datasets, folds, args.seed, args.results_dir, args.parallel)


if __name__ == '__main__':
    main()
