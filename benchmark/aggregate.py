#!/usr/bin/env python
"""Aggregate benchmark results into a summary table.

Usage:
    python benchmark/aggregate.py --results_dir results/
    python benchmark/aggregate.py --results_dir results/ --latex
"""
import argparse
import json
import os
import sys

import numpy as np

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

METRIC_NAMES = ['auc', 'accuracy', 'rmse', 'doa']


def collect_results(results_dir: str) -> dict:
    """
    Walk results_dir and collect all fold_*.json files.
    Returns {(model, dataset): [metrics_dict, ...]}.
    """
    results_dir = os.path.join(_PROJ_ROOT, results_dir)
    grouped = {}
    if not os.path.isdir(results_dir):
        print(f"Results directory not found: {results_dir}")
        return grouped

    for model_name in sorted(os.listdir(results_dir)):
        model_dir = os.path.join(results_dir, model_name)
        if not os.path.isdir(model_dir):
            continue
        for dataset_name in sorted(os.listdir(model_dir)):
            ds_dir = os.path.join(model_dir, dataset_name)
            if not os.path.isdir(ds_dir):
                continue
            key = (model_name, dataset_name)
            grouped[key] = []
            for fname in sorted(os.listdir(ds_dir)):
                if fname.startswith('fold_') and fname.endswith('.json'):
                    with open(os.path.join(ds_dir, fname)) as f:
                        data = json.load(f)
                    grouped[key].append(data.get('metrics', {}))
    return grouped


def build_table(grouped: dict) -> str:
    """Build a human-readable table of mean±std across folds."""
    if not grouped:
        return "No results found."

    # Determine all datasets
    datasets = sorted({ds for _, ds in grouped.keys()})
    models = sorted({m for m, _ in grouped.keys()})

    lines = []
    header = f"{'Model':<14}"
    for ds in datasets:
        for m in METRIC_NAMES:
            header += f"  {ds}/{m:>8}"
    lines.append(header)
    lines.append('-' * len(header))

    for model in models:
        row = f"{model:<14}"
        for ds in datasets:
            folds_data = grouped.get((model, ds), [])
            if not folds_data:
                for _ in METRIC_NAMES:
                    row += f"  {'---':>17}"
                continue
            for metric in METRIC_NAMES:
                vals = [fd.get(metric, float('nan')) for fd in folds_data]
                vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
                if vals:
                    mean = np.mean(vals)
                    std = np.std(vals)
                    row += f"  {mean:.4f}±{std:.4f}"
                else:
                    row += f"  {'---':>17}"
        lines.append(row)

    return '\n'.join(lines)


def build_latex(grouped: dict) -> str:
    """Build a LaTeX table of mean±std across folds."""
    if not grouped:
        return "% No results"

    datasets = sorted({ds for _, ds in grouped.keys()})
    models = sorted({m for m, _ in grouped.keys()})

    n_metric_cols = len(datasets) * len(METRIC_NAMES)
    col_spec = 'l' + 'c' * n_metric_cols

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Benchmark Results (mean $\pm$ std across folds)}',
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\toprule',
    ]

    # Header row 1: dataset groups
    header1 = 'Model'
    for ds in datasets:
        header1 += f' & \\multicolumn{{{len(METRIC_NAMES)}}}{{c}}{{{ds}}}'
    header1 += r' \\'
    lines.append(header1)

    # Header row 2: metrics
    header2 = ''
    for _ in datasets:
        for m in METRIC_NAMES:
            header2 += f' & {m.upper()}'
    header2 += r' \\'
    lines.append(header2)
    lines.append(r'\midrule')

    for model in models:
        row = model.replace('_', r'\_')
        for ds in datasets:
            folds_data = grouped.get((model, ds), [])
            for metric in METRIC_NAMES:
                if not folds_data:
                    row += ' & ---'
                    continue
                vals = [fd.get(metric, float('nan')) for fd in folds_data]
                vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
                if vals:
                    mean = np.mean(vals)
                    std = np.std(vals)
                    row += f' & {mean:.4f}$\\pm${std:.4f}'
                else:
                    row += ' & ---'
        row += r' \\'
        lines.append(row)

    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Aggregate benchmark results')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--latex', action='store_true',
                        help='Also print a LaTeX table')
    parser.add_argument('--output', type=str, default=None,
                        help='Write table to this file')
    args = parser.parse_args()

    grouped = collect_results(args.results_dir)
    table = build_table(grouped)
    print(table)

    if args.latex:
        latex = build_latex(grouped)
        print('\n' + latex)

    if args.output:
        out_path = os.path.join(_PROJ_ROOT, args.output)
        with open(out_path, 'w') as f:
            f.write(table)
            if args.latex:
                f.write('\n\n')
                f.write(build_latex(grouped))
        print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
