"""
Analysis 4: Q-Matrix Robustness Analysis

Tests model sensitivity to Q-matrix noise by flipping entries at various
rates and retraining.

Usage:
    python qmatrix_robustness.py --dataset math2 --models mirt,neuralcdm --noise_rates 0.05,0.1,0.2,0.3
    python qmatrix_robustness.py --dataset all   # 3 subplots + per-dataset
    python qmatrix_robustness.py --dataset all --skip_training   # plot combined from existing JSONs
"""
ALL_DATASETS = ['math1', 'math2', 'assist2009']
DATASET_MODELS = {
    'math1': ['mirt', 'neuralcdm', 'icdm'],
    'math2': ['irt', 'neuralcdm', 'icdm'],
    'assist2009': ['mirt', 'neuralcdm', 'icdm'],
}

import argparse
import os
import sys
import json
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.dirname(SCRIPT_DIR)
PROJ_ROOT = os.path.dirname(EXAMPLES_DIR)
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)

from analysis_utils import (
    setup_paper_style, save_figure, output_dir,
    load_q_matrix, get_model_family, FAMILY_COLORS,
    dataset_label,
)

# Models with custom training loops not supported here
SKIP_MODELS = {'scd', 'rcd', 'disengcd'}

# Default hyperparameters per model
MODEL_DEFAULTS = {
    'irt': {'lr': 1e-3, 'batch_size': 128, 'epochs': 20, 'value_range': 10, 'a_range': 2},
    'mirt': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20, 'latent_dim': 10, 'a_range': 1},
    'dina': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20},
    'neuralcdm': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20,
                  'hidden_dims1': 512, 'hidden_dims2': 256,
                  'dropout1': 0.5, 'dropout2': 0.5},
    'kancd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20},
    'kscd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20},
    'orcdf': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20},
    'hypercdm': {'lr': 1e-3, 'batch_size': 256, 'epochs': 20},
}


def inject_q_matrix_noise(q_matrix, noise_rate, seed=42):
    """Flip a fraction of Q-matrix entries (0->1 or 1->0)."""
    rng = np.random.RandomState(seed)
    noisy = q_matrix.copy()
    n_entries = q_matrix.size
    n_flip = int(n_entries * noise_rate)

    flat_idx = rng.choice(n_entries, n_flip, replace=False)
    rows = flat_idx // q_matrix.shape[1]
    cols = flat_idx % q_matrix.shape[1]

    noisy[rows, cols] = 1.0 - noisy[rows, cols]
    return noisy, n_flip


def save_noisy_q_matrix_csv(noisy_q, path):
    """Save noisy Q-matrix in the standard CSV format."""
    rows = []
    for qid in range(noisy_q.shape[0]):
        concepts = np.flatnonzero(noisy_q[qid] != 0).tolist()
        rows.append({'question_id': qid, 'concept_ids': str(concepts)})
    pd.DataFrame(rows).to_csv(path, index=False)


def create_temp_dataset_with_q(dataset, noisy_q, temp_base, tag):
    """Create a temp dataset directory with noisy Q-matrix + symlinks to other files."""
    src_dir = os.path.join(PROJ_ROOT, 'data', dataset)
    dst_dir = os.path.join(temp_base, f'{dataset}_{tag}')
    os.makedirs(dst_dir, exist_ok=True)

    for fname in os.listdir(src_dir):
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        if fname == 'q_matrix.csv':
            continue
        if not os.path.exists(dst):
            os.symlink(src, dst)

    save_noisy_q_matrix_csv(noisy_q, os.path.join(dst_dir, 'q_matrix.csv'))
    return dst_dir


def train_with_q(dataset, model_name, data_dir, fold=0, seed=42, temp_base=None):
    """Train a model using data from data_dir. Returns test metrics dict or None."""
    if model_name in SKIP_MODELS:
        print(f"  Skipping {model_name} (custom training loop)")
        return None

    from wandb_train_test import main as train_main

    defaults = MODEL_DEFAULTS.get(model_name, {'lr': 1e-3, 'batch_size': 256, 'epochs': 20})
    params = {
        'model_name': model_name,
        'dataset': dataset,
        'data_dir': data_dir,
        'base_dir': os.path.dirname(data_dir),
        'fold': fold,
        'seed': seed,
        'use_wandb': 0,
        'device': None,
    }
    if temp_base:
        params['save_dir'] = os.path.join(temp_base, 'model_save', model_name)
    params.update(defaults)

    try:
        results = train_main(params)
        return results
    except Exception as e:
        print(f"  Error training {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


def _draw_robustness_ax(ax, results_by_model, noise_rates, title):
    """Draw robustness curves on ax (for subplot)."""
    for model, results in results_by_model.items():
        vals = [results.get(nr, np.nan) for nr in noise_rates]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(noise_rates, vals, 'o-', label=model.upper(), color=color,
                linewidth=2, markersize=5)
    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel('AUC')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.set_xticks(noise_rates)


def plot_robustness_curves(results_by_model, noise_rates, dataset, metric='test_auc'):
    """Plot noise rate vs performance for each model."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    _draw_robustness_ax(ax, results_by_model, noise_rates, f'Q-Matrix Robustness ({dataset})')
    ax.set_ylabel(metric.replace('test_', '').upper())
    save_figure(fig, f'qmatrix_robustness_{metric}_{dataset}', 'qmatrix_robustness')


def plot_robustness_combined(per_dataset_data, noise_rates):
    """One figure with 3 subplots: robustness curves per dataset."""
    if not per_dataset_data:
        return
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (dataset, results_by_model) in zip(axes, per_dataset_data):
        _draw_robustness_ax(ax, results_by_model, noise_rates, dataset.upper())
    for ax in axes[len(per_dataset_data):]:
        ax.set_visible(False)
    fig.suptitle('Q-Matrix Robustness', fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, 'qmatrix_robustness_test_auc_all', 'qmatrix_robustness')


def _draw_drop_ax(ax, results_by_model, noise_rates, title):
    """Draw relative drop on ax (for subplot)."""
    rates = [nr for nr in noise_rates if nr > 0]
    for model, results in results_by_model.items():
        baseline = results.get(0.0, np.nan)
        if np.isnan(baseline) or baseline == 0:
            continue
        drops = [(baseline - results.get(nr, np.nan)) / baseline * 100 for nr in rates]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(rates, drops, 'o-', label=model.upper(), color=color, linewidth=2, markersize=5)
    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel('Relative AUC Drop (%)')
    ax.set_title(title)
    ax.legend(fontsize=8)
    if rates:
        ax.set_xticks(rates)


def plot_relative_drop(results_by_model, noise_rates, dataset, metric='test_auc'):
    """Plot relative performance drop from baseline (noise_rate=0)."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    _draw_drop_ax(ax, results_by_model, noise_rates,
                  f'Performance Degradation under Q-Matrix Noise ({dataset})')
    ax.set_ylabel(f'Relative {metric.replace("test_", "").upper()} Drop (%)')
    save_figure(fig, f'qmatrix_drop_{metric}_{dataset}', 'qmatrix_robustness')


def plot_drop_combined(per_dataset_data, noise_rates):
    """One figure with 3 subplots: relative drop per dataset."""
    if not per_dataset_data:
        return
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (dataset, results_by_model) in zip(axes, per_dataset_data):
        _draw_drop_ax(ax, results_by_model, noise_rates, dataset.upper())
    for ax in axes[len(per_dataset_data):]:
        ax.set_visible(False)
    fig.suptitle('Performance Degradation under Q-Matrix Noise', fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, 'qmatrix_drop_test_auc_all', 'qmatrix_robustness')


def main():
    parser = argparse.ArgumentParser(description='Q-Matrix Robustness Analysis')
    parser.add_argument('--dataset', type=str, default='math2',
                        help='Dataset name or "all" for combined figures')
    parser.add_argument('--models', type=str, default='mirt,neuralcdm',
                        help='Comma-separated model names')
    parser.add_argument('--noise_rates', type=str, default='0.05,0.1,0.2,0.3',
                        help='Comma-separated noise rates')
    parser.add_argument('--fold', type=int, default=0, help='Fold to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training, only plot from existing results')
    args = parser.parse_args()

    noise_rates = [float(r) for r in args.noise_rates.split(',')]
    all_rates = [0.0] + noise_rates
    out = output_dir('qmatrix_robustness')

    if args.dataset.lower() == 'all':
        per_dataset_data = []
        if args.skip_training:
            for ds in ALL_DATASETS:
                results_file = os.path.join(out, f'robustness_results_{ds}.json')
                if os.path.exists(results_file):
                    with open(results_file) as f:
                        loaded = json.load(f)
                    results_by_model = {
                        m: {float(k): v for k, v in rates.items()}
                        for m, rates in loaded.items()
                    }
                    per_dataset_data.append((ds, results_by_model))
            if not per_dataset_data:
                print("No robustness_results_*.json found. Run per-dataset first.")
                sys.exit(1)
            print(f"Loaded {len(per_dataset_data)} dataset(s), generating combined figures.")
        else:
            for ds in ALL_DATASETS:
                models = DATASET_MODELS[ds]
                print(f"\n=== Q-Matrix Robustness / {ds} (models: {models}) ===")
                q_matrix = load_q_matrix(ds)
                results_file = os.path.join(out, f'robustness_results_{ds}.json')
                if args.skip_training and os.path.exists(results_file):
                    with open(results_file) as f:
                        loaded = json.load(f)
                    results_by_model = {
                        m: {float(k): v for k, v in rates.items()}
                        for m, rates in loaded.items()
                    }
                else:
                    results_by_model = {}
                    original_data_dir = os.path.join(PROJ_ROOT, 'data', ds)
                    with tempfile.TemporaryDirectory(prefix='pycd_qrobust_') as temp_base:
                        for model in models:
                            if model in SKIP_MODELS:
                                continue
                            model_results = {}
                            for nr in all_rates:
                                if nr == 0.0:
                                    result = train_with_q(ds, model, original_data_dir,
                                                          args.fold, args.seed, temp_base)
                                else:
                                    noisy_q, _ = inject_q_matrix_noise(q_matrix, nr, args.seed)
                                    noisy_dir = create_temp_dataset_with_q(
                                        ds, noisy_q, temp_base, f'noise_{nr}')
                                    result = train_with_q(ds, model, noisy_dir,
                                                           args.fold, args.seed, temp_base)
                                if result:
                                    model_results[nr] = result.get('test_auc', np.nan)
                                else:
                                    model_results[nr] = np.nan
                            results_by_model[model] = model_results
                    with open(results_file, 'w') as f:
                        json.dump({m: {str(k): v for k, v in rates.items()}
                                   for m, rates in results_by_model.items()}, f, indent=2)
                per_dataset_data.append((ds, results_by_model))
                plot_robustness_curves(results_by_model, all_rates, ds)
                plot_relative_drop(results_by_model, all_rates, ds)
                pd.DataFrame(results_by_model).T.round(4).to_csv(
                    os.path.join(out, f'robustness_table_{ds}.csv'))
        if per_dataset_data:
            plot_robustness_combined(per_dataset_data, all_rates)
            plot_drop_combined(per_dataset_data, all_rates)
        return

    models = args.models.split(',')
    q_matrix = load_q_matrix(args.dataset)
    print(f"Q-matrix shape: {q_matrix.shape}, density: {q_matrix.mean():.3f}")
    print(f"Models: {models}, Noise rates: {noise_rates}")

    results_file = os.path.join(out, f'robustness_results_{args.dataset}.json')

    if args.skip_training and os.path.exists(results_file):
        with open(results_file) as f:
            loaded = json.load(f)
        results_by_model = {
            m: {float(k): v for k, v in rates.items()}
            for m, rates in loaded.items()
        }
    else:
        results_by_model = {}
        original_data_dir = os.path.join(PROJ_ROOT, 'data', dataset)

        with tempfile.TemporaryDirectory(prefix='pycd_qrobust_') as temp_base:
            for model in models:
                if model in SKIP_MODELS:
                    print(f"\n  Skipping {model} (custom training loop)")
                    continue

                model_results = {}
                for nr in all_rates:
                    if nr == 0.0:
                        print(f"\n    {model} baseline (no noise)...")
                        result = train_with_q(
                            dataset, model, original_data_dir, fold, seed, temp_base)
                    else:
                        noisy_q, n_flipped = inject_q_matrix_noise(q_matrix, nr, seed)
                        print(f"\n    {model} noise_rate={nr}: "
                              f"flipped {n_flipped}/{q_matrix.size} entries")
                        noisy_dir = create_temp_dataset_with_q(
                            dataset, noisy_q, temp_base, f'noise_{nr}')
                        result = train_with_q(
                            dataset, model, noisy_dir, fold, seed, temp_base)

                    if result:
                        model_results[nr] = result.get('test_auc', np.nan)
                        print(f"      AUC = {model_results[nr]:.4f}")
                    else:
                        model_results[nr] = np.nan

                results_by_model[model] = model_results

        # Save results
        serializable = {
            m: {str(k): v for k, v in rates.items()}
            for m, rates in results_by_model.items()
        }
        with open(results_file, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"\n  Results saved to {results_file}")

    # Save CSV
    df = pd.DataFrame(results_by_model).T
    df.columns = [f'noise_{r}' for r in df.columns]
    print(f"\n[{dataset}]\n{df.round(4)}")
    df.round(4).to_csv(os.path.join(out, f'robustness_table_{dataset}.csv'))

    return results_by_model


def plot_robustness_subplot(ax, results_by_model, all_rates, dataset):
    """Plot noise rate vs performance on the given axes."""
    for model, results in results_by_model.items():
        vals = [results.get(nr, np.nan) for nr in all_rates]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(all_rates, vals, 'o-', label=model.upper(), color=color,
                linewidth=2, markersize=6)

    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel('AUC')
    ax.set_title(dataset_label(dataset))
    ax.set_xticks(all_rates)


def plot_drop_subplot(ax, results_by_model, all_rates, dataset):
    """Plot relative performance drop from baseline on the given axes."""
    rates_nonzero = [nr for nr in all_rates if nr > 0]
    for model, results in results_by_model.items():
        baseline = results.get(0.0, np.nan)
        if np.isnan(baseline) or baseline == 0:
            continue
        drops = [(baseline - results.get(nr, np.nan)) / baseline * 100
                 for nr in rates_nonzero]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(rates_nonzero, drops, 'o-', label=model.upper(), color=color,
                linewidth=2, markersize=6)

    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel('Relative AUC Drop (%)')
    ax.set_title(dataset_label(dataset))
    ax.set_xticks(rates_nonzero)


def main():
    parser = argparse.ArgumentParser(description='Q-Matrix Robustness Analysis')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Single dataset name (legacy, prefer --datasets)')
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated dataset names')
    parser.add_argument('--models', type=str, default='mirt,neuralcdm',
                        help='Comma-separated model names')
    parser.add_argument('--noise_rates', type=str, default='0.05,0.1,0.2,0.3',
                        help='Comma-separated noise rates')
    parser.add_argument('--fold', type=int, default=0, help='Fold to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training, only plot from existing results')
    args = parser.parse_args()

    # Resolve datasets
    if args.datasets:
        datasets = args.datasets.split(',')
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ['math2']

    models = args.models.split(',')
    noise_rates = [float(r) for r in args.noise_rates.split(',')]
    all_rates = [0.0] + noise_rates

    print(f"Datasets: {datasets}, Models: {models}, Noise rates: {noise_rates}")

    out = output_dir('qmatrix_robustness')

    # Run each dataset
    ds_results = {}
    for ds in datasets:
        ds_results[ds] = run_one_dataset(
            ds, models, noise_rates, all_rates,
            args.fold, args.seed, args.skip_training, out)

    valid_datasets = [ds for ds in datasets if ds_results[ds]]
    if not valid_datasets:
        print("No valid results. Check training.")
        return
    n_valid = len(valid_datasets)

    # ── Figure 1: Robustness curves ──────────────────────────────────────
    setup_paper_style()
    fig, axes = plt.subplots(1, n_valid, figsize=(5 * n_valid, 5), squeeze=False)
    for col, ds in enumerate(valid_datasets):
        plot_robustness_subplot(axes[0, col], ds_results[ds], all_rates, ds)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=len(lbls),
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle('Q-Matrix Robustness', y=1.10, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'qmatrix_robustness_test_auc', 'qmatrix_robustness')

    # ── Figure 2: Relative drop ──────────────────────────────────────────
    setup_paper_style()
    fig, axes = plt.subplots(1, n_valid, figsize=(5 * n_valid, 5), squeeze=False)
    for col, ds in enumerate(valid_datasets):
        plot_drop_subplot(axes[0, col], ds_results[ds], all_rates, ds)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=len(lbls),
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle('Performance Degradation under Q-Matrix Noise', y=1.10, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'qmatrix_drop_test_auc', 'qmatrix_robustness')


if __name__ == '__main__':
    main()
