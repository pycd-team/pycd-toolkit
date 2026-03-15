"""
Analysis 4: Q-Matrix Robustness Analysis

Tests model sensitivity to Q-matrix noise by flipping entries at various
rates and retraining. Distinguishes Q-matrix-dependent vs Q-matrix-robust
models.

Uses temporary directories with symlinks — never modifies original data files.

Usage:
    python qmatrix_robustness.py --dataset math2 --models mirt,neuralcdm --noise_rates 0.05,0.1,0.2,0.3
    python qmatrix_robustness.py --dataset math1 --models mirt,neuralcdm --noise_rates 0.1,0.2
"""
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
)

# Models with custom training loops not supported here
SKIP_MODELS = {'icdm', 'scd', 'rcd', 'disengcd'}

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
    """Flip a fraction of Q-matrix entries (0->1 or 1->0).

    Returns:
        noisy_q_matrix: modified copy
        n_flipped: number of entries flipped
    """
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

    # Symlink all files except q_matrix.csv
    for fname in os.listdir(src_dir):
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        if fname == 'q_matrix.csv':
            continue
        if os.path.isdir(src):
            if not os.path.exists(dst):
                os.symlink(src, dst)
        elif not os.path.exists(dst):
            os.symlink(src, dst)

    # Write noisy Q-matrix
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


def plot_robustness_curves(results_by_model, noise_rates, dataset, metric='test_auc'):
    """Plot noise rate vs performance for each model."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    for model, results in results_by_model.items():
        vals = [results.get(nr, np.nan) for nr in noise_rates]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(noise_rates, vals, 'o-', label=model.upper(), color=color,
                linewidth=2, markersize=6)

    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel(metric.replace('test_', '').upper())
    ax.set_title(f'Q-Matrix Robustness ({dataset})')
    ax.legend()
    ax.set_xticks(noise_rates)

    save_figure(fig, f'qmatrix_robustness_{metric}_{dataset}', 'qmatrix_robustness')


def plot_relative_drop(results_by_model, noise_rates, dataset, metric='test_auc'):
    """Plot relative performance drop from baseline (noise_rate=0)."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    for model, results in results_by_model.items():
        baseline = results.get(0.0, np.nan)
        if np.isnan(baseline) or baseline == 0:
            continue
        drops = [(baseline - results.get(nr, np.nan)) / baseline * 100
                 for nr in noise_rates if nr > 0]
        rates = [nr for nr in noise_rates if nr > 0]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(rates, drops, 'o-', label=model.upper(), color=color,
                linewidth=2, markersize=6)

    ax.set_xlabel('Q-Matrix Noise Rate')
    ax.set_ylabel(f'Relative {metric.replace("test_", "").upper()} Drop (%)')
    ax.set_title(f'Performance Degradation under Q-Matrix Noise ({dataset})')
    ax.legend()
    ax.set_xticks([nr for nr in noise_rates if nr > 0])

    save_figure(fig, f'qmatrix_drop_{metric}_{dataset}', 'qmatrix_robustness')


def main():
    parser = argparse.ArgumentParser(description='Q-Matrix Robustness Analysis')
    parser.add_argument('--dataset', type=str, default='math2',
                        help='Dataset name (recommend small datasets: math1, math2)')
    parser.add_argument('--models', type=str, default='mirt,neuralcdm',
                        help='Comma-separated model names')
    parser.add_argument('--noise_rates', type=str, default='0.05,0.1,0.2,0.3',
                        help='Comma-separated noise rates')
    parser.add_argument('--fold', type=int, default=0, help='Fold to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training, only plot from existing results')
    args = parser.parse_args()

    models = args.models.split(',')
    noise_rates = [float(r) for r in args.noise_rates.split(',')]
    all_rates = [0.0] + noise_rates  # Include baseline (no noise)

    q_matrix = load_q_matrix(args.dataset)
    print(f"Q-matrix shape: {q_matrix.shape}, density: {q_matrix.mean():.3f}")
    print(f"Models: {models}, Noise rates: {noise_rates}")

    out = output_dir('qmatrix_robustness')
    results_file = os.path.join(out, f'robustness_results_{args.dataset}.json')

    if args.skip_training and os.path.exists(results_file):
        with open(results_file) as f:
            results_by_model = json.load(f)
        results_by_model = {
            m: {float(k): v for k, v in rates.items()}
            for m, rates in results_by_model.items()
        }
    else:
        results_by_model = {}
        original_data_dir = os.path.join(PROJ_ROOT, 'data', args.dataset)

        with tempfile.TemporaryDirectory(prefix='pycd_qrobust_') as temp_base:
            for model in models:
                if model in SKIP_MODELS:
                    print(f"\nSkipping {model} (custom training loop)")
                    continue

                model_results = {}
                for nr in all_rates:
                    if nr == 0.0:
                        # Baseline: use original data directory directly
                        print(f"\n  {model} baseline (no noise)...")
                        result = train_with_q(
                            args.dataset, model, original_data_dir,
                            args.fold, args.seed, temp_base)
                    else:
                        noisy_q, n_flipped = inject_q_matrix_noise(
                            q_matrix, nr, args.seed)
                        print(f"\n  {model} noise_rate={nr}: "
                              f"flipped {n_flipped}/{q_matrix.size} entries")
                        noisy_dir = create_temp_dataset_with_q(
                            args.dataset, noisy_q, temp_base, f'noise_{nr}')
                        result = train_with_q(
                            args.dataset, model, noisy_dir,
                            args.fold, args.seed, temp_base)

                    if result:
                        model_results[nr] = result.get('test_auc', np.nan)
                        print(f"    AUC = {model_results[nr]:.4f}")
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
        print(f"\nResults saved to {results_file}")

    # Plot
    plot_robustness_curves(results_by_model, all_rates, args.dataset)
    plot_relative_drop(results_by_model, all_rates, args.dataset)

    # Summary table
    df = pd.DataFrame(results_by_model).T
    df.columns = [f'noise_{r}' for r in df.columns]
    print(f"\n{df.round(4)}")
    df.round(4).to_csv(os.path.join(out, f'robustness_table_{args.dataset}.csv'))


if __name__ == '__main__':
    main()
