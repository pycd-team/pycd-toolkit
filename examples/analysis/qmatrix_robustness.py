"""
Analysis 4: Q-Matrix Robustness Analysis

Tests model sensitivity to Q-matrix noise by flipping entries at various
rates and retraining. Distinguishes Q-matrix-dependent vs Q-matrix-robust
models.

Usage:
    python qmatrix_robustness.py --dataset math2 --models mirt,neuralcdm,icdm --noise_rates 0.05,0.1,0.2,0.3
    python qmatrix_robustness.py --dataset math1 --models mirt,neuralcdm --noise_rates 0.1,0.2
"""
import argparse
import os
import sys
import json
import copy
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


def inject_q_matrix_noise(q_matrix, noise_rate, seed=42):
    """Flip a fraction of Q-matrix entries (0→1 or 1→0).

    Args:
        q_matrix: original Q-matrix (n_questions, n_concepts)
        noise_rate: fraction of entries to flip
        seed: random seed

    Returns:
        noisy_q_matrix: modified copy
        n_flipped: number of entries flipped
    """
    rng = np.random.RandomState(seed)
    noisy = q_matrix.copy()
    n_entries = q_matrix.size
    n_flip = int(n_entries * noise_rate)

    # Random positions to flip
    flat_idx = rng.choice(n_entries, n_flip, replace=False)
    rows = flat_idx // q_matrix.shape[1]
    cols = flat_idx % q_matrix.shape[1]

    noisy[rows, cols] = 1.0 - noisy[rows, cols]
    return noisy, n_flip


def save_noisy_q_matrix(noisy_q, dataset, noise_rate, output_base):
    """Save noisy Q-matrix in the same format as the original."""
    out_dir = os.path.join(output_base, f'noise_{noise_rate}')
    os.makedirs(out_dir, exist_ok=True)

    # Save as CSV in the standard format
    rows = []
    for qid in range(noisy_q.shape[0]):
        concepts = np.flatnonzero(noisy_q[qid] != 0).tolist()
        rows.append({'question_id': qid, 'concept_ids': str(concepts)})
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, 'q_matrix.csv')
    df.to_csv(path, index=False)
    return path


def run_training_with_noisy_q(dataset, model_name, noise_rate, noisy_q_path, fold=0, seed=42):
    """Run training with a noisy Q-matrix and return test metrics.

    This imports the training pipeline and overrides the Q-matrix path.
    """
    # Build minimal params for training
    from wandb_train_test import main as train_main

    params = {
        'model_name': model_name,
        'dataset': dataset,
        'fold': fold,
        'seed': seed,
        'epochs': 20,  # Fewer epochs for robustness analysis
        'batch_size': 256,
        'use_wandb': 0,
        'device': 'cuda' if __import__('torch').cuda.is_available() else 'cpu',
        'data_dir': None,
        'save_dir': None,
    }

    # Set default hyperparameters based on model
    if model_name == 'mirt':
        params.update({'lr': 1e-3, 'latent_dim': 32})
    elif model_name == 'neuralcdm':
        params.update({'lr': 1e-3, 'hidden_dims1': 512, 'hidden_dims2': 256, 'dropout': 0.1})
    elif model_name == 'icdm':
        params.update({'lr': 1e-3})
    else:
        params.update({'lr': 1e-3})

    # Override Q-matrix: copy noisy Q-matrix to data dir temporarily
    import shutil
    data_dir = os.path.join(PROJ_ROOT, 'data', dataset)
    original_q = os.path.join(data_dir, 'q_matrix.csv')
    backup_q = os.path.join(data_dir, 'q_matrix_original.csv')

    try:
        # Backup original
        if not os.path.exists(backup_q):
            shutil.copy2(original_q, backup_q)
        # Replace with noisy
        shutil.copy2(noisy_q_path, original_q)
        print(f"  Training {model_name} with noise_rate={noise_rate}...")
        results = train_main(params)
        return results
    except Exception as e:
        print(f"  Error training {model_name}: {e}")
        return None
    finally:
        # Restore original
        if os.path.exists(backup_q):
            shutil.copy2(backup_q, original_q)
            os.remove(backup_q)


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
        # Convert string keys back to float
        results_by_model = {
            m: {float(k): v for k, v in rates.items()}
            for m, rates in results_by_model.items()
        }
    else:
        results_by_model = {}
        noisy_q_dir = os.path.join(out, 'noisy_q_matrices', args.dataset)

        for model in models:
            model_results = {}
            for nr in all_rates:
                if nr == 0.0:
                    # Baseline: train with original Q-matrix
                    print(f"\n  {model} baseline (no noise)...")
                    noisy_q_path = None  # Will use original
                    # Just run normally
                    noisy_q, _ = inject_q_matrix_noise(q_matrix, 0.0, args.seed)
                    path = save_noisy_q_matrix(noisy_q, args.dataset, 0.0, noisy_q_dir)
                else:
                    noisy_q, n_flipped = inject_q_matrix_noise(q_matrix, nr, args.seed)
                    path = save_noisy_q_matrix(noisy_q, args.dataset, nr, noisy_q_dir)
                    print(f"  Noise rate {nr}: flipped {n_flipped}/{q_matrix.size} entries")

                result = run_training_with_noisy_q(
                    args.dataset, model, nr, path, args.fold, args.seed)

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
