"""
Analysis 2: Training Data Scaling / Sample Efficiency

Subsamples training data at different ratios (by student) and measures how
model performance degrades. Reveals which models are data-hungry vs sample-efficient.

Usage:
    python data_scaling.py --dataset math1 --models mirt,neuralcdm,kancd
    python data_scaling.py --dataset math2 --ratios 0.2,0.4,0.6,0.8,1.0
    python data_scaling.py --dataset math1 --skip_training --results_dir /path/to/results
"""
import argparse
import os
import sys
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, FAMILY_COLORS, get_model_family,
    generate_latex_table, PROJ_ROOT, EXAMPLES_DIR,
)

# Models with custom training loops that are hard to subsample cleanly
SKIP_MODELS = {'icdm', 'scd', 'rcd', 'disengcd'}

DEFAULT_RATIOS = [0.2, 0.4, 0.6, 0.8, 1.0]

# Default hyperparameters per model (matching example scripts)
MODEL_DEFAULTS = {
    'irt': {'lr': 1e-3, 'batch_size': 128, 'epochs': 30, 'value_range': 10, 'a_range': 2},
    'mirt': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30, 'latent_dim': 10, 'a_range': 1},
    'dina': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'neuralcdm': {'lr': 2e-3, 'batch_size': 256, 'epochs': 30,
                  'hidden_dims1': 512, 'hidden_dims2': 256,
                  'dropout1': 0.5, 'dropout2': 0.5},
    'kancd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'kscd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'rcd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'orcdf': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'hypercdm': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
    'disengcd': {'lr': 1e-3, 'batch_size': 256, 'epochs': 30},
}


def subsample_train_data(train_df, ratio, seed=42):
    """Subsample training data by students, keeping complete interaction sequences."""
    rng = np.random.RandomState(seed)
    all_users = train_df['user_id'].unique()
    n_sample = max(1, int(len(all_users) * ratio))
    sampled_users = rng.choice(all_users, size=n_sample, replace=False)
    return train_df[train_df['user_id'].isin(sampled_users)].copy()


def create_temp_dataset(dataset, train_df_sub, temp_base):
    """Create a temporary dataset directory with subsampled training data."""
    src_dir = os.path.join(PROJ_ROOT, 'data', dataset)
    dst_dir = os.path.join(temp_base, dataset)
    os.makedirs(dst_dir, exist_ok=True)

    # Symlink all files except train_valid.csv
    for fname in os.listdir(src_dir):
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        if fname == 'train_valid.csv':
            continue
        if not os.path.exists(dst):
            os.symlink(src, dst)

    # Write subsampled train_valid.csv
    train_df_sub.to_csv(os.path.join(dst_dir, 'train_valid.csv'), index=False)

    # For models needing graph dir, symlink it too
    graph_dir = os.path.join(src_dir, 'graph')
    dst_graph = os.path.join(dst_dir, 'graph')
    if os.path.isdir(graph_dir) and not os.path.exists(dst_graph):
        os.symlink(graph_dir, dst_graph)

    return dst_dir


def train_single(model_name, dataset, ratio, fold, temp_base, seed=42):
    """Train a single model on subsampled data, return test metrics."""
    # Import training pipeline
    sys.path.insert(0, EXAMPLES_DIR)
    from wandb_train_test import main as train_main

    train_csv = os.path.join(PROJ_ROOT, 'data', dataset, 'train_valid.csv')
    train_df = pd.read_csv(train_csv)

    if ratio < 1.0:
        train_sub = subsample_train_data(train_df, ratio, seed=seed)
        dst_dir = create_temp_dataset(dataset, train_sub, temp_base)
    else:
        dst_dir = os.path.join(PROJ_ROOT, 'data', dataset)

    n_students = train_df['user_id'].nunique() if ratio >= 1.0 else \
        train_sub['user_id'].nunique()

    defaults = MODEL_DEFAULTS.get(model_name, {'lr': 1e-3, 'batch_size': 256, 'epochs': 30})
    params = {
        'model_name': model_name,
        'dataset': dataset,
        'data_dir': dst_dir,
        'base_dir': os.path.dirname(dst_dir),
        'fold': fold,
        'seed': seed,
        'use_wandb': 0,
        'save_dir': os.path.join(temp_base, 'model_save', model_name),
        'device': None,  # auto-detect
    }
    params.update(defaults)

    print(f"\n{'='*60}")
    print(f"Training {model_name} on {dataset} with {ratio*100:.0f}% data "
          f"({n_students} students)")
    print(f"{'='*60}")

    try:
        results = train_main(params)
        if results is None:
            return None
        return {
            'model': model_name,
            'ratio': ratio,
            'n_students': n_students,
            'test_auc': results['test_auc'],
            'test_acc': results.get('test_acc', np.nan),
            'test_rmse': results.get('test_rmse', np.nan),
            'test_doa': results.get('test_doa', np.nan),
        }
    except Exception as e:
        print(f"ERROR training {model_name} at ratio {ratio}: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_scaling_experiment(dataset, models, ratios, fold=0, seed=42):
    """Run the full scaling experiment: train each model at each ratio."""
    all_results = []

    with tempfile.TemporaryDirectory(prefix='pycd_scaling_') as temp_base:
        for model in models:
            if model in SKIP_MODELS:
                print(f"Skipping {model} (custom training loop, not supported)")
                continue
            for ratio in ratios:
                result = train_single(model, dataset, ratio, fold, temp_base, seed)
                if result:
                    all_results.append(result)

    return pd.DataFrame(all_results)


def load_existing_results(dataset):
    """Load previously saved scaling results."""
    out = output_dir('data_scaling')
    path = os.path.join(out, f'scaling_results_{dataset}.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def plot_learning_curves(results_df, dataset, metric='test_auc'):
    """Plot learning curves: x=data ratio, y=metric, one line per model."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    models = results_df['model'].unique()
    for model in sorted(models):
        sub = results_df[results_df['model'] == model].sort_values('ratio')
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.plot(sub['ratio'] * 100, sub[metric],
                marker='o', linewidth=2, markersize=6,
                color=color, label=model.upper())

    ax.set_xlabel('Training Data (%)')
    ax.set_ylabel(metric.replace('test_', '').upper())
    ax.set_title(f'Sample Efficiency — {metric.replace("test_", "").upper()} ({dataset})')
    ax.set_xticks([r * 100 for r in sorted(results_df['ratio'].unique())])
    ax.legend(loc='lower right')
    ax.set_xlim(10, 105)

    save_figure(fig, f'learning_curve_{metric}_{dataset}', 'data_scaling')


def plot_retention_heatmap(results_df, dataset, metric='test_auc'):
    """Heatmap of performance retention: (metric at ratio) / (metric at 100%)."""
    setup_paper_style()

    pivot = results_df.pivot(index='model', columns='ratio', values=metric)
    if 1.0 not in pivot.columns:
        print("No 100% ratio data, skipping retention heatmap")
        return

    baseline = pivot[1.0]
    if (baseline == 0).any():
        print(f"Warning: zero baseline AUC for {baseline[baseline == 0].index.tolist()}, skipping")
        pivot = pivot[baseline != 0]
        baseline = pivot[1.0]
    retention = pivot.div(baseline, axis=0)

    fig, ax = plt.subplots(figsize=(8, max(3, len(retention) * 0.5)))
    im = ax.imshow(retention.values, aspect='auto', cmap='RdYlGn',
                   vmin=0.85, vmax=1.02)

    ax.set_yticks(range(len(retention)))
    ax.set_yticklabels([m.upper() for m in retention.index])
    ax.set_xticks(range(len(retention.columns)))
    ax.set_xticklabels([f'{int(r*100)}%' for r in retention.columns])
    ax.set_xlabel('Training Data Ratio')
    ax.set_title(f'Performance Retention ({metric.replace("test_", "").upper()}, {dataset})')

    # Annotate cells
    for i in range(len(retention)):
        for j in range(len(retention.columns)):
            val = retention.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2%}', ha='center', va='center',
                        fontsize=9, color='black' if val > 0.9 else 'white')

    plt.colorbar(im, ax=ax, shrink=0.8, label='Retention')
    save_figure(fig, f'retention_{metric}_{dataset}', 'data_scaling')


def main():
    parser = argparse.ArgumentParser(description='Training Data Scaling Analysis')
    add_common_args(parser)
    parser.add_argument('--ratios', type=str, default='0.2,0.4,0.6,0.8,1.0',
                        help='Comma-separated data ratios (default: 0.2,0.4,0.6,0.8,1.0)')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training, only plot from saved results')
    args = parser.parse_args()

    ratios = [float(r) for r in args.ratios.split(',')]
    folds = [int(f) for f in args.folds.split(',')]
    fold = folds[0]  # Use single fold for scaling (already expensive)

    if args.skip_training:
        results_df = load_existing_results(args.dataset)
        if results_df is None:
            print("No saved results found. Run without --skip_training first.")
            sys.exit(1)
        # Filter to requested models if specified
        if args.models:
            models = args.models.split(',')
            results_df = results_df[results_df['model'].isin(models)]
    else:
        if args.models:
            models = args.models.split(',')
        else:
            # Default to standard CDM models (skip complex graph models for speed)
            models = ['irt', 'mirt', 'dina', 'neuralcdm', 'kancd', 'kscd']
            print(f"No models specified, using defaults: {models}")

        results_df = run_scaling_experiment(args.dataset, models, ratios, fold)

        if results_df.empty:
            print("No results collected. Check training errors above.")
            sys.exit(1)

        # Save raw results
        out = output_dir('data_scaling')
        results_df.to_csv(os.path.join(out, f'scaling_results_{args.dataset}.csv'), index=False)
        print(f"\nSaved results to {out}/scaling_results_{args.dataset}.csv")

    # Generate plots
    print("\n=== Generating plots ===")
    plot_learning_curves(results_df, args.dataset, 'test_auc')

    if 'test_doa' in results_df.columns and results_df['test_doa'].notna().any():
        plot_learning_curves(results_df, args.dataset, 'test_doa')

    plot_retention_heatmap(results_df, args.dataset, 'test_auc')

    # Summary table: performance retention at 20% vs 100%
    pivot = results_df.pivot(index='model', columns='ratio', values='test_auc')
    print(f"\n=== AUC by Data Ratio ({args.dataset}) ===")
    print(pivot.round(4))
    print(generate_latex_table(pivot, caption=f'Sample efficiency on {args.dataset}',
                               label=f'tab:scaling_{args.dataset}'))


if __name__ == '__main__':
    main()
