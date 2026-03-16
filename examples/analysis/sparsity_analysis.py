"""
Analysis 1: Data Sparsity / Cold-Start Analysis

Splits test users/questions by their training interaction count and reports
per-group prediction metrics. Reveals which models handle sparse data better.

Produces two consolidated figures (one per metric: user sparsity, question
sparsity), each with one subplot per dataset.

Args:
    --datasets   Comma-separated dataset names (e.g. math1,math2,assist2009)
    --models     Default models + per-dataset overrides separated by semicolons
                 (e.g. "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm")
    --results_dir  Base results directory (default: examples/results/).
                   Expected: {results_dir}/{dataset}/{model}/fold_{fold}/
                   containing test_predictions.csv

Usage:
    python sparsity_analysis.py --datasets math1,math2,assist2009 \
        --models "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm"
    python sparsity_analysis.py --dataset math1 --models mirt,neuralcdm,icdm
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_test_predictions,
    load_train_data, get_model_family, FAMILY_COLORS,
    dataset_label, generate_latex_table,
)


def compute_group_metrics(preds_df, group_col, groups):
    """Compute AUC and ACC for each group defined by group_col boundaries."""
    results = []
    for label, mask in groups:
        sub = preds_df[mask]
        if len(sub) < 10 or sub['correct'].nunique() < 2 or sub['predict_proba'].isna().any():
            results.append({'group': label, 'auc': np.nan, 'acc': np.nan, 'count': len(sub)})
            continue
        auc_val = roc_auc_score(sub['correct'], sub['predict_proba'])
        acc_val = accuracy_score(sub['correct'], (sub['predict_proba'] >= 0.5).astype(int))
        results.append({'group': label, 'auc': auc_val, 'acc': acc_val, 'count': len(sub)})
    return results


def user_sparsity_analysis(dataset, models, folds, base=None):
    """Analyze model performance by user interaction count."""
    train_df = load_train_data(dataset)
    user_counts = train_df.groupby('user_id').size().reset_index(name='n_interactions')

    q25, q50, q75 = np.percentile(user_counts['n_interactions'], [25, 50, 75])
    boundaries = [0, q25, q50, q75, float('inf')]
    labels = [f'<{int(q25)}', f'{int(q25)}-{int(q50)}', f'{int(q50)}-{int(q75)}', f'>{int(q75)}']

    all_results = {}
    for model in models:
        model_results = []
        for fold in folds:
            preds = load_test_predictions(dataset, model, fold, base)
            if preds is None:
                continue
            preds = preds.merge(user_counts, on='user_id', how='left')
            preds['n_interactions'] = preds['n_interactions'].fillna(0)

            groups = []
            for i in range(len(labels)):
                mask = (preds['n_interactions'] >= boundaries[i]) & (preds['n_interactions'] < boundaries[i + 1])
                groups.append((labels[i], mask))

            fold_results = compute_group_metrics(preds, 'n_interactions', groups)
            model_results.append(fold_results)

        if model_results:
            avg = {}
            for i, label in enumerate(labels):
                aucs = [fr[i]['auc'] for fr in model_results if not np.isnan(fr[i]['auc'])]
                avg[label] = np.mean(aucs) if aucs else np.nan
            all_results[model] = avg

    return all_results, labels


def question_sparsity_analysis(dataset, models, folds, base=None):
    """Analyze model performance by question popularity."""
    train_df = load_train_data(dataset)
    q_counts = train_df.groupby('question_id').size().reset_index(name='n_responses')

    q25, q50, q75 = np.percentile(q_counts['n_responses'], [25, 50, 75])
    boundaries = [0, q25, q50, q75, float('inf')]
    labels = [f'<{int(q25)}', f'{int(q25)}-{int(q50)}', f'{int(q50)}-{int(q75)}', f'>{int(q75)}']

    all_results = {}
    for model in models:
        model_results = []
        for fold in folds:
            preds = load_test_predictions(dataset, model, fold, base)
            if preds is None:
                continue
            preds = preds.merge(q_counts, on='question_id', how='left')
            preds['n_responses'] = preds['n_responses'].fillna(0)

            groups = []
            for i in range(len(labels)):
                mask = (preds['n_responses'] >= boundaries[i]) & (preds['n_responses'] < boundaries[i + 1])
                groups.append((labels[i], mask))

            fold_results = compute_group_metrics(preds, 'n_responses', groups)
            model_results.append(fold_results)

        if model_results:
            avg = {}
            for i, label in enumerate(labels):
                aucs = [fr[i]['auc'] for fr in model_results if not np.isnan(fr[i]['auc'])]
                avg[label] = np.mean(aucs) if aucs else np.nan
            all_results[model] = avg

    return all_results, labels


def plot_sparsity_subplot(ax, results, labels, models, dataset):
    """Draw a grouped bar chart on the given axes."""
    n_groups = len(labels)
    n_models = len(models)
    x = np.arange(n_groups)
    width = 0.8 / n_models

    for i, model in enumerate(models):
        vals = [results[model].get(l, np.nan) for l in labels]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.bar(x + i * width - (n_models - 1) * width / 2, vals,
               width, label=model.upper(), color=color, alpha=0.85, edgecolor='white')

    ax.set_xlabel('Interaction Count Group')
    ax.set_ylabel('AUC')
    ax.set_title(dataset_label(dataset))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(bottom=0.5)


def main():
    parser = argparse.ArgumentParser(description='Data Sparsity Analysis')
    add_common_args(parser)
    args = parser.parse_args()
    datasets, models_per_dataset, folds = parse_common_args(args)

    n_ds = len(datasets)
    out = output_dir('sparsity')

    # ── User Sparsity ─────────────────────────────────────────────────────
    print("\n=== User Sparsity Analysis ===")
    setup_paper_style()
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 5), squeeze=False)

    for col, ds in enumerate(datasets):
        models = models_per_dataset[ds]
        results, labels = user_sparsity_analysis(ds, models, folds, args.results_dir)
        if results:
            plot_sparsity_subplot(axes[0, col], results, labels, list(results.keys()), ds)
            df = pd.DataFrame(results, index=labels).T
            print(f"\n[{ds}]\n{df.round(4)}")
            df.round(4).to_csv(f'{out}/user_sparsity_{ds}.csv')

    # Shared legend from first subplot
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=len(lbls),
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle('AUC by User Interaction Count', y=1.10, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'user_sparsity', 'sparsity')

    # ── Question Sparsity ─────────────────────────────────────────────────
    print("\n=== Question Sparsity Analysis ===")
    setup_paper_style()
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 5), squeeze=False)

    for col, ds in enumerate(datasets):
        models = models_per_dataset[ds]
        results, labels = question_sparsity_analysis(ds, models, folds, args.results_dir)
        if results:
            plot_sparsity_subplot(axes[0, col], results, labels, list(results.keys()), ds)
            df = pd.DataFrame(results, index=labels).T
            print(f"\n[{ds}]\n{df.round(4)}")
            df.round(4).to_csv(f'{out}/question_sparsity_{ds}.csv')

    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=len(lbls),
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle('AUC by Question Popularity', y=1.10, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'question_sparsity', 'sparsity')


if __name__ == '__main__':
    main()
