"""
Analysis 1: Data Sparsity / Cold-Start Analysis

Splits test users/questions by their training interaction count and reports
per-group prediction metrics. Reveals which models handle sparse data better.

Usage:
    python sparsity_analysis.py --dataset assist2009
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
    load_train_data, MODEL_COLORS, get_model_family, FAMILY_COLORS,
    generate_latex_table,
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

    # Count interactions per user in training set (across all folds used for training)
    user_counts = train_df.groupby('user_id').size().reset_index(name='n_interactions')

    # Define quartile-based groups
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
            # Merge with user interaction counts
            preds = preds.merge(user_counts, on='user_id', how='left')
            preds['n_interactions'] = preds['n_interactions'].fillna(0)

            groups = []
            for i in range(len(labels)):
                mask = (preds['n_interactions'] >= boundaries[i]) & (preds['n_interactions'] < boundaries[i + 1])
                groups.append((labels[i], mask))

            fold_results = compute_group_metrics(preds, 'n_interactions', groups)
            model_results.append(fold_results)

        if model_results:
            # Average across folds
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


def plot_sparsity(results, labels, title, ylabel, fig_name, dataset):
    """Plot grouped bar chart for sparsity analysis."""
    setup_paper_style()
    models = list(results.keys())
    n_groups = len(labels)
    n_models = len(models)
    x = np.arange(n_groups)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        vals = [results[model].get(l, np.nan) for l in labels]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.bar(x + i * width - (n_models - 1) * width / 2, vals,
               width, label=model.upper(), color=color, alpha=0.85, edgecolor='white')

    ax.set_xlabel('Interaction Count Group')
    ax.set_ylabel(ylabel)
    ax.set_title(f'{title} ({dataset})')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='best')
    ax.set_ylim(bottom=0.5)

    save_figure(fig, fig_name, 'sparsity')
    return fig


def main():
    parser = argparse.ArgumentParser(description='Data Sparsity Analysis')
    add_common_args(parser)
    args = parser.parse_args()
    models, folds = parse_common_args(args)

    print("\n=== User Sparsity Analysis ===")
    user_results, user_labels = user_sparsity_analysis(args.dataset, models, folds, args.results_dir)
    if user_results:
        plot_sparsity(user_results, user_labels,
                      'AUC by User Interaction Count', 'AUC',
                      f'user_sparsity_{args.dataset}', args.dataset)

        # Print table
        df = pd.DataFrame(user_results, index=user_labels).T
        print(df.round(4))
        out = output_dir('sparsity')
        df.round(4).to_csv(f'{out}/user_sparsity_{args.dataset}.csv')
        print(generate_latex_table(df, caption=f'User sparsity analysis on {args.dataset}'))

    print("\n=== Question Sparsity Analysis ===")
    q_results, q_labels = question_sparsity_analysis(args.dataset, models, folds, args.results_dir)
    if q_results:
        plot_sparsity(q_results, q_labels,
                      'AUC by Question Popularity', 'AUC',
                      f'question_sparsity_{args.dataset}', args.dataset)

        df = pd.DataFrame(q_results, index=q_labels).T
        print(df.round(4))
        out = output_dir('sparsity')
        df.round(4).to_csv(f'{out}/question_sparsity_{args.dataset}.csv')


if __name__ == '__main__':
    main()
