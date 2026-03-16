"""
Analysis 5: Diagnostic Feedback Validity

Validates whether model-predicted weak concepts truly correspond to students'
actual weak areas. Computes per-student rank correlation between predicted
mastery and actual concept-level correctness, stratified by student ability.

Usage:
    python diagnostic_validity.py --datasets math1,math2,assist2009 \
        --models "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm"
    python diagnostic_validity.py --dataset math1 --models mirt,neuralcdm,icdm
    python diagnostic_validity.py --dataset all   # One figure with 3 subplots per plot type
"""
ALL_DATASETS = ['math1', 'math2', 'assist2009']
DATASET_MODELS = {
    'math1': ['mirt', 'neuralcdm', 'icdm'],
    'math2': ['irt', 'neuralcdm', 'icdm'],
    'assist2009': ['mirt', 'neuralcdm', 'icdm'],
}

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_test_predictions, load_mastery_matrix,
    load_q_matrix, load_test_data, get_model_family, FAMILY_COLORS,
    dataset_label,
)


def compute_student_concept_correctness(test_df, q_matrix):
    """Compute per-student per-concept actual correctness.

    Returns:
        student_concept_acc: dict mapping user_id -> ndarray of shape (n_concepts,)
        student_total_acc: dict mapping user_id -> overall correctness rate.
    """
    n_concepts = q_matrix.shape[1]
    students = test_df['user_id'].unique()

    student_concept_acc = {}
    student_total_acc = {}

    for uid in students:
        sub = test_df[test_df['user_id'] == uid]
        student_total_acc[uid] = sub['correct'].mean()

        concept_acc = np.full(n_concepts, np.nan)
        for k in range(n_concepts):
            q_ids = np.flatnonzero(q_matrix[:, k] != 0)
            if len(q_ids) == 0:
                continue
            concept_sub = sub[sub['question_id'].isin(q_ids)]
            if len(concept_sub) >= 1:
                concept_acc[k] = concept_sub['correct'].mean()
        student_concept_acc[uid] = concept_acc

    return student_concept_acc, student_total_acc


def per_student_kendall_tau(mastery_matrix, student_concept_acc, student_ids):
    """Compute per-student Kendall tau between mastery and actual correctness."""
    taus = []
    valid_uids = []
    for uid in student_ids:
        if uid >= mastery_matrix.shape[0]:
            continue
        mastery = mastery_matrix[uid]
        actual = student_concept_acc.get(uid)
        if actual is None:
            continue

        valid = ~np.isnan(actual) & ~np.isnan(mastery)
        if valid.sum() < 3:
            continue

        tau, _ = kendalltau(mastery[valid], actual[valid])
        if np.isfinite(tau):
            taus.append(tau)
            valid_uids.append(uid)

    return np.array(taus), np.array(valid_uids)


def stratified_analysis(taus_by_model, student_total_acc, uids_by_model, models):
    """Stratify students into low/medium/high and compute group-wise mean tau."""
    all_accs = np.array(list(student_total_acc.values()))
    q33 = np.percentile(all_accs, 33)
    q66 = np.percentile(all_accs, 66)

    group_labels = ['Low (<33%)', 'Medium (33-66%)', 'High (>66%)']
    results = {}

    for model in models:
        taus = taus_by_model[model]
        uids = uids_by_model[model]
        group_taus = {g: [] for g in group_labels}

        for tau, uid in zip(taus, uids):
            acc = student_total_acc.get(uid, 0.5)
            if acc < q33:
                group_taus[group_labels[0]].append(tau)
            elif acc < q66:
                group_taus[group_labels[1]].append(tau)
            else:
                group_taus[group_labels[2]].append(tau)

        results[model] = {g: np.mean(v) if v else np.nan for g, v in group_taus.items()}

    return results, group_labels


def _draw_tau_boxplot_ax(ax, taus_by_model, models, title):
    """Draw one boxplot on ax (for subplot)."""
    data = [taus_by_model[m] for m in models]
    colors = [FAMILY_COLORS.get(get_model_family(m), '#888888') for m in models]
    bp = ax.boxplot(data, labels=[m.upper() for m in models], patch_artist=True,
                    showfliers=False, medianprops={'color': 'black', 'linewidth': 1.5})
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Kendall τ')
    ax.set_title(title)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)


def plot_tau_boxplot(taus_by_model, models, dataset):
    """Box plot of per-student Kendall tau across models."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.5), 5))
    _draw_tau_boxplot_ax(ax, taus_by_model, models, f'Diagnostic Validity: Per-Student Kendall τ ({dataset})')
    ax.legend(['Random baseline'], loc='upper right')
    save_figure(fig, f'diagnostic_tau_boxplot_{dataset}', 'diagnostic_validity')


def plot_tau_boxplot_combined(per_dataset_data):
    """One figure with 3 subplots: tau boxplot per dataset."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (dataset, taus_by_model, models) in zip(axes, per_dataset_data):
        _draw_tau_boxplot_ax(ax, taus_by_model, models, dataset.upper())
    fig.suptitle('Diagnostic Validity: Per-Student Kendall τ', fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, 'diagnostic_tau_boxplot_all', 'diagnostic_validity')


def _draw_stratified_ax(ax, stratified_results, group_labels, models, title):
    """Draw grouped bars on ax (for subplot)."""
    n_models = len(models)
    n_groups = len(group_labels)
    x = np.arange(n_groups)
    width = 0.8 / n_models
    for i, model in enumerate(models):
        vals = [stratified_results[model].get(g, np.nan) for g in group_labels]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.bar(x + i * width - (n_models - 1) * width / 2, vals,
               width, label=model.upper(), color=color, alpha=0.85, edgecolor='white')
    ax.set_xlabel('Student Ability')
    ax.set_ylabel('Mean Kendall τ')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)


def plot_stratified_bars(stratified_results, group_labels, models, dataset):
    """Grouped bar chart showing Kendall tau by student ability group."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    n_models = len(models)
    n_groups = len(group_labels)
    x = np.arange(n_groups)
    width = 0.8 / n_models

    for i, model in enumerate(models):
        vals = [stratified_results[model].get(g, np.nan) for g in group_labels]
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.bar(x + i * width - (n_models - 1) * width / 2, vals,
               width, label=model.upper(), color=color, alpha=0.85, edgecolor='white')

    ax.set_xlabel('Student Ability Group')
    ax.set_ylabel('Mean Kendall \u03c4')
    ax.set_title(dataset_label(dataset))
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)


def plot_stratified_combined(per_dataset_data):
    """One figure with 3 subplots: stratified bars per dataset."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (dataset, stratified, group_labels, models) in zip(axes, per_dataset_data):
        _draw_stratified_ax(ax, stratified, group_labels, models, dataset.upper())
    fig.suptitle('Diagnostic Validity by Student Ability', fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, 'diagnostic_stratified_all', 'diagnostic_validity')


def _run_one_dataset(dataset, models, folds, results_dir):
    """Run diagnostic validity for one dataset; return (taus_by_model, stratified, group_labels, valid_models) or None."""
    q_matrix = load_q_matrix(dataset)
    test_df = load_test_data(dataset)
    student_concept_acc, student_total_acc = compute_student_concept_correctness(test_df, q_matrix)
    student_ids = sorted(student_concept_acc.keys())

    taus_by_model = {}
    uids_by_model = {}
    for model in models:
        all_taus, all_uids = [], []
        for fold in folds:
            mastery = load_mastery_matrix(dataset, model, fold, results_dir)
            if mastery is None:
                continue
            taus, uids = per_student_kendall_tau(mastery, student_concept_acc, student_ids)
            all_taus.extend(taus)
            all_uids.extend(uids)
        if all_taus:
            taus_by_model[model] = np.array(all_taus)
            uids_by_model[model] = np.array(all_uids)
    valid_models = [m for m in models if m in taus_by_model]
    if not valid_models:
        return None
    stratified, group_labels = stratified_analysis(
        taus_by_model, student_total_acc, uids_by_model, valid_models)
    return taus_by_model, stratified, group_labels, valid_models


def main():
    parser = argparse.ArgumentParser(description='Diagnostic Feedback Validity Analysis')
    add_common_args(parser)
    args = parser.parse_args()

    if args.dataset.lower() == 'all':
        folds = [int(f) for f in args.folds.split(',')]
        base = args.results_dir
        boxplot_data = []
        stratified_data = []
        for ds in ALL_DATASETS:
            models = DATASET_MODELS[ds]
            print(f"\n=== Diagnostic Validity / {ds} (models: {models}) ===")
            result = _run_one_dataset(ds, models, folds, base)
            if result is None:
                print(f"  Skip {ds}: no valid models")
                continue
            taus_by_model, stratified, group_labels, valid_models = result
            boxplot_data.append((ds, taus_by_model, valid_models))
            stratified_data.append((ds, stratified, group_labels, valid_models))
            plot_tau_boxplot(taus_by_model, valid_models, ds)
            plot_stratified_bars(stratified, group_labels, valid_models, ds)
            out = output_dir('diagnostic_validity')
            rows = [{'model': m, 'mean_tau': np.mean(taus_by_model[m]), 'median_tau': np.median(taus_by_model[m]),
                     'pct_positive': np.mean(taus_by_model[m] > 0) * 100, **stratified[m]}
                    for m in valid_models]
            pd.DataFrame(rows).set_index('model').round(4).to_csv(f'{out}/diagnostic_validity_{ds}.csv')
        if boxplot_data:
            plot_tau_boxplot_combined(boxplot_data)
        if stratified_data:
            plot_stratified_combined(stratified_data)
        return

    models, folds = parse_common_args(args)

    q_matrix = load_q_matrix(args.dataset)
    test_df = load_test_data(args.dataset)

    print("Computing student concept correctness from test data...")
    student_concept_acc, student_total_acc = compute_student_concept_correctness(test_df, q_matrix)
    student_ids = sorted(student_concept_acc.keys())

    taus_by_model = {}
    uids_by_model = {}

    for model in models:
        all_taus = []
        all_uids = []
        for fold in folds:
            mastery = load_mastery_matrix(args.dataset, model, fold, args.results_dir)
            if mastery is None:
                print(f"  {model} fold {fold}: no mastery matrix, skipping")
                continue

            taus, uids = per_student_kendall_tau(mastery, student_concept_acc, student_ids)
            all_taus.extend(taus)
            all_uids.extend(uids)

    n_ds = len(datasets)
    out = output_dir('diagnostic_validity')

    # Collect data for all datasets first
    ds_data = {}
    for ds in datasets:
        models = models_per_dataset[ds]
        taus_by_model, uids_by_model, student_total_acc, valid_models = \
            run_one_dataset(ds, models, folds, args.results_dir)
        if valid_models:
            stratified, group_labels = stratified_analysis(
                taus_by_model, student_total_acc, uids_by_model, valid_models)
            ds_data[ds] = {
                'taus': taus_by_model, 'uids': uids_by_model,
                'acc': student_total_acc, 'models': valid_models,
                'stratified': stratified, 'group_labels': group_labels,
            }
            # Save CSV
            rows = []
            for model in valid_models:
                row = {
                    'model': model,
                    'mean_tau': np.mean(taus_by_model[model]),
                    'median_tau': np.median(taus_by_model[model]),
                    'pct_positive': np.mean(taus_by_model[model] > 0) * 100,
                }
                row.update(stratified[model])
                rows.append(row)
            df = pd.DataFrame(rows).set_index('model')
            df.round(4).to_csv(f'{out}/diagnostic_validity_{ds}.csv')
            print(f"\n[{ds}]\n{df.round(4)}")

    valid_datasets = [ds for ds in datasets if ds in ds_data]
    if not valid_datasets:
        print("No valid datasets with mastery matrices. Run training first.")
        return
    n_valid = len(valid_datasets)

    # ── Figure 1: Kendall tau boxplot ─────────────────────────────────────
    setup_paper_style()
    fig, axes = plt.subplots(1, n_valid, figsize=(5 * n_valid, 5), squeeze=False)
    for col, ds in enumerate(valid_datasets):
        d = ds_data[ds]
        plot_tau_boxplot_subplot(axes[0, col], d['taus'], d['models'], ds)
    fig.suptitle('Diagnostic Validity: Per-Student Kendall \u03c4', y=1.05, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'diagnostic_tau_boxplot', 'diagnostic_validity')

    # ── Figure 2: Stratified bars ─────────────────────────────────────────
    setup_paper_style()
    fig, axes = plt.subplots(1, n_valid, figsize=(5 * n_valid, 5), squeeze=False)
    for col, ds in enumerate(valid_datasets):
        d = ds_data[ds]
        plot_stratified_subplot(axes[0, col], d['stratified'], d['group_labels'],
                                d['models'], ds)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc='upper center', ncol=len(lbls),
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle('Diagnostic Validity by Student Ability', y=1.10, fontsize=14)
    fig.tight_layout()
    save_figure(fig, 'diagnostic_stratified', 'diagnostic_validity')


if __name__ == '__main__':
    main()
