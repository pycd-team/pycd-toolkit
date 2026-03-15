"""
Analysis 5: Diagnostic Feedback Validity

Validates whether model-predicted weak concepts truly correspond to students'
actual weak areas. Computes per-student rank correlation between predicted
mastery and actual concept-level correctness, stratified by student ability.

This is a deepened version of DOA — it breaks down by student groups
(high/medium/low scorers) to test if diagnosis is equally valid across
ability levels.

Usage:
    python diagnostic_validity.py --dataset assist2009
    python diagnostic_validity.py --dataset math1 --models mirt,neuralcdm,icdm
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_test_predictions, load_mastery_matrix,
    load_q_matrix, load_test_data, get_model_family, FAMILY_COLORS,
)


def compute_student_concept_correctness(test_df, q_matrix):
    """Compute per-student per-concept actual correctness.

    Returns:
        student_concept_acc: dict mapping user_id → ndarray of shape (n_concepts,)
            where NaN means the student didn't answer any question for that concept.
        student_total_acc: dict mapping user_id → overall correctness rate.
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
    """Compute per-student Kendall tau between mastery and actual correctness.

    For each student, we rank the concepts by mastery and by actual correctness,
    then compute Kendall tau. Higher tau = better diagnostic validity.
    """
    taus = []
    valid_uids = []
    for uid in student_ids:
        if uid >= mastery_matrix.shape[0]:
            continue
        mastery = mastery_matrix[uid]
        actual = student_concept_acc.get(uid)
        if actual is None:
            continue

        # Only use concepts where both mastery and actual are available
        valid = ~np.isnan(actual) & ~np.isnan(mastery)
        if valid.sum() < 3:  # need at least 3 concepts to compute rank correlation
            continue

        tau, _ = kendalltau(mastery[valid], actual[valid])
        if not np.isnan(tau):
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


def plot_tau_boxplot(taus_by_model, models, dataset):
    """Box plot of per-student Kendall tau across models."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.5), 5))

    data = [taus_by_model[m] for m in models]
    colors = [FAMILY_COLORS.get(get_model_family(m), '#888888') for m in models]

    bp = ax.boxplot(data, labels=[m.upper() for m in models], patch_artist=True,
                    showfliers=False, medianprops={'color': 'black', 'linewidth': 1.5})
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel('Kendall τ (mastery vs actual correctness)')
    ax.set_title(f'Diagnostic Validity: Per-Student Kendall τ ({dataset})')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Random baseline')
    ax.legend()

    save_figure(fig, f'diagnostic_tau_boxplot_{dataset}', 'diagnostic_validity')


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
    ax.set_ylabel('Mean Kendall τ')
    ax.set_title(f'Diagnostic Validity by Student Ability ({dataset})')
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.legend()
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)

    save_figure(fig, f'diagnostic_stratified_{dataset}', 'diagnostic_validity')


def main():
    parser = argparse.ArgumentParser(description='Diagnostic Feedback Validity Analysis')
    add_common_args(parser)
    args = parser.parse_args()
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

        if all_taus:
            taus_by_model[model] = np.array(all_taus)
            uids_by_model[model] = np.array(all_uids)
            mean_tau = np.mean(all_taus)
            median_tau = np.median(all_taus)
            pct_positive = np.mean(np.array(all_taus) > 0) * 100
            print(f"  {model}: mean τ={mean_tau:.4f}, median τ={median_tau:.4f}, "
                  f"{pct_positive:.1f}% positive")
        else:
            print(f"  {model}: no valid data")

    valid_models = [m for m in models if m in taus_by_model]
    if not valid_models:
        print("No valid models with mastery matrices. Run training first.")
        return

    # Plot
    plot_tau_boxplot(taus_by_model, valid_models, args.dataset)

    # Stratified analysis
    stratified, group_labels = stratified_analysis(
        taus_by_model, student_total_acc, uids_by_model, valid_models)
    plot_stratified_bars(stratified, group_labels, valid_models, args.dataset)

    # Summary table
    out = output_dir('diagnostic_validity')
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
    df.round(4).to_csv(f'{out}/diagnostic_validity_{args.dataset}.csv')
    print(f"\n{df.round(4)}")


if __name__ == '__main__':
    main()
