"""
Analysis 2: Concept-Level Diagnostic Analysis

Evaluates per-concept prediction accuracy and DOA, revealing which concepts
are hard to diagnose and how different model families compare at concept level.

Usage:
    python concept_analysis.py --dataset assist2009
    python concept_analysis.py --dataset math1 --models mirt,neuralcdm,icdm
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_test_predictions, load_mastery_matrix,
    load_q_matrix, load_test_data, get_model_family, FAMILY_COLORS,
    generate_latex_table,
)

# Reuse DOA internals
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from pycd.evaluate.metrics import (
    _doa_for_concept, _build_response_matrix, _prepare_question_groups,
)


def per_concept_auc(preds_df, q_matrix):
    """Compute AUC per concept using Q-matrix to map questions→concepts."""
    n_concepts = q_matrix.shape[1]
    concept_aucs = []
    for k in range(n_concepts):
        q_ids = np.flatnonzero(q_matrix[:, k] != 0)
        if len(q_ids) == 0:
            concept_aucs.append(np.nan)
            continue
        sub = preds_df[preds_df['question_id'].isin(q_ids)]
        if len(sub) < 5 or sub['correct'].nunique() < 2:
            concept_aucs.append(np.nan)
            continue
        concept_aucs.append(roc_auc_score(sub['correct'], sub['predict_proba']))
    return np.array(concept_aucs)


def per_concept_doa(mastery, q_matrix, test_csv_path, n_students, n_exercises):
    """Compute DOA per concept from mastery matrix."""
    r_matrix = _build_response_matrix(test_csv_path, n_students, n_exercises)
    if r_matrix is None:
        return np.full(q_matrix.shape[1], np.nan)
    question_groups = _prepare_question_groups(r_matrix)
    n_concepts = min(q_matrix.shape[1], mastery.shape[1])
    doas = []
    for k in range(n_concepts):
        q_ids = np.flatnonzero(q_matrix[:, k] != 0)
        val = _doa_for_concept(mastery, q_matrix, r_matrix, k,
                               question_ids=q_ids, question_groups=question_groups)
        doas.append(val)
    return np.array(doas)


def concept_difficulty(test_df, q_matrix):
    """Compute baseline difficulty per concept (average correctness)."""
    n_concepts = q_matrix.shape[1]
    difficulties = []
    n_questions_per_concept = []
    for k in range(n_concepts):
        q_ids = np.flatnonzero(q_matrix[:, k] != 0)
        n_questions_per_concept.append(len(q_ids))
        if len(q_ids) == 0:
            difficulties.append(np.nan)
            continue
        sub = test_df[test_df['question_id'].isin(q_ids)]
        if len(sub) == 0:
            difficulties.append(np.nan)
        else:
            difficulties.append(sub['correct'].mean())
    return np.array(difficulties), np.array(n_questions_per_concept)


def plot_concept_heatmap(concept_metrics, models, metric_name, dataset):
    """Plot heatmap of per-concept metrics (models × concepts)."""
    setup_paper_style()

    # Filter to valid concepts (not all NaN)
    valid = ~np.all(np.isnan(np.array(list(concept_metrics.values()))), axis=0)
    valid_idx = np.flatnonzero(valid)

    if len(valid_idx) == 0:
        print("No valid concepts for heatmap")
        return

    # Limit to top 30 concepts for readability
    if len(valid_idx) > 30:
        # Pick concepts with highest variance across models
        data = np.array([concept_metrics[m][valid_idx] for m in models])
        variance = np.nanvar(data, axis=0)
        top_idx = valid_idx[np.argsort(variance)[-30:]]
        top_idx = np.sort(top_idx)
    else:
        top_idx = valid_idx

    data = np.array([concept_metrics[m][top_idx] for m in models])

    fig, ax = plt.subplots(figsize=(max(8, len(top_idx) * 0.4), max(4, len(models) * 0.6)))
    im = ax.imshow(data, aspect='auto', cmap='RdYlGn', vmin=0.4, vmax=1.0)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m.upper() for m in models])
    ax.set_xticks(range(len(top_idx)))
    ax.set_xticklabels([f'C{i}' for i in top_idx], rotation=90, fontsize=8)
    ax.set_xlabel('Concept ID')
    ax.set_title(f'Per-Concept {metric_name} ({dataset})')
    plt.colorbar(im, ax=ax, shrink=0.8, label=metric_name)

    save_figure(fig, f'concept_{metric_name.lower()}_{dataset}', 'concept')


def plot_difficulty_vs_metric(difficulties, concept_metrics, models, n_questions,
                              metric_name, dataset):
    """Scatter plot: concept difficulty vs model metric."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    for model in models:
        vals = concept_metrics[model]
        valid = ~np.isnan(difficulties) & ~np.isnan(vals)
        color = FAMILY_COLORS.get(get_model_family(model), '#888888')
        ax.scatter(difficulties[valid], vals[valid], alpha=0.5, s=20,
                   color=color, label=model.upper())

    ax.set_xlabel('Concept Difficulty (avg correctness)')
    ax.set_ylabel(metric_name)
    ax.set_title(f'Concept Difficulty vs {metric_name} ({dataset})')
    ax.legend(loc='best', fontsize=8)

    save_figure(fig, f'difficulty_vs_{metric_name.lower()}_{dataset}', 'concept')


def main():
    parser = argparse.ArgumentParser(description='Concept-Level Diagnostic Analysis')
    add_common_args(parser)
    args = parser.parse_args()
    models, folds = parse_common_args(args)

    q_matrix = load_q_matrix(args.dataset)
    test_df = load_test_data(args.dataset)
    n_concepts = q_matrix.shape[1]

    print(f"Q-matrix shape: {q_matrix.shape}, {n_concepts} concepts")

    # Concept difficulty baseline
    difficulties, n_questions = concept_difficulty(test_df, q_matrix)
    print(f"Concept difficulty range: [{np.nanmin(difficulties):.3f}, {np.nanmax(difficulties):.3f}]")

    # Per-concept AUC for each model
    concept_aucs = {}
    concept_doas = {}

    for model in models:
        auc_per_fold = []
        doa_per_fold = []
        for fold in folds:
            preds = load_test_predictions(args.dataset, model, fold, args.results_dir)
            mastery = load_mastery_matrix(args.dataset, model, fold, args.results_dir)

            if preds is not None:
                aucs = per_concept_auc(preds, q_matrix)
                auc_per_fold.append(aucs)

            if mastery is not None:
                test_csv = os.path.join(
                    os.path.dirname(__file__), '..', '..', 'data', args.dataset, 'test.csv')
                doas = per_concept_doa(mastery, q_matrix, test_csv,
                                       mastery.shape[0], q_matrix.shape[0])
                doa_per_fold.append(doas)

        if auc_per_fold:
            concept_aucs[model] = np.nanmean(auc_per_fold, axis=0)
            print(f"{model}: mean concept AUC = {np.nanmean(concept_aucs[model]):.4f}")

        if doa_per_fold:
            concept_doas[model] = np.nanmean(doa_per_fold, axis=0)
            print(f"{model}: mean concept DOA = {np.nanmean(concept_doas[model]):.4f}")

    # Plot heatmaps
    if concept_aucs:
        plot_concept_heatmap(concept_aucs, list(concept_aucs.keys()), 'AUC', args.dataset)
        plot_difficulty_vs_metric(difficulties, concept_aucs, list(concept_aucs.keys()),
                                  n_questions, 'AUC', args.dataset)

    if concept_doas:
        plot_concept_heatmap(concept_doas, list(concept_doas.keys()), 'DOA', args.dataset)

    # Summary table
    out = output_dir('concept')
    if concept_aucs:
        df = pd.DataFrame(concept_aucs, index=[f'C{i}' for i in range(n_concepts)])
        df.insert(0, 'difficulty', difficulties)
        df.insert(1, 'n_questions', n_questions)
        df.round(4).to_csv(f'{out}/concept_auc_{args.dataset}.csv')
        print(f"\nSaved concept-level AUC table to {out}/")


if __name__ == '__main__':
    main()
