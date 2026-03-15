"""
Analysis 3: Model Agreement / Consistency Analysis

Examines whether different CD models give consistent diagnoses for the same
students. Computes inter-model correlation of mastery predictions and
identifies high-disagreement concepts.

Usage:
    python model_agreement.py --dataset assist2009
    python model_agreement.py --dataset math1 --models mirt,neuralcdm,icdm
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_mastery_matrix, load_q_matrix,
    get_model_family, FAMILY_COLORS, MODEL_FAMILIES,
)


def compute_model_correlation_matrix(mastery_dict, models):
    """Compute pairwise Spearman correlation between models' mastery predictions.

    For each pair of models, computes average Spearman correlation across concepts.
    """
    n = len(models)
    corr_matrix = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            m_a = mastery_dict[models[i]]
            m_b = mastery_dict[models[j]]

            # Align dimensions
            n_students = min(m_a.shape[0], m_b.shape[0])
            n_concepts = min(m_a.shape[1], m_b.shape[1])

            concept_corrs = []
            for k in range(n_concepts):
                col_a = m_a[:n_students, k]
                col_b = m_b[:n_students, k]
                # Skip if either column is constant
                if np.std(col_a) < 1e-8 or np.std(col_b) < 1e-8:
                    continue
                rho, _ = spearmanr(col_a, col_b)
                if not np.isnan(rho):
                    concept_corrs.append(rho)

            corr_matrix[i, j] = np.mean(concept_corrs) if concept_corrs else np.nan
            corr_matrix[j, i] = corr_matrix[i, j]

    return corr_matrix


def find_high_disagreement_concepts(mastery_dict, models, top_k=10):
    """Find concepts where models disagree the most."""
    all_mastery = []
    for m in models:
        all_mastery.append(mastery_dict[m])

    # Align dimensions
    n_students = min(mat.shape[0] for mat in all_mastery)
    n_concepts = min(mat.shape[1] for mat in all_mastery)

    # For each concept, compute average inter-model std per student
    concept_disagreement = []
    for k in range(n_concepts):
        student_stds = []
        for s in range(n_students):
            vals = [mat[s, k] for mat in all_mastery]
            student_stds.append(np.std(vals))
        concept_disagreement.append(np.mean(student_stds))

    concept_disagreement = np.array(concept_disagreement)
    top_indices = np.argsort(concept_disagreement)[-top_k:][::-1]

    return top_indices, concept_disagreement


def within_between_family_agreement(corr_matrix, models):
    """Compute average correlation within and between model families."""
    n = len(models)
    families = [get_model_family(m) for m in models]

    within = []
    between = []

    for i in range(n):
        for j in range(i + 1, n):
            val = corr_matrix[i, j]
            if np.isnan(val):
                continue
            if families[i] == families[j]:
                within.append(val)
            else:
                between.append(val)

    return {
        'within_family': np.mean(within) if within else np.nan,
        'between_family': np.mean(between) if between else np.nan,
    }


def plot_correlation_heatmap(corr_matrix, models, dataset):
    """Plot inter-model correlation heatmap."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 0.8), max(5, len(models) * 0.7)))

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    display = np.where(mask, corr_matrix, np.nan)

    im = ax.imshow(corr_matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='equal')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.upper() for m in models], rotation=45, ha='right')
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m.upper() for m in models])
    ax.set_title(f'Inter-Model Mastery Correlation ({dataset})')

    # Add text annotations
    for i in range(len(models)):
        for j in range(len(models)):
            val = corr_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=8, color='black' if val > 0.3 else 'white')

    plt.colorbar(im, ax=ax, shrink=0.8, label='Spearman ρ')
    save_figure(fig, f'model_correlation_{dataset}', 'model_agreement')


def plot_disagreement_concepts(top_indices, disagreement, models, mastery_dict, dataset):
    """Bar chart of most-disagreed concepts."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    x = range(len(top_indices))
    ax.bar(x, disagreement[top_indices], color='#C44E52', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'C{i}' for i in top_indices])
    ax.set_xlabel('Concept ID')
    ax.set_ylabel('Mean Inter-Model Std')
    ax.set_title(f'Top Disagreement Concepts ({dataset})')

    save_figure(fig, f'disagreement_concepts_{dataset}', 'model_agreement')


def main():
    parser = argparse.ArgumentParser(description='Model Agreement Analysis')
    add_common_args(parser)
    args = parser.parse_args()
    models, folds = parse_common_args(args)

    # Load mastery matrices (average across folds)
    mastery_dict = {}
    for model in models:
        fold_matrices = []
        for fold in folds:
            m = load_mastery_matrix(args.dataset, model, fold, args.results_dir)
            if m is not None:
                fold_matrices.append(m)

        if fold_matrices:
            # Average across folds (assuming same shape)
            shapes = [mat.shape for mat in fold_matrices]
            min_students = min(s[0] for s in shapes)
            min_concepts = min(s[1] for s in shapes)
            aligned = [mat[:min_students, :min_concepts] for mat in fold_matrices]
            mastery_dict[model] = np.mean(aligned, axis=0)
            print(f"  {model}: mastery shape = {mastery_dict[model].shape}")
        else:
            print(f"  {model}: no mastery matrix available")

    valid_models = [m for m in models if m in mastery_dict]
    if len(valid_models) < 2:
        print("Need at least 2 models with mastery matrices for agreement analysis.")
        return

    print(f"\nComputing inter-model correlations for {len(valid_models)} models...")
    corr_matrix = compute_model_correlation_matrix(mastery_dict, valid_models)

    # Print correlation matrix
    df_corr = pd.DataFrame(corr_matrix,
                           index=[m.upper() for m in valid_models],
                           columns=[m.upper() for m in valid_models])
    print(f"\n{df_corr.round(4)}")

    # Plot
    plot_correlation_heatmap(corr_matrix, valid_models, args.dataset)

    # Within vs between family
    wb = within_between_family_agreement(corr_matrix, valid_models)
    print(f"\nWithin-family avg correlation: {wb['within_family']:.4f}")
    print(f"Between-family avg correlation: {wb['between_family']:.4f}")

    # High disagreement concepts
    top_idx, disagreement = find_high_disagreement_concepts(
        mastery_dict, valid_models, top_k=min(10, load_q_matrix(args.dataset).shape[1]))
    plot_disagreement_concepts(top_idx, disagreement, valid_models, mastery_dict, args.dataset)
    print(f"\nTop disagreement concepts: {[f'C{i}' for i in top_idx]}")

    # Save results
    out = output_dir('model_agreement')
    df_corr.round(4).to_csv(f'{out}/correlation_matrix_{args.dataset}.csv')
    pd.DataFrame({
        'concept_id': range(len(disagreement)),
        'disagreement': disagreement
    }).to_csv(f'{out}/concept_disagreement_{args.dataset}.csv', index=False)


if __name__ == '__main__':
    main()
