"""
Analysis 6: Concept Discrimination Analysis

Tests whether CD models can distinguish students with similar overall scores
but different knowledge structures. This is the core value of CD over pure
prediction — if a model only learns total score, it's no better than simple
statistics.

Approach:
  1. Find student pairs with similar total correctness (diff < threshold)
  2. Compare their mastery profile distance
  3. Check if higher mastery distance correlates with different response patterns
  4. A good CD model should have high correlation (diverse mastery for diverse responses)

Usage:
    python concept_discrimination.py --dataset assist2009
    python concept_discrimination.py --dataset math1 --models mirt,neuralcdm,icdm
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr
from analysis_utils import (
    add_common_args, parse_common_args, setup_paper_style,
    save_figure, output_dir, load_mastery_matrix,
    load_test_data, load_q_matrix, get_model_family, FAMILY_COLORS,
)


def build_response_vectors(test_df, n_students, n_questions):
    """Build binary response vectors for each student (NaN for unanswered)."""
    vectors = np.full((n_students, n_questions), np.nan)
    uids = test_df['user_id'].values.astype(int)
    qids = test_df['question_id'].values.astype(int)
    correct = test_df['correct'].values.astype(float)
    mask = (uids < n_students) & (qids < n_questions)
    vectors[uids[mask], qids[mask]] = correct[mask]
    return vectors


def find_similar_score_pairs(student_scores, score_threshold=0.05, max_pairs=5000, rng=None):
    """Find pairs of students with similar total scores.

    Returns: list of (uid_a, uid_b) pairs
    """
    if rng is None:
        rng = np.random.RandomState(42)

    uids = np.array(list(student_scores.keys()))
    scores = np.array([student_scores[u] for u in uids])

    # Sort by score for efficient pair finding
    order = np.argsort(scores)
    uids = uids[order]
    scores = scores[order]

    pairs = []
    for i in range(len(uids)):
        for j in range(i + 1, len(uids)):
            if abs(scores[i] - scores[j]) > score_threshold:
                break  # sorted, so all subsequent will be even larger
            pairs.append((uids[i], uids[j]))
            if len(pairs) >= max_pairs * 10:  # collect extra, subsample later
                break
        if len(pairs) >= max_pairs * 10:
            break

    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in idx]

    return pairs


def compute_discrimination_score(mastery_matrix, response_vectors, pairs):
    """Compute discrimination score: correlation between mastery distance
    and response pattern distance for similar-score student pairs.

    Returns:
        correlation: Spearman correlation between mastery dist and response dist
        mastery_dists: array of mastery distances
        response_dists: array of response distances
    """
    mastery_dists = []
    response_dists = []

    for uid_a, uid_b in pairs:
        if uid_a >= mastery_matrix.shape[0] or uid_b >= mastery_matrix.shape[0]:
            continue

        m_a = mastery_matrix[uid_a]
        m_b = mastery_matrix[uid_b]

        # Mastery distance (L2 normalized)
        diff = m_a - m_b
        m_dist = np.linalg.norm(diff)

        # Response pattern distance (Hamming on answered questions)
        r_a = response_vectors[uid_a]
        r_b = response_vectors[uid_b]
        both_answered = ~np.isnan(r_a) & ~np.isnan(r_b)
        if both_answered.sum() < 3:
            continue
        r_dist = np.mean(r_a[both_answered] != r_b[both_answered])  # Hamming distance

        mastery_dists.append(m_dist)
        response_dists.append(r_dist)

    mastery_dists = np.array(mastery_dists)
    response_dists = np.array(response_dists)

    if len(mastery_dists) < 10:
        return np.nan, mastery_dists, response_dists

    corr, _ = spearmanr(mastery_dists, response_dists)
    return corr, mastery_dists, response_dists


def plot_discrimination_bars(scores, models, dataset):
    """Bar chart comparing discrimination scores across models."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.2), 5))

    colors = [FAMILY_COLORS.get(get_model_family(m), '#888888') for m in models]
    bars = ax.bar(range(len(models)), [scores[m] for m in models],
                  color=colors, alpha=0.85, edgecolor='white')

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.upper() for m in models], rotation=45, ha='right')
    ax.set_ylabel('Discrimination Score\n(Spearman ρ: mastery dist ↔ response dist)')
    ax.set_title(f'Concept Discrimination Ability ({dataset})')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, [scores[m] for m in models]):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    save_figure(fig, f'discrimination_score_{dataset}', 'concept_discrimination')


def plot_scatter_sample(mastery_dists, response_dists, model, dataset):
    """Scatter plot of mastery vs response distance for one model."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    # Subsample for plotting
    n = min(2000, len(mastery_dists))
    idx = np.random.RandomState(42).choice(len(mastery_dists), n, replace=False)

    color = FAMILY_COLORS.get(get_model_family(model), '#888888')
    ax.scatter(mastery_dists[idx], response_dists[idx], alpha=0.3, s=10, color=color)

    corr, _ = spearmanr(mastery_dists, response_dists)
    ax.set_xlabel('Mastery Profile Distance (L2)')
    ax.set_ylabel('Response Pattern Distance (Hamming)')
    ax.set_title(f'{model.upper()}: ρ = {corr:.4f} ({dataset})')

    save_figure(fig, f'scatter_{model}_{dataset}', 'concept_discrimination')


def main():
    parser = argparse.ArgumentParser(description='Concept Discrimination Analysis')
    add_common_args(parser)
    parser.add_argument('--score_threshold', type=float, default=0.05,
                        help='Max total score difference for "similar" students')
    parser.add_argument('--max_pairs', type=int, default=5000,
                        help='Max number of student pairs to evaluate')
    args = parser.parse_args()
    models, folds = parse_common_args(args)

    test_df = load_test_data(args.dataset)
    q_matrix = load_q_matrix(args.dataset)
    n_questions = q_matrix.shape[0]

    # Student total scores
    student_scores = test_df.groupby('user_id')['correct'].mean().to_dict()
    n_students = max(student_scores.keys()) + 1

    print(f"Building response vectors ({n_students} students × {n_questions} questions)...")
    response_vectors = build_response_vectors(test_df, n_students, n_questions)

    print(f"Finding similar-score student pairs (threshold={args.score_threshold})...")
    pairs = find_similar_score_pairs(student_scores, args.score_threshold, args.max_pairs)
    print(f"Found {len(pairs)} student pairs")

    if len(pairs) < 50:
        print("Too few pairs. Try increasing --score_threshold.")
        return

    disc_scores = {}
    for model in models:
        fold_scores = []
        for fold in folds:
            mastery = load_mastery_matrix(args.dataset, model, fold, args.results_dir)
            if mastery is None:
                continue

            corr, m_dists, r_dists = compute_discrimination_score(
                mastery, response_vectors, pairs)

            if not np.isnan(corr):
                fold_scores.append(corr)
                # Plot scatter for first valid fold
                if len(fold_scores) == 1:
                    plot_scatter_sample(m_dists, r_dists, model, args.dataset)

        if fold_scores:
            disc_scores[model] = np.mean(fold_scores)
            print(f"  {model}: discrimination ρ = {disc_scores[model]:.4f} "
                  f"(across {len(fold_scores)} folds)")
        else:
            print(f"  {model}: no mastery matrix available")

    valid_models = [m for m in models if m in disc_scores]
    if not valid_models:
        print("No valid models. Run training with mastery matrix saving first.")
        return

    # Plot comparison
    plot_discrimination_bars(disc_scores, valid_models, args.dataset)

    # Summary
    out = output_dir('concept_discrimination')
    df = pd.DataFrame([
        {'model': m, 'discrimination_rho': disc_scores[m]} for m in valid_models
    ]).set_index('model')
    df.round(4).to_csv(f'{out}/discrimination_{args.dataset}.csv')
    print(f"\n{df.round(4)}")


if __name__ == '__main__':
    main()
