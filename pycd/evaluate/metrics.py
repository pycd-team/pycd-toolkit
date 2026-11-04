# PYCD/pycd/evaluate/metrics.py
import numpy as np
import torch
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error


def accuracy(model, trues, preds, extra_params, threshold=0.5):
    """
    Classification accuracy.

    Args:
        trues: list or array of true labels (0 or 1)
        preds: list or array of predicted probabilities
        threshold: probability threshold for binary decision

    Returns:
        float: accuracy score
    """
    preds_bin = [p >= threshold for p in preds]
    return accuracy_score(trues, preds_bin)


def auc(model, trues, preds, extra_params):
    """
    Area Under the Receiver Operating Characteristic Curve (AUC).

    Args:
        trues: list or array of true labels (0 or 1)
        preds: list or array of predicted probabilities

    Returns:
        float: AUC score
    """
    return roc_auc_score(trues, preds)


def rmse(model, trues, preds, extra_params):
    """
    Root Mean Squared Error.

    Args:
        trues: list or array of true values
        preds: list or array of predicted values

    Returns:
        float: RMSE
    """
    return float(np.sqrt(mean_squared_error(trues, preds)))


# ---------------------------------------------------------------------------
# DOA (Degree of Agreement)
# ---------------------------------------------------------------------------

def _count_concordant(values_a, values_b):
    """Count pairs (i, j) where values_a[i] > values_b[j].

    Uses binary search: O(|A| log |B| + |B| log |B|)
    instead of the naive O(|A| * |B|) pairwise comparison.
    """
    if len(values_a) == 0 or len(values_b) == 0:
        return 0
    sorted_b = np.sort(values_b)
    # searchsorted(side='left') returns, for each a, the number of b < a
    return int(np.searchsorted(sorted_b, values_a, side='left').sum())


def _prepare_question_groups(r_matrix):
    """Precompute per-question student groups for exact DOA counting.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]:
            For each question j, (correct_student_indices, wrong_student_indices).
    """
    question_groups = []
    n_exercises = r_matrix.shape[1]
    for j in range(n_exercises):
        col = r_matrix[:, j]
        correct_ids = np.flatnonzero(col == 1)
        wrong_ids = np.flatnonzero(col == 0)
        question_groups.append((correct_ids, wrong_ids))
    return question_groups


def _doa_for_concept(mas_level, q_matrix, r_matrix, k, *, question_ids=None, question_groups=None):
    """Compute DOA for a single knowledge concept k.

    For each question j related to concept k, partitions students into
    correct (C) and wrong (W) groups, then counts concordant pairs
    using binary search instead of building N×N matrices.

    The optional precomputed inputs (`question_ids`, `question_groups`) are
    performance optimizations and are mathematically equivalent to the
    default path.
    """
    mastery_k = mas_level[:, k]
    if question_ids is None:
        question_ids = np.where(q_matrix[:, k] != 0)[0]

    if len(question_ids) == 0:
        return np.nan

    numerator = 0
    denominator = 0

    for j in question_ids:
        if question_groups is None:
            responded = r_matrix[:, j] != -1
            correct = responded & (r_matrix[:, j] == 1)
            wrong = responded & (r_matrix[:, j] == 0)

            m_correct = mastery_k[correct]
            m_wrong = mastery_k[wrong]
        else:
            correct_ids, wrong_ids = question_groups[j]
            if len(correct_ids) == 0 or len(wrong_ids) == 0:
                continue
            m_correct = mastery_k[correct_ids]
            m_wrong = mastery_k[wrong_ids]

        if len(m_correct) == 0 or len(m_wrong) == 0:
            continue

        # Pairs where higher-mastery student answered correctly
        n_cw = _count_concordant(m_correct, m_wrong)
        # Pairs where higher-mastery student answered incorrectly
        n_wc = _count_concordant(m_wrong, m_correct)

        numerator += n_cw
        denominator += n_cw + n_wc

    return (numerator / denominator) if denominator > 0 else np.nan


def _build_response_matrix(eval_logs, n_students, n_exercises):
    """Build (n_students, n_exercises) response matrix from logs.

    Returns matrix where -1 = not attempted, 0 = wrong, 1 = correct.
    user_id and question_id in logs are assumed to be 0-indexed.
    """
    if isinstance(eval_logs, str):
        try:
            logs = pd.read_csv(eval_logs)
        except FileNotFoundError:
            print(f"Error: file not found: {eval_logs}")
            return None
    elif isinstance(eval_logs, pd.DataFrame):
        logs = eval_logs
    else:
        raise ValueError("eval_logs must be a CSV path or DataFrame")

    required_cols = ['user_id', 'question_id', 'correct']
    for col in required_cols:
        if col not in logs.columns:
            print(f"Error: missing column '{col}'")
            return None

    r_matrix = np.full((n_students, n_exercises), -1, dtype=np.int8)

    s_ids = pd.to_numeric(logs['user_id'], errors='coerce').values
    e_ids = pd.to_numeric(logs['question_id'], errors='coerce').values
    r_vals = pd.to_numeric(logs['correct'], errors='coerce').values

    valid = ~(np.isnan(s_ids) | np.isnan(e_ids) | np.isnan(r_vals))
    s_ids = s_ids[valid].astype(int)
    e_ids = e_ids[valid].astype(int)
    r_vals = r_vals[valid].astype(np.int8)

    in_bounds = (s_ids >= 0) & (s_ids < n_students) & (e_ids >= 0) & (e_ids < n_exercises)
    r_matrix[s_ids[in_bounds], e_ids[in_bounds]] = r_vals[in_bounds]

    return r_matrix


def doa(model, q_matrix, eval_logs, n_jobs=-1):
    """Degree of Agreement (DOA).

    Measures alignment between model-predicted mastery levels and
    observed response patterns. Uses O(n log n) pair counting via
    binary search, replacing the naive O(n^2) pairwise matrix approach.

    Args:
        model: trained CDM model with get_all_knowledge_emb() method.
        q_matrix: Q-matrix, shape (n_exercises, n_concepts), numpy array.
        eval_logs: path to CSV or DataFrame with [user_id, question_id, correct].
            Conventions expected by this implementation:
            - user_id and question_id are 0-indexed
            - correct is binary (0/1)
        n_jobs: parallel jobs for joblib (-1 = all cores).

    Returns:
        float: DOA score in [0, 1], higher is better.
            If all concept-level scores are invalid (NaN), returns 0.0.
    """
    # Pass q_matrix to models (like MIRT) that need it for projection
    import inspect
    _sig = inspect.signature(model.get_all_knowledge_emb)
    if 'q_matrix' in _sig.parameters:
        mas_level = model.get_all_knowledge_emb(q_matrix=q_matrix)
    else:
        mas_level = model.get_all_knowledge_emb()
    if mas_level is None:
        print(f"Warning: {model.__class__.__name__} does not support DOA")
        return 0.0
    if torch.is_tensor(mas_level):
        mas_level = mas_level.detach().cpu().numpy()

    n_students = mas_level.shape[0]
    n_exercises = q_matrix.shape[0]

    r_matrix = _build_response_matrix(eval_logs, n_students, n_exercises)
    if r_matrix is None:
        return float('nan')

    know_n = q_matrix.shape[1]
    mas_dim = mas_level.shape[1]
    if mas_dim < know_n:
        print(f"Warning: mastery dimensions ({mas_dim}) < Q-matrix concepts ({know_n}), "
              f"DOA will only cover the first {mas_dim} concepts")
        know_n = mas_dim

    concept_question_ids = [np.flatnonzero(q_matrix[:, k] != 0) for k in range(know_n)]
    question_groups = _prepare_question_groups(r_matrix)

    doa_k_list = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
        joblib.delayed(_doa_for_concept)(
            mas_level, q_matrix, r_matrix, k,
            question_ids=concept_question_ids[k],
            question_groups=question_groups,
        )
        for k in range(know_n)
    )

    valid_scores = [v for v in doa_k_list if not np.isnan(v)]
    return np.mean(valid_scores) if valid_scores else 0.0
