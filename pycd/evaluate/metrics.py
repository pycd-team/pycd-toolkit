# PYCD/pycd/evaluate/metrics.py
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error
import random
DEFAULT_STUDENT_PAIR_BATCH_SIZE=10000
def accuracy(model,trues, preds,extra_params, threshold=0.5):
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


def auc(model,trues, preds,extra_params):
    """
    Area Under the Receiver Operating Characteristic Curve (AUC).

    Args:
        trues: list or array of true labels (0 or 1)
        preds: list or array of predicted probabilities

    Returns:
        float: AUC score
    """
    return roc_auc_score(trues, preds)


def rmse(model,trues, preds,extra_params,):
    """
    Root Mean Squared Error.

    Args:
        trues: list or array of true values
        preds: list or array of predicted values

    Returns:
        float: RMSE
    """
    return mean_squared_error(trues, preds, squared=False)


def doa(model, trues, preds, extra_params, student_pair_batch_size=None,sample_logs_ratio=1,replace=False,sample_logs_seed=3407,sample_concepts_ratio=1,sample_concepts_seed=3407):
    """
    Vectorized and memory-optimized Degree of Agreement (DOA) with progress bars.

    Args:
        model: The cognitive diagnosis model instance.
        trues: True labels (not directly used).
        preds: Predictions (not directly used).
        extra_params (dict): Dictionary containing:
            q_matrix (np.ndarray): shape (n_exercises, n_concepts)
            eval_logs (str or pd.DataFrame): Path to CSV or DataFrame.
        student_pair_batch_size (int, optional): Number of student pairs to process in one batch.
                                                 Defaults to DEFAULT_STUDENT_PAIR_BATCH_SIZE.

    Returns:
        float: average DOA across concepts, or np.nan if not computable.
    """
    if student_pair_batch_size is None:
        student_pair_batch_size = DEFAULT_STUDENT_PAIR_BATCH_SIZE

    q_matrix = extra_params["q_matrix"]
    eval_logs_source = extra_params["eval_logs"]

    # --- Log Loading and Preprocessing (same as before) ---
    if isinstance(eval_logs_source, str):
        try:
            # Wrap pandas read_csv if it's expected to be slow, though usually fast
            # For very large files, consider chunked reading if applicable
            logs = pd.read_csv(eval_logs_source)
            logs=logs.sample(frac=sample_logs_ratio, replace=replace,random_state=sample_logs_seed)
            
        except FileNotFoundError:
            print(f"Error: Log file not found at {eval_logs_source}")
            return float('nan')
    elif isinstance(eval_logs_source, pd.DataFrame):
        logs = eval_logs_source.copy()
        logs=logs.sample(frac=sample_logs_ratio, replace=replace,random_state=sample_logs_seed)
        
    else:
        raise ValueError("eval_logs must be a path to a CSV file or a pandas DataFrame.")

    required_cols = ['user_id', 'question_id', 'correct']
    for col in required_cols:
        if col not in logs.columns:
            print(f"Error: Log data missing required column '{col}'.")
            return float('nan')
        logs[col] = pd.to_numeric(logs[col], errors='coerce')

    logs.dropna(subset=required_cols, inplace=True)
    
    proficiencies = model.get_all_knowledge_emb()
    if not isinstance(proficiencies, np.ndarray):
        proficiencies = np.array(proficiencies, dtype=np.float32)
    elif proficiencies.dtype != np.float32:
        proficiencies = proficiencies.astype(np.float32)

    n_students, n_concepts = proficiencies.shape
    n_exercises = q_matrix.shape[0]

    responses = np.full((n_students, n_exercises), np.nan, dtype=np.float32)

    if not logs.empty:
        s_ids = (logs['user_id'].values - 1)
        e_ids = (logs['question_id'].values - 1)
        r_values = logs['correct'].values.astype(np.float32)

        valid_s_mask = (s_ids >= 0) & (s_ids < n_students)
        valid_e_mask = (e_ids >= 0) & (e_ids < n_exercises)
        valid_mask = valid_s_mask & valid_e_mask
        
        s_ids_valid_int = s_ids[valid_mask].astype(int)
        e_ids_valid_int = e_ids[valid_mask].astype(int)

        if s_ids_valid_int.size > 0:
            responses[s_ids_valid_int, e_ids_valid_int] = r_values[valid_mask]
    # --- End Log Loading and Preprocessing ---

    # --- Concept Sampling Logic based on fraction ---
    concept_indices_to_process = list(range(n_concepts)) # Default to all concepts (as a list for random.sample)

    if n_concepts > 0 and \
       sample_concepts_ratio is not None and \
       0.0 < sample_concepts_ratio < 1.0:
        
        num_to_sample = int(np.ceil(n_concepts * sample_concepts_ratio))
        # Ensure num_to_sample is at least 1 if fraction > 0 and n_concepts > 0,
        # and not more than n_concepts.
        num_to_sample = max(1, min(num_to_sample, n_concepts))


        if num_to_sample < n_concepts: # Only sample if we are actually reducing the number
            print(f"Sampling {num_to_sample} concepts ({sample_concepts_ratio*100:.1f}%) out of {n_concepts} total concepts.")
            concept_indices_to_process = sorted(random.sample(concept_indices_to_process, num_to_sample))
        else: # num_to_sample might be equal to n_concepts due to ceil or if fraction is close to 1
            print(f"Sample fraction ({sample_concepts_ratio*100:.1f}%) results in using all {n_concepts} concepts. No sampling performed.")
            # concept_indices_to_process remains the full list
    elif sample_concepts_ratio is not None: # Handle cases where fraction is <=0 or >=1
        print(f"Info: sample_concepts_ratio ({sample_concepts_ratio}) is not in (0, 1). Using all {n_concepts} concepts.")
        # concept_indices_to_process remains the full list

    if not concept_indices_to_process and n_concepts > 0:
        # This case should ideally not be hit if logic above is correct, but as a safeguard
        print("Warning: No concepts selected for processing, but total concepts > 0. Reverting to all concepts.")
        concept_indices_to_process = list(range(n_concepts))
    elif not concept_indices_to_process and n_concepts == 0:
        print("Warning: No concepts available to process.")
        return float('nan')
    # --- End Concept Sampling Logic ---

    doa_scores = []
    # tqdm description updated based on whether sampling occurred
    desc_text = f"Processing {len(concept_indices_to_process)}/{n_concepts} Concepts"
    if len(concept_indices_to_process) == n_concepts:
        desc_text = f"Processing all {n_concepts} Concepts"
    
    for k in tqdm(concept_indices_to_process, desc=desc_text):
        prof_k = proficiencies[:, k]

        a_idx, b_idx = np.where(prof_k[:, None] > prof_k[None, :])
        Z = len(a_idx)
        if Z == 0:
            continue

        ex_idxs = np.where(q_matrix[:, k] == 1)[0]
        if len(ex_idxs) == 0:
            continue

        accumulated_sum_pair_ratios = 0.0
        num_batches = (Z + student_pair_batch_size - 1) // student_pair_batch_size
        
        for i_batch in range(num_batches):
            start_idx = i_batch * student_pair_batch_size
            end_idx = min(Z, (i_batch + 1) * student_pair_batch_size)
            
            current_a_idx_batch = a_idx[start_idx:end_idx]
            current_b_idx_batch = b_idx[start_idx:end_idx]
            
            if len(current_a_idx_batch) == 0:
                continue

            responses_a_k_batch = responses[current_a_idx_batch][:, ex_idxs]
            responses_b_k_batch = responses[current_b_idx_batch][:, ex_idxs]
            mask_ab_batch = ~np.isnan(responses_a_k_batch) & ~np.isnan(responses_b_k_batch)
            cnt_ab_batch = np.sum(mask_ab_batch, axis=1)
            num_a_greater_b_batch = np.sum(
                (responses_a_k_batch > responses_b_k_batch) & mask_ab_batch,
                axis=1
            )
            pair_ratios_batch = np.zeros_like(num_a_greater_b_batch, dtype=np.float32)
            valid_pairs_mask_batch = cnt_ab_batch > 0
            
            if np.any(valid_pairs_mask_batch):
                pair_ratios_batch[valid_pairs_mask_batch] = \
                    num_a_greater_b_batch[valid_pairs_mask_batch].astype(np.float32) / \
                    cnt_ab_batch[valid_pairs_mask_batch].astype(np.float32)

            accumulated_sum_pair_ratios += np.sum(pair_ratios_batch)
            
            del responses_a_k_batch, responses_b_k_batch, mask_ab_batch
            del cnt_ab_batch, num_a_greater_b_batch, pair_ratios_batch, valid_pairs_mask_batch

        if Z > 0:
            doa_k = accumulated_sum_pair_ratios / Z
            doa_scores.append(doa_k)

    if not doa_scores:
        return float('nan')
    
    final_doa = float(np.mean(doa_scores))
    return final_doa
