# PYCD/data/dataset.py
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_question_mapping(mapping_path: str) -> dict:
    """
    Load question ID mapping from a JSON file.
    JSON format example: {"questions": {"original_question_ID": mapped_index, ...}}
    Returns a dict mapping original question IDs (str) to new consecutive indices (int).
    """
    with open(mapping_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {str(orig): int(mapped) for orig, mapped in data['questions'].items()}


def load_q_matrix(
    q_matrix_path: str,
    question2idx: dict = None,
    num_exercises: int = None,
    num_concepts: int = None,
    auto_compress: bool = False  # Parameter to control whether to auto-compress
) -> np.ndarray:
    """
    Load Q-matrix from a CSV file.

    CSV format:
    question_id,concept_ids
    0,"[9]"
    1,"[77, 88, 21]"

    Parameters:
    -----------
    q_matrix_path: str
        Path to the Q-matrix CSV file
    question2idx: dict
        Question ID mapping; can be None if mapped IDs are already used in the CSV
    num_exercises: int
        Number of exercises; auto-computed if None
    num_concepts: int
        Number of concepts; auto-computed if None
    auto_compress: bool
        Whether to auto-compress unused columns, default False

    Returns:
    --------
    np.ndarray
        Multi-hot Q-matrix of shape (num_exercises, num_concepts)
    """
    
    # Read CSV file
    df = pd.read_csv(q_matrix_path)

    # Ensure column names are correct
    if 'question_id' not in df.columns or 'concept_ids' not in df.columns:
        raise ValueError(f"CSV file must contain question_id and concept_ids columns, actual columns: {df.columns}")

    # If number of exercises is not specified, compute from data
    if num_exercises is None:
        if question2idx is not None:
            num_exercises = len(question2idx)
        else:
            num_exercises = df['question_id'].max() + 1

    # Parse concept_ids column and find the maximum concept ID
    all_concepts = set()
    concept_usage = {}  # Track usage count of each concept ID
    rows = []
    
    for _, row in df.iterrows():
        item_id = row['question_id']
        # Parse concept ID string into a list
        try:
            # Try multiple format parsers
            concept_str = row['concept_ids']

            # If it's a string, convert to a Python object
            if isinstance(concept_str, str):
                # Try multiple possible formats
                try:
                    # Standard JSON format
                    concept_ids = json.loads(concept_str.replace("'", '"'))
                except:
                    try:
                        # Python list string
                        concept_ids = eval(concept_str)
                    except:
                        # Simple comma-separated numbers
                        concept_ids = [int(c.strip()) for c in concept_str.strip('[]').split(',') if c.strip()]
            else:
                # Already a list or other object
                concept_ids = concept_str

            # Ensure concept_ids is a list
            if not isinstance(concept_ids, list):
                concept_ids = [concept_ids]

            # Update the set of all concepts
            all_concepts.update(concept_ids)

            # Update concept usage count
            for cid in concept_ids:
                if cid in concept_usage:
                    concept_usage[cid] += 1
                else:
                    concept_usage[cid] = 1
            
            # If question ID mapping exists, apply it
            if question2idx is not None:
                if str(item_id) in question2idx:
                    mapped_id = question2idx[str(item_id)]
                else:
                    # Skip unmapped questions
                    print(f"Warning: Question ID {item_id} not found in mapping, will be skipped")
                    continue
            else:
                mapped_id = item_id
            
            rows.append((mapped_id, concept_ids))
        except Exception as e:
            print(f"Error parsing row {row}: {e}")
    
    # If number of concepts is not specified, use the maximum concept ID found + 1
    if num_concepts is None:
        if all_concepts:
            num_concepts = max(all_concepts) + 1
        else:
            num_concepts = 1
            print("Warning: No concept IDs found")


    # Create and populate multi-hot Q-matrix
    q_matrix = np.zeros((num_exercises, num_concepts), dtype=np.float32)
    
    for item_id, concept_ids in rows:
        for concept_id in concept_ids:
            if concept_id < num_concepts:
                q_matrix[item_id, concept_id] = 1.0
    
    # Check Q-matrix usage
    used_concepts = np.sum(q_matrix, axis=0) > 0
    actual_used_count = np.sum(used_concepts)

    # Find unused concept IDs
    unused_concepts = np.where(np.sum(q_matrix, axis=0) == 0)[0]

    # If needed and the number of concepts is clearly unreasonable, return compressed matrix
    if auto_compress and actual_used_count < num_concepts * 0.8:  # If less than 80% of concepts are used
        # Keep only non-zero columns
        nonzero_cols = np.where(used_concepts)[0]
        compressed_q_matrix = q_matrix[:, nonzero_cols]
        # print(f"Compressed Q-matrix shape: {compressed_q_matrix.shape}")
        return compressed_q_matrix
    
    return q_matrix

class RCDDataset(Dataset):
    """
    Dataset for RCD task.
    Returns (student_idx, exercise_idx, q_vector, label).
    """
    def __init__(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.samples = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]
        user_id = data['user_id']
        exer_id = data['exer_id']
        q_vector = torch.tensor(data['q_vector'], dtype=torch.float)
        label = data['correct']
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(exer_id, dtype=torch.long),
            q_vector,
            torch.tensor(label, dtype=torch.float)
        )

# class CDMDataset(Dataset):
#     """
#     Dataset for cognitive diagnosis task.
#     Returns (student_idx, exercise_idx, q_vector, label).
#     """
#     def __init__(
#         self,
#         csv_path: str,
#         question2idx: dict,
#         q_matrix: np.ndarray,
#         user2idx: dict = None,
#         normalize_label: bool = True
#     ):
#         df = pd.read_csv(csv_path)
#         # Map question IDs
#         df['q_idx'] = df['question_id'].astype(int)
#         # Map user IDs (if mapping is provided)
#         if user2idx is not None:
#             df['u_idx'] = df['user_id'].astype(int)
#         else:
#             df['u_idx'] = df['user_id'].astype(int)
#         df = df.dropna(subset=['q_idx', 'u_idx', 'correct'])
#         df['q_idx'] = df['q_idx'].astype(int)
#         df['u_idx'] = df['u_idx'].astype(int)
#         self.user_idxs = df['u_idx'].values
#         self.q_idxs = df['q_idx'].values
#         labels = df['correct'].astype(np.float32).values
#         if normalize_label:
#             max_label = labels.max()
#             if max_label > 1.0:
#                 labels = labels / max_label
#         self.labels = labels
#         self.q_matrix = torch.from_numpy(q_matrix)

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         u = self.user_idxs[idx]
#         q = self.q_idxs[idx]
#         label = self.labels[idx]
#         q_vector = self.q_matrix[q]
#         return (
#             torch.tensor(u, dtype=torch.long),
#             torch.tensor(q, dtype=torch.long),
#             q_vector,
#             torch.tensor(label, dtype=torch.float)
#         )
class CDMDataset(Dataset):
    """
    Dataset for cognitive diagnosis task.
    Returns (student_idx, exercise_idx, q_vector, label).
    Supports cross-validation.
    """
    def __init__(
        self,
        csv_path: str,
        question2idx: dict,
        q_matrix: np.ndarray,
        user2idx: dict = None,
        normalize_label: bool = True,
        fold_mode: str = None,  # 'train', 'valid', or None
        fold: int = None,       # Current fold number
        is_test: bool = False   # Whether this is the test set
    ):
        df = pd.read_csv(csv_path)
        
        # Handle cross-validation data filtering
        if not is_test and fold_mode and fold is not None and 'fold' in df.columns:
            if fold_mode == 'valid':
                # Validation set: select data from the specified fold
                df = df[df['fold'] == fold].copy()
            elif fold_mode == 'train':
                # Training set: select all data except the specified fold
                df = df[df['fold'] != fold].copy()

            if len(df) == 0:
                raise ValueError(f"Dataset is empty after filtering! fold_mode={fold_mode}, fold={fold}")
        
        # Map question IDs
        df['q_idx'] = df['question_id'].astype(int)
        # Map user IDs (if mapping is provided)
        if user2idx is not None:
            df['u_idx'] = df['user_id'].astype(int)
        else:
            df['u_idx'] = df['user_id'].astype(int)
        df = df.dropna(subset=['q_idx', 'u_idx', 'correct'])
        df['q_idx'] = df['q_idx'].astype(int)
        df['u_idx'] = df['u_idx'].astype(int)
        self.user_idxs = df['u_idx'].values
        self.q_idxs = df['q_idx'].values
        labels = df['correct'].astype(np.float32).values
        if normalize_label:
            max_label = labels.max()
            if max_label > 1.0:
                labels = labels / max_label
        self.labels = labels
        self.q_matrix = torch.from_numpy(q_matrix)
    
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        u = self.user_idxs[idx]
        q = self.q_idxs[idx]
        label = self.labels[idx]
        q_vector = self.q_matrix[q]
        return (
            torch.tensor(u, dtype=torch.long),
            torch.tensor(q, dtype=torch.long),
            q_vector,
            torch.tensor(label, dtype=torch.float)
        )
# def get_datasets(
#     mapping_path: str,
#     q_matrix_path: str,
#     item_count: int,
#     concept_count: int,
#     train_csv: str,
#     valid_csv: str,
#     test_csv: str
# ):
#     """
#     Load mapping and Q-matrix at once, and return train/valid/test datasets.
#     """
#     question2idx = load_question_mapping(mapping_path)
#     q_matrix = load_q_matrix(q_matrix_path, None,
#                            num_exercises=len(question2idx),
#                            num_concepts=None)
#     train_ds = CDMDataset(train_csv, question2idx, q_matrix)
#     valid_ds = CDMDataset(valid_csv, question2idx, q_matrix)
#     test_ds  = CDMDataset(test_csv,  question2idx, q_matrix)
#     return train_ds, valid_ds, test_ds



def get_datasets(
    mapping_path: str,
    q_matrix_path: str,
    item_count: int,
    concept_count: int,
    train_valid_csv: str,
    test_csv: str,
    fold: int = 0  # Current fold to use
):
    """
    Load mapping and Q-matrix at once, and return cross-validated train/valid/test datasets.
    """
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None,
                           num_exercises=len(question2idx),
                           num_concepts=None)
    
    # Create train and validation datasets
    train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix,
                         fold_mode='train', fold=fold)
    valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix,
                         fold_mode='valid', fold=fold)

    # Create test dataset
    test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    
    return train_ds, valid_ds, test_ds