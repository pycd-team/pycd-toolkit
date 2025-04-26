# PYCD/data/dataset.py
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_question_mapping(mapping_path: str) -> dict:
    """
    从 JSON 文件加载题目 ID 映射关系。
    JSON 格式示例：{"questions": {"原始题目ID": 映射后索引, ...}}
    返回一个 dict，将原始题目ID（str）映射为新的连续索引（int）。
    """
    with open(mapping_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {str(orig): int(mapped) for orig, mapped in data['questions'].items()}

def load_q_matrix(
    q_matrix_path: str,
    question2idx: dict,
    num_exercises: int,
    num_concepts: int = None
) -> np.ndarray:
    """
    从文本文件加载 Q 矩阵，每行格式：原始题目ID:概念1,概念2,...
    返回形状 (num_exercises, num_concepts) 的多热矩阵。
    """
    lines = []
    max_k = -1
    with open(q_matrix_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ':' not in line:
                continue
            qid_str, concepts_str = line.split(':')
            concept_ids = [int(c) for c in concepts_str.split(',')]
            max_k = max(max_k, max(concept_ids))
            lines.append((qid_str, concept_ids))
    if num_concepts is None:
        num_concepts = max_k + 1

    qmat = np.zeros((num_exercises, num_concepts), dtype=np.float32)
    for qid_str, concept_ids in lines:
        if qid_str not in question2idx:
            continue
        q_idx = question2idx[qid_str]
        for k in concept_ids:
            qmat[q_idx, k] = 1.0
    return qmat

class RCDDataset(Dataset):
    """
    RCD任务数据集。
    返回 (student_idx, exercise_idx, q_vector, label)。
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

def get_datasets(
    mapping_path: str,
    q_matrix_path: str,
    item_count: int,
    concept_count: int,
    train_csv: str,
    valid_csv: str,
    test_csv: str
):
    """
    一次性加载映射、Q矩阵，并返回 train/valid/test 数据集。
    """
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(
        q_matrix_path, question2idx,
        num_exercises=item_count,
        num_concepts=concept_count
    )
    train_ds = CDMDataset(train_csv, question2idx, q_matrix)
    valid_ds = CDMDataset(valid_csv, question2idx, q_matrix)
    test_ds  = CDMDataset(test_csv,  question2idx, q_matrix)
    return train_ds, valid_ds, test_ds



