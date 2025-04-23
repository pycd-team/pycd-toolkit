# pycd/data/dataset.py
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_question_mapping(mapping_path: str) -> dict:
    """
    从 JSON 文件加载题目 ID 映射关系。
    JSON 格式示例：
    {
        "questions": {"原始题目ID": 映射后索引, ...}
    }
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
    从文本文件加载 Q 矩阵，每行格式：
    原始题目ID:概念1,概念2,...
    如果未提供 num_concepts，则自动计算最大概念ID + 1。
    返回形状 (num_exercises, num_concepts) 的多热矩阵。
    """
    # 先读取所有行，提取映射题目与概念列表，同时找出最大概念编号
    lines = []
    max_k = -1
    with open(q_matrix_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            qid_str, concepts_str = line.split(':')
            concept_ids = [int(c) for c in concepts_str.split(',')]
            max_k = max(max_k, max(concept_ids))
            lines.append((qid_str, concept_ids))
    # 如果未传入 num_concepts，则按最大编号加一
    if num_concepts is None:
        num_concepts = max_k + 1

    # 初始化多热 Q 矩阵
    qmat = np.zeros((num_exercises, num_concepts), dtype=np.float32)
    for qid_str, concept_ids in lines:
        if qid_str not in question2idx:
            continue
        q_idx = question2idx[qid_str]
        for k in concept_ids:
            qmat[q_idx, k] = 1.0
    return qmat


class CDMDataset(Dataset):
    """
    认知诊断任务数据集。
    返回 (student_idx, exercise_idx, q_vector, label)。
    """
    def __init__(
        self,
        csv_path: str,
        question2idx: dict,
        q_matrix: np.ndarray,
        user2idx: dict = None,
        normalize_label: bool = True
    ):
        df = pd.read_csv(csv_path)
        # 映射题目 ID
        df['q_idx'] = df['question_id'].astype(str).map(question2idx)
        # 映射用户 ID（如果提供映射）
        if user2idx is not None:
            df['u_idx'] = df['user_id'].astype(str).map(user2idx)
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
    一次性加载映射、Q 矩阵，并返回 train/valid/test 数据集。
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


