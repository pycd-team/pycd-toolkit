# PYCD/data/utils.py
import os
import json
import pandas as pd
import numpy as np

def convert_csv_to_json(csv_path, q_matrix, out_path):
    """
    将原始 CSV（包含 user_id, question_id, correct）转换为 JSON，
    同时添加该题对应的 q_vector（来自 Q 矩阵）
    """
    df = pd.read_csv(csv_path)
    samples = []
    for _, row in df.iterrows():
        qid = int(row['question_id'])
        uid = int(row['user_id'])
        label = float(row['correct'])
        q_vec = q_matrix[qid].tolist()
        samples.append({
            'user_id': uid,
            'exer_id': qid,
            'correct': label,
            'q_vector': q_vec
        })
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(samples, f)
    print(f"[Convert] {csv_path} → {out_path}")

def batch_convert_all_splits(data_dir):
    """
    检查并批量将 train.csv, valid.csv, test.csv 转换为 JSON 格式，附加 q_vector
    要求同时存在：
    - id_mapping.json（用于索引）
    - q_matrix.txt（用于题目-知识点映射）
    """
    id_map_path = os.path.join(data_dir, 'id_mapping.json')
    qmat_path = os.path.join(data_dir, 'q_matrix.txt')
    train_csv = os.path.join(data_dir, 'train.csv')
    valid_csv = os.path.join(data_dir, 'valid.csv')
    test_csv  = os.path.join(data_dir, 'test.csv')

    train_json = os.path.join(data_dir, 'train_set.json')
    valid_json = os.path.join(data_dir, 'valid_set.json')
    test_json  = os.path.join(data_dir, 'test_set.json')

    if all(os.path.exists(p) for p in [train_json, valid_json, test_json]):
        return  # 已经存在无需转换

    with open(id_map_path, 'r', encoding='utf-8') as f:
        qid_map = json.load(f)['questions']  # 原始题号 → 连续题号

    max_qid = max(qid_map.values()) + 1
    max_k = 0
    raw_map = {}
    with open(qmat_path, 'r', encoding='utf-8') as f:
        for line in f:
            if ':' not in line:
                continue
            qid_str, kcs_str = line.strip().split(':')
            kcs = [int(k) for k in kcs_str.split(',') if k.isdigit()]
            if qid_str in qid_map:
                qid = qid_map[qid_str]
                raw_map[qid] = kcs
                max_k = max(max_k, *kcs)

    q_matrix = np.zeros((max_qid, max_k + 1), dtype=np.float32)
    for qid, kc_list in raw_map.items():
        for k in kc_list:
            q_matrix[qid, k] = 1.0

    convert_csv_to_json(train_csv, q_matrix, train_json)
    convert_csv_to_json(valid_csv, q_matrix, valid_json)
    convert_csv_to_json(test_csv,  q_matrix, test_json)