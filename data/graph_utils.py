# PYCD/data/graph_utils.py
import os
import json
import pandas as pd
import torch
import ast
def build_e_from_u(csv_paths, output_path):
    """
    构建 user → exercise 图 e_from_u.txt
    每条边是一个学生答过的一道题：user_id → exercise_id
    （注意：item_id 已是映射后的编号，无需再查映射表）
    """
    edges = set()
    for path in csv_paths:
        df = pd.read_csv(path)
        exer_n=df["question_id"].max()
        #user_n=df["user_id"].max()
        for _, row in df.iterrows():
            user = int(row['user_id'])+exer_n
            qid_mapped = int(row['question_id'])  # 已是映射 ID
            edges.add((user, qid_mapped))

    with open(output_path, 'w') as f:
        for u, e in sorted(edges):
            f.write(f"{u}\t{e}\n")
    print(f"[Graph] e_from_u.txt 写入 {len(edges)} 条边 → {output_path}")

def build_u_from_e(csv_paths, output_path):
    """
    构建 exercise → user 图 u_from_e.txt
    每条边是一个学生答过的一道题：exercise_id → user_id
    （注意：item_id 已是映射后的编号，无需再查映射表）
    """
    edges = set()
    for path in csv_paths:
        df = pd.read_csv(path)
        exer_n=df["question_id"].max()
        #user_n=df["user_id"].max()
        for _, row in df.iterrows():
            user = int(row['user_id'])+exer_n
            qid_mapped = int(row['question_id'])  # 已是映射 ID
            edges.add((qid_mapped,user))

    with open(output_path, 'w') as f:
        for e, u in sorted(edges):
            f.write(f"{e}\t{u}\n")
    print(f"[Graph] u_from_e.txt 写入 {len(edges)} 条边 → {output_path}")
    


def build_k_from_e(q_matrix_path,output_path):
    """
    构建 exercise → concept 图 k_from_e.txt
    每条边是一道题与其对应知识点的连接（注意：q_matrix.txt里是冒号分隔）
    """


    edges = set()
    with open(q_matrix_path, 'r', encoding='utf-8') as f:
        edges = set()
        
        df = pd.read_csv(q_matrix_path)
        df['concept_ids']=df['concept_ids'].apply(lambda x: ast.literal_eval(x))
        df=df.explode('concept_ids')
        exer_n=df["question_id"].max()
        #user_n=df["user_id"].max()
        for _, row in df.iterrows():
            kc = int(row['concept_ids'])-1+exer_n
            qid_mapped = int(row['question_id'])  # 已是映射 ID
            edges.add((qid_mapped,kc))

    with open(output_path, 'w') as f:
        for e, k in sorted(edges):
            f.write(f"{e}\t{k}\n")
    print(f"[Graph] k_from_e.txt 写入 {len(edges)} 条边 → {output_path}")

def build_e_from_k(q_matrix_path, output_path):
    """
    构建 concept → exercise 图 e_from_k.txt
    每条边是一道题与其对应知识点的连接（注意：q_matrix.txt里是冒号分隔）
    """
 

    edges = set()
    with open(q_matrix_path, 'r', encoding='utf-8') as f:
        edges = set()
        
        df = pd.read_csv(q_matrix_path)
        df['concept_ids']=df['concept_ids'].apply(lambda x: ast.literal_eval(x))
        df=df.explode('concept_ids')
        exer_n=df["question_id"].max()
        #user_n=df["user_id"].max()
        for _, row in df.iterrows():
            kc = int(row['concept_ids'])-1+exer_n
            qid_mapped = int(row['question_id'])  # 已是映射 ID
            edges.add((kc,qid_mapped))

    with open(output_path, 'w') as f:
        for k, e in sorted(edges):
            f.write(f"{k}\t{e}\n")
    print(f"[Graph] e_from_k.txt 写入 {len(edges)} 条边 → {output_path}")


def build_k_directed(data_txt_path, output_path):
    """
    构建知识点先修图 K_Directed.txt
    从 data.txt 中提取每个学生的知识点序列，形成知识点之间的先后边
    """
    edges = set()
    with open(data_txt_path, 'r') as f:
        lines = f.readlines()
        for i in range(0, len(lines), 6):  # 每6行为一个学生
            if i + 2 >= len(lines):
                continue
            kc_line = lines[i+2].strip()
            if kc_line == 'NA':
                continue
            kcs = kc_line.split(',')
            for j in range(1, len(kcs)):
                prev_kc = kcs[j-1]
                curr_kc = kcs[j]
                if prev_kc.isdigit() and curr_kc.isdigit():
                    edges.add((int(prev_kc)-1, int(curr_kc)-1))

    with open(output_path, 'w') as f:
        for src, dst in sorted(edges):
            f.write(f"{src}\t{dst}\n")
    print(f"[Graph] K_Directed.txt 写入 {len(edges)} 条边 → {output_path}")

def build_k_undirected(data_txt_path, output_path):
    """
    构建知识点先修图 K_Undirected.txt
    从 data.txt 中提取每个学生的知识点序列，形成知识点之间的先后边
    """
    edges = set()
    with open(data_txt_path, 'r') as f:
        lines = f.readlines()
        for i in range(0, len(lines), 6):  # 每6行为一个学生
            if i + 2 >= len(lines):
                continue
            kc_line = lines[i+2].strip()
            if kc_line == 'NA':
                continue
            kcs = kc_line.split(',')
            for j in range(1, len(kcs)):
                prev_kc = kcs[j-1]
                curr_kc = kcs[j]
                if prev_kc.isdigit() and curr_kc.isdigit():
                    edges.add((int(prev_kc)-1, int(curr_kc)-1))
                    edges.add((int(prev_kc)-1, int(curr_kc)-1))

    with open(output_path, 'w') as f:
        for src, dst in sorted(edges):
            f.write(f"{src}\t{dst}\n")
    print(f"[Graph] K_Undirected.txt 写入 {len(edges)} 条边 → {output_path}")

def load_edge_index_from_txt(path):
    edges = []
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                edges.append((int(parts[0]), int(parts[1])))
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

def load_rcd_graphs(dataset_dir: str) -> tuple:
    """
    自动检测并加载/构建 RCD 所需三张图：
    - u_from_e.txt
    - e_from_k.txt
    - K_Directed.txt
    若不存在，则调用 build_xxx 构建并保存
    """
    ue_path = os.path.join(dataset_dir, 'u_from_e.txt')
    eu_path = os.path.join(dataset_dir, 'e_from_u.txt')
    ek_path = os.path.join(dataset_dir, 'e_from_k.txt')
    ke_path = os.path.join(dataset_dir, 'k_from_e.txt')
    kk_path = os.path.join(dataset_dir, 'K_Directed.txt')
    kk_undirected_path = os.path.join(dataset_dir, 'K_Undirected.txt')

    id_map = os.path.join(dataset_dir, 'id_mapping.json')
    q_matrix = os.path.join(dataset_dir, 'q_matrix.csv')
    data_txt = os.path.join(dataset_dir, 'data.txt')

    if not os.path.exists(ue_path):
        build_u_from_e([
            os.path.join(dataset_dir, 'train.csv'),
            os.path.join(dataset_dir, 'valid.csv'),
            os.path.join(dataset_dir, 'test.csv')
        ], ue_path)
    if not os.path.exists(eu_path):
        build_e_from_u([
            os.path.join(dataset_dir, 'train.csv'),
            os.path.join(dataset_dir, 'valid.csv'),
            os.path.join(dataset_dir, 'test.csv')
        ], eu_path)

    if not os.path.exists(ek_path):
        build_e_from_k(q_matrix, ek_path)
    if not os.path.exists(ke_path):
        build_k_from_e(q_matrix, ke_path)

    if not os.path.exists(kk_path):
        build_k_directed(data_txt, kk_path)
    if not os.path.exists(kk_undirected_path):
        build_k_undirected(data_txt, kk_undirected_path)

    return (
        load_edge_index_from_txt(ue_path),
        load_edge_index_from_txt(eu_path),
        load_edge_index_from_txt(ek_path),
        load_edge_index_from_txt(ke_path),
        load_edge_index_from_txt(kk_path),
        load_edge_index_from_txt(kk_undirected_path))