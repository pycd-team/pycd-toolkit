import pandas as pd
import numpy as np
import os
import json
from .utils import sta_infos, write_txt, format_list2str

KEYS = ["user_id", "skill_id", "problem_id"]

def set_seed(seed):
    """设置全局随机种子，确保实验可重复性
    
    Args:
        seed (int): 随机种子
    """
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception as e:
        print("设置PyTorch种子失败，详情: ", e)
        pass
    import numpy as np
    np.random.seed(seed)
    import random as python_random
    python_random.seed(seed)
    # cuda环境设置
    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

def generate_consistent_random_order(df, seed=42):
    """为所有学生和问题生成一致的随机顺序
    
    Args:
        df (DataFrame): 原始数据框
        seed (int): 随机种子
        
    Returns:
        dict: 学生问题对到随机顺序的映射
    """
    set_seed(seed)
    
    # 获取所有唯一的学生-问题对
    student_problem_pairs = df[['user_id', 'problem_id']].drop_duplicates()
    
    # 为每个学生生成一致的随机顺序
    random_orders = {}
    
    # 对每个学生分别处理
    for student_id in student_problem_pairs['user_id'].unique():
        # 获取该学生的所有问题
        problems = student_problem_pairs[student_problem_pairs['user_id'] == student_id]['problem_id'].tolist()
        # 生成随机索引
        random_indices = np.random.permutation(len(problems))
        # 为每个问题分配一个随机顺序
        for idx, problem_id in enumerate(problems):
            random_orders[(student_id, problem_id)] = random_indices[idx]
    
    return random_orders

def create_consistent_id_mappings(df, write_file_base, seed=42):
    """为所有模式创建一致的ID映射
    
    Args:
        df (DataFrame): 预处理后的数据框
        write_file_base (str): 输出文件基础路径
        seed (int): 随机种子
        
    Returns:
        dict: ID映射字典
    """
    set_seed(seed)
    
    # 创建一致的ID映射
    id_mappings = {
        "user_id": {},
        "problem_id": {},
        "skill_id": {},
        "subskill_id": {}  # 为子技能创建映射
    }
    
    # 按字母顺序排序以确保一致性
    students = sorted(df['user_id'].unique())
    problems = sorted(df['problem_id'].unique())
    skills = sorted(df['skill_id'].unique())
    
    # 收集所有独立的子技能
    all_subskills = set()
    for skill in skills:
        # 处理复合技能ID，例如 "2_3_4"
        subskills = str(skill).split('_')
        for subskill in subskills:
            if subskill.strip():  # 确保子技能ID不为空
                all_subskills.add(subskill)
    
    # 排序子技能以确保一致性
    sorted_subskills = sorted(all_subskills)
    
    # 创建映射
    for i, student in enumerate(students):
        id_mappings["user_id"][str(student)] = i + 1
    
    for i, problem in enumerate(problems):
        id_mappings["problem_id"][str(problem)] = i + 1
    
    # 为复合技能ID创建映射 - 保持原始技能ID格式不变
    for i, skill in enumerate(skills):
        id_mappings["skill_id"][str(skill)] = i + 1
    
    # 为单独的子技能创建映射
    for i, subskill in enumerate(sorted_subskills):
        id_mappings["subskill_id"][str(subskill)] = i + 1
    
    # 保存映射
    mapping_file = os.path.join(os.path.dirname(write_file_base), "id_mapping.json")
    os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
    
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(id_mappings, f, indent=4)
    
    print(f"ID mapping saved to: {mapping_file}")
    
    return id_mappings

def process_data_with_consistent_order(read_file, write_file, mode=1, alpha=0.5, seed=42):
    """使用一致的随机顺序处理数据
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    # 加载数据
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    
    # 数据清洗和预处理
    clean_df = df.dropna(subset=["user_id", "problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 创建一致的ID映射 - 这应该在所有数据处理前完成
    write_file_base = os.path.dirname(write_file)
    id_mappings = create_consistent_id_mappings(clean_df, write_file_base, seed)
    
    # 为排序目的创建一个内部使用的子技能映射列
    # 注意：这只用于内部排序，不会影响最终输出的skill_id
    def map_subskills(skill_str):
        subskills = str(skill_str).split('_')
        # 将每个子技能映射到一个ID
        mapped_subskills = [id_mappings["subskill_id"].get(str(s), 0) for s in subskills if s.strip()]
        # 为了排序目的，可以将映射的子技能合并为一个字符串或数字
        # 这里简单地将第一个子技能的ID用于排序
        return mapped_subskills[0] if mapped_subskills else 0
    
    # 添加用于排序的映射子技能ID
    clean_df['skill_id_mapped'] = clean_df['skill_id'].apply(map_subskills)
    
    # 生成一致的随机顺序
    random_orders = generate_consistent_random_order(clean_df, seed)
    
    # 为数据添加随机顺序
    clean_df['random_order'] = clean_df.apply(lambda row: random_orders.get((row['user_id'], row['problem_id']), 0), axis=1)
    
    # 转换correct列为数值型，以便计算平均值
    clean_df['correct'] = clean_df['correct'].astype(float)
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个问题的第一次作答
        clean_df = clean_df.sort_values(by=['user_id', 'problem_id', 'order_id', 'tmp_index'])
        clean_df = clean_df.drop_duplicates(subset=['user_id', 'problem_id'], keep='first')
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
        print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = clean_df
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个问题的平均准确率
        avg_correct = clean_df.groupby(['user_id', 'problem_id']).agg({
            'correct': 'mean',
            'skill_id': 'first',
            'skill_id_mapped': 'first',
            'order_id': 'first',
            'tmp_index': 'first',
            'random_order': 'first'
        }).reset_index()
        
        # 计算每个问题被作答的次数
        attempt_counts = clean_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
        avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'problem_id'])
        
        # 打印多次尝试的信息
        multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
        print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
        print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = avg_correct
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        # 1. 计算每个学生对每个问题的平均准确率
        user_problem_avg = clean_df.groupby(['user_id', 'problem_id']).agg({
            'correct': 'mean',
            'skill_id': 'first',
            'skill_id_mapped': 'first',
            'order_id': 'first',
            'tmp_index': 'first',
            'random_order': 'first'
        }).reset_index()
        
        # 2. 计算每个问题的全局平均准确率
        problem_global_avg = clean_df.groupby('problem_id')['correct'].mean().reset_index(name='global_avg')
        
        # 3. 合并全局平均准确率
        merged_df = pd.merge(user_problem_avg, problem_global_avg, on='problem_id')
        
        # 4. 计算尝试次数
        attempt_counts = clean_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
        merged_df = pd.merge(merged_df, attempt_counts, on=['user_id', 'problem_id'])
        
        # 5. 对多次回答的问题应用加权平均
        multi_attempt_mask = merged_df['attempt_count'] > 1
        merged_df.loc[multi_attempt_mask, 'correct'] = (
            alpha * merged_df.loc[multi_attempt_mask, 'correct'] + 
            (1 - alpha) * merged_df.loc[multi_attempt_mask, 'global_avg']
        )
        
        # 打印多次尝试的信息
        multi_attempts = merged_df[multi_attempt_mask]
        print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
        print(f"Alpha value for weighting: {alpha}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(merged_df, KEYS, stares)
        print(f"Processed data after handling multiple attempts: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = merged_df
    
    # 处理用户交互数据
    user_inters = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    sorted_users = sorted(processed_df['user_id'].unique())
    
    for user in sorted_users:
        group = processed_df[processed_df['user_id'] == user]
        # 按照随机顺序排序，而不是原来的tmp_index
        group = group.sort_values('random_order')
        
        seq_len = len(group)
        seq_problems = group['problem_id'].tolist()
        seq_skills = group['skill_id'].tolist()
        seq_ans = group['correct'].tolist()
        seq_start_time = ['NA']
        seq_response_cost = ['NA']
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans)
        
        user_inters.append(
            [[str(user), str(seq_len)], 
             format_list2str(seq_problems), 
             format_list2str(seq_skills), 
             format_list2str(seq_ans), 
             seq_start_time, 
             seq_response_cost])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存技能映射字典以便后续使用 - 保持与原代码相同的输出格式
    skill_mapping_file = write_file.replace('.txt', '_skill_map.csv')
    os.makedirs(os.path.dirname(skill_mapping_file), exist_ok=True)
    
    with open(skill_mapping_file, 'w', encoding='utf-8') as f:
        f.write("skill,skill_id\n")
        for skill, id in sorted(id_mappings["skill_id"].items()):
            f.write(f"{skill},{id}\n")
    print(f"Skill mapping saved to: {skill_mapping_file}")
    
    # 额外保存子技能映射（可选，方便调试）
    subskill_mapping_file = write_file.replace('.txt', '_subskill_map.csv')
    with open(subskill_mapping_file, 'w', encoding='utf-8') as f:
        f.write("subskill,subskill_id\n")
        for subskill, id in sorted(id_mappings["subskill_id"].items()):
            f.write(f"{subskill},{id}\n")
    print(f"Subskill mapping saved to: {subskill_mapping_file}")
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_1(read_file, write_file, seed=42):
    """模式1: 保留每个用户对每个问题的第一次作答，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=1, seed=seed)

def read_data_from_csv_mode_2(read_file, write_file, seed=42):
    """模式2: 计算每个用户对每个问题的平均准确率，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=2, seed=seed)

def read_data_from_csv_mode_3(read_file, write_file, alpha=0.5, seed=42):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=3, alpha=alpha, seed=seed)