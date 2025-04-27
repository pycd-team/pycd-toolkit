import pandas as pd
import numpy as np
import os
import json
from .utils import sta_infos, write_txt, format_list2str, split_sequences_by_time_gap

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
    student_problem_pairs = df[['studentId', 'problemId']].drop_duplicates()
    
    # 为每个学生生成一致的随机顺序
    random_orders = {}
    
    # 对每个学生分别处理
    for student_id in student_problem_pairs['studentId'].unique():
        # 获取该学生的所有问题
        problems = student_problem_pairs[student_problem_pairs['studentId'] == student_id]['problemId'].tolist()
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
        "studentId": {},
        "problemId": {},
        "skill": {}
    }
    
    # 按字母顺序排序以确保一致性
    students = sorted(df['studentId'].unique())
    problems = sorted(df['problemId'].unique())
    skills = sorted(df['skill'].unique())
    
    # 创建映射
    for i, student in enumerate(students):
        id_mappings["studentId"][str(student)] = i + 1
    
    for i, problem in enumerate(problems):
        id_mappings["problemId"][str(problem)] = i + 1
    
    for i, skill in enumerate(skills):
        id_mappings["skill"][str(skill)] = i + 1
    
    # 保存映射
    mapping_file = os.path.join(os.path.dirname(write_file_base), "id_mapping.json")
    os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
    
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(id_mappings, f, indent=4)
    
    print(f"ID mapping saved to: {mapping_file}")
    
    return id_mappings

def process_data_with_consistent_order(read_file, write_file, mode=1, time_gap_weeks=0, alpha=0.5, seed=42):
    """使用一致的随机顺序处理数据
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    KEYS = ["studentId", "skill", "problemId"]
    
    # 加载数据
    df = pd.read_csv(read_file, encoding='utf-8', low_memory=False)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(
        f"original interaction num: {df.shape[0]}, user num: {df['studentId'].nunique()}, question num: {df['problemId'].nunique()}, "
        f"concept num: {df['skill'].nunique()}, avg(ins) per s:{avgins}, avg(c) per q:{avgcq}, na:{na}")
    
    # 首先创建一致的ID映射 - 这应该在所有数据处理前完成
    write_file_base = os.path.dirname(write_file)
    
    # 数据清洗和预处理 - 在生成ID映射前进行基本的清洗
    df["index"] = range(len(df))
    df = df.dropna(subset=["studentId", "problemId", "correct", "skill", "startTime"])
    df = df[df['correct'].isin([0, 1])]
    
    # 生成一致的ID映射
    id_mappings = create_consistent_id_mappings(df, write_file_base, seed)
    
    # 创建技能映射字典 - 使用已经生成的ID映射
    df['skill_id'] = df['skill'].apply(lambda x: id_mappings["skill"][str(x)])
    
    # 继续预处理
    df.loc[:, 'timeTaken'] = df['timeTaken'].apply(lambda x: round(x * 1000))
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 保留需要的列
    df = df[["index", "studentId", "problemId", "skill", "skill_id", "correct", "timeTaken", "startTime"]]
    
    # 转换时间戳为毫秒
    df.loc[:, 'startTime'] = df.loc[:, 'startTime'].apply(lambda t: int(t) * 1000)
    df['correct'] = df['correct'].astype(float)  # 确保可以计算平均值
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df, time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 生成一致的随机顺序
    random_orders = generate_consistent_random_order(df, seed)
    
    # 为数据添加随机顺序
    df['random_order'] = df.apply(lambda row: random_orders.get((row['studentId'], row['problemId']), 0), axis=1)
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个问题的第一次作答
        clean_df = df.sort_values(by=['studentId', 'problemId', 'startTime', 'index'])
        clean_df = clean_df.drop_duplicates(subset=['studentId', 'problemId'], keep='first')
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
        print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = clean_df
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个问题的平均准确率
        avg_correct = df.groupby(['studentId', 'problemId']).agg({
            'correct': 'mean',
            'skill': 'first',
            'skill_id': 'first',
            'random_order': 'first',
            'startTime': 'min',
            'timeTaken': 'mean'
        }).reset_index()
        
        # 计算每个问题被作答的次数
        attempt_counts = df.groupby(['studentId', 'problemId']).size().reset_index(name='attempt_count')
        avg_correct = pd.merge(avg_correct, attempt_counts, on=['studentId', 'problemId'])
        
        # 打印多次尝试的信息
        multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
        print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
        print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = avg_correct
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        # 1. 计算每个学生对每个问题的平均准确率
        user_problem_avg = df.groupby(['studentId', 'problemId']).agg({
            'correct': 'mean',
            'skill': 'first',
            'skill_id': 'first',
            'random_order': 'first',
            'startTime': 'min',
            'timeTaken': 'mean'
        }).reset_index()
        
        # 2. 计算每个问题的全局平均准确率
        problem_global_avg = df.groupby('problemId')['correct'].mean().reset_index(name='global_avg')
        
        # 3. 合并全局平均准确率
        merged_df = pd.merge(user_problem_avg, problem_global_avg, on='problemId')
        
        # 4. 计算尝试次数
        attempt_counts = df.groupby(['studentId', 'problemId']).size().reset_index(name='attempt_count')
        merged_df = pd.merge(merged_df, attempt_counts, on=['studentId', 'problemId'])
        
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
    user_inter = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    if time_gap_weeks > 0:
        # 当应用时间间隔切分时，使用字符串排序
        sorted_students = sorted(processed_df['studentId'].unique(), key=str)
    else:
        # 未应用时间间隔切分时，使用默认排序
        sorted_students = sorted(processed_df['studentId'].unique())
    
    
    for student in sorted_students:
        group = processed_df[processed_df['studentId'] == student]
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_len = len(group)
        
        # 提取数据
        seq_problems = [int(prob) for prob in group['problemId']]
        seq_skills = [int(skill_id) for skill_id in group['skill_id']]
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = [int(ans) for ans in group['correct']]  # 模式1使用整数
        else:
            seq_ans = [float(ans) for ans in group['correct']]  # 模式2和3保留小数
            
        seq_submit_time = [int(time) for time in group['startTime']]
        seq_response_cost = [int(round(cost)) for cost in group['timeTaken']]
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inter.append(
            [[str(student), str(seq_len)], 
             format_list2str(seq_problems), 
             format_list2str(seq_skills), 
             format_list2str(seq_ans), 
             format_list2str(seq_submit_time), 
             format_list2str(seq_response_cost)])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存技能映射字典以便后续使用
    skill_mapping_file = write_file.replace('.txt', '_skill_map.csv')
    os.makedirs(os.path.dirname(skill_mapping_file), exist_ok=True)
    
    with open(skill_mapping_file, 'w', encoding='utf-8') as f:
        f.write("skill,skill_id\n")
        for skill, id in sorted(id_mappings["skill"].items()):
            f.write(f"{skill},{id}\n")
    print(f"Skill mapping saved to: {skill_mapping_file}")
    
    write_txt(write_file, user_inter)
    print("\n".join(stares))
    return

# 替代原来的三个函数
def read_data_from_csv_mode_1(read_file, write_file, time_gap_weeks=0, seed=42):
    """模式1: 保留每个用户对每个问题的第一次作答，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=1, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_2(read_file, write_file, time_gap_weeks=0, seed=42):
    """模式2: 计算每个用户对每个问题的平均准确率，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=2, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_3(read_file, write_file, time_gap_weeks=0, alpha=0.5, seed=42):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, mode=3, time_gap_weeks=time_gap_weeks, alpha=alpha, seed=seed)
