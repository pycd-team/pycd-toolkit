# *** coding:utf-8 ***
import pandas as pd
import numpy as np
from .utils import sta_infos, write_txt, format_list2str, change2timestamp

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

def split_sequences_by_time_gap(df, time_gap_weeks=0):
    """基于时间间隔切分学生序列，生成虚拟学生数据
    
    Args:
        df (DataFrame): 原始数据框，包含user_id, start_timestamp等列
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分
        
    Returns:
        DataFrame: 切分后的数据框，包含可能的虚拟学生ID
        dict: 包含切分统计信息的字典
    """
    if time_gap_weeks <= 0:
        # 不进行切分，保持原样
        return df, {
            "original_students": df['user_id'].nunique(),
            "virtual_students": df['user_id'].nunique(),
            "split_count": 0,
            "max_splits_for_one_student": 0,
            "avg_sequence_length_before": df.groupby('user_id').size().mean(),
            "avg_sequence_length_after": df.groupby('user_id').size().mean()
        }
    
    # 时间间隔阈值（毫秒）
    time_gap_ms = time_gap_weeks * 7 * 24 * 60 * 60 * 1000
    
    # 按用户ID分组，并对每个用户的序列按时间排序
    all_new_rows = []
    virtual_student_counter = 0
    max_splits = 0
    splits_by_student = {}
    
    # 记录原始序列长度
    orig_seq_lengths = df.groupby('user_id').size()
    
    for user_id, user_data in df.groupby('user_id'):
        # 按时间戳排序
        user_data = user_data.sort_values('start_timestamp')
        
        # 检查相邻记录之间的时间差
        timestamps = user_data['start_timestamp'].values
        split_indices = []
        
        for i in range(1, len(timestamps)):
            if timestamps[i] - timestamps[i-1] > time_gap_ms:
                split_indices.append(i)
        
        # 根据分割点切分序列
        splits_by_student[user_id] = len(split_indices)
        max_splits = max(max_splits, len(split_indices))
        
        if not split_indices:  # 没有分割点
            all_new_rows.append(user_data)
        else:
            # 生成虚拟学生ID
            virtual_ids = [f"{user_id}_s{j}" for j in range(len(split_indices) + 1)]
            
            # 切分序列
            start_idx = 0
            for seq_idx, end_idx in enumerate(split_indices):
                segment = user_data.iloc[start_idx:end_idx].copy()
                segment['user_id'] = virtual_ids[seq_idx]
                all_new_rows.append(segment)
                start_idx = end_idx
            
            # 添加最后一个分段
            last_segment = user_data.iloc[start_idx:].copy()
            last_segment['user_id'] = virtual_ids[-1]
            all_new_rows.append(last_segment)
            
            virtual_student_counter += len(virtual_ids) - 1
    
    # 合并所有切分后的数据
    result_df = pd.concat(all_new_rows, ignore_index=True)
    
    # 计算切分后的序列长度
    new_seq_lengths = result_df.groupby('user_id').size()
    
    # 统计信息
    stats = {
        "original_students": df['user_id'].nunique(),
        "virtual_students": result_df['user_id'].nunique(),
        "new_students_created": virtual_student_counter,
        "split_count": sum(splits_by_student.values()),
        "max_splits_for_one_student": max_splits,
        "avg_sequence_length_before": orig_seq_lengths.mean(),
        "avg_sequence_length_after": new_seq_lengths.mean()
    }
    
    return result_df, stats

#ref https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect
KEYS = ["user_id", "skill_id", "problem_id"]

def read_data_from_csv_mode_1(read_file, write_file, time_gap_weeks=0, seed=42):
    """模式1: 保留每个用户对每个问题的第一次作答，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    set_seed(seed)  # 设置随机种子
    stares = []
    
    # 加载数据
    df = pd.read_csv(read_file, low_memory=False, usecols=[
                 "user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df['correct'] = df['correct'].apply(int)
 
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗
    df = df.dropna(subset=["user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df = df[df['correct'].isin([0,1])]  # 过滤响应
    
    # 添加时间戳并转换格式
    df['start_timestamp'] = df['start_time'].apply(lambda x: change2timestamp(x, hasf='.' in x))
    df['tmp_index'] = range(len(df))
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df, time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in df.groupby('user_id'):
        # 获取该学生的所有记录并随机打乱
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        # 添加随机顺序索引
        for i, record in enumerate(user_records):
            record['random_order'] = i
            shuffled_rows.append(record)
    
    # 创建新的DataFrame
    shuffled_df = pd.DataFrame(shuffled_rows)
    
    # 只保留每个用户对每个问题的第一次记录
    clean_df = shuffled_df.sort_values(by=['user_id', 'problem_id', 'start_timestamp', 'tmp_index'])
    clean_df = clean_df.drop_duplicates(subset=['user_id', 'problem_id'], keep='first')
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 处理用户交互数据
    user_inters = []
    for user, group in clean_df.groupby('user_id', sort=False):
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        # 确保所有需要整数的字段都被转换为整数
        seq_skills = [int(float(skill)) for skill in group['skill_id'].tolist()]
        seq_ans = [int(round(ans)) for ans in group['correct'].tolist()]
        seq_response_cost = [int(float(cost)) for cost in group['ms_first_response'].tolist()]
        seq_start_time = [int(float(ts)) for ts in group['start_timestamp'].tolist()]
        seq_problems = [int(float(prob)) for prob in group['problem_id'].tolist()]
        seq_len = len(group)
        
        user_inters.append(
            [[str(user), str(seq_len)],
            format_list2str(seq_problems),
            format_list2str(seq_skills),
            format_list2str(seq_ans),
            format_list2str(seq_start_time),
            format_list2str(seq_response_cost)])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_2(read_file, write_file, time_gap_weeks=0, seed=42):
    """模式2: 计算每个用户对每个问题的平均准确率，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    set_seed(seed)  # 设置随机种子
    stares = []
    
    # 加载数据
    df = pd.read_csv(read_file, low_memory=False, usecols=[
                 "user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df['correct'] = df['correct'].apply(int)
 
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗
    df = df.dropna(subset=["user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df = df[df['correct'].isin([0,1])]  # 过滤响应
    
    # 添加时间戳并转换格式
    df['start_timestamp'] = df['start_time'].apply(lambda x: change2timestamp(x, hasf='.' in x))
    df['tmp_index'] = range(len(df))
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df, time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in df.groupby('user_id'):
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        for i, record in enumerate(user_records):
            record['random_order'] = i
            shuffled_rows.append(record)
    
    shuffled_df = pd.DataFrame(shuffled_rows)
    
    # 计算每个学生对每个问题的平均准确率
    avg_correct = shuffled_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',
        'random_order': 'first',
        'start_timestamp': 'min',  # 使用最早的时间戳
        'ms_first_response': 'mean'  # 使用平均响应时间
    }).reset_index()
    
    # 计算每个问题被作答的次数
    attempt_counts = shuffled_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
    avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'problem_id'])
    
    # 打印多次尝试的信息
    multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
    print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
    print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 处理用户交互数据
    user_inters = []
    for user, group in avg_correct.groupby('user_id', sort=False):
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_skills = group['skill_id'].tolist()
        seq_ans = group['correct'].tolist()
        seq_response_cost = group['ms_first_response'].tolist()
        seq_start_time = group['start_timestamp'].tolist()
        seq_problems = group['problem_id'].tolist()
        seq_len = len(group)
        
        user_inters.append(
            [[str(user), str(seq_len)],
            format_list2str(seq_problems),
            format_list2str(seq_skills),
            format_list2str(seq_ans),
            format_list2str(seq_start_time),
            format_list2str(seq_response_cost)])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_3(read_file, write_file, time_gap_weeks=0, alpha=0.5, seed=42):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
    """
    set_seed(seed)  # 设置随机种子
    stares = []
    
    # 加载数据
    df = pd.read_csv(read_file, low_memory=False, usecols=[
                 "user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df['correct'] = df['correct'].apply(int)
 
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗
    df = df.dropna(subset=["user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"])
    df = df[df['correct'].isin([0,1])]  # 过滤响应
    
    # 添加时间戳并转换格式
    df['start_timestamp'] = df['start_time'].apply(lambda x: change2timestamp(x, hasf='.' in x))
    df['tmp_index'] = range(len(df))
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df, time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in df.groupby('user_id'):
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        for i, record in enumerate(user_records):
            record['random_order'] = i
            shuffled_rows.append(record)
    
    shuffled_df = pd.DataFrame(shuffled_rows)
    
    # 1. 计算每个学生对每个问题的平均准确率
    user_problem_avg = shuffled_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',
        'random_order': 'first',
        'start_timestamp': 'min',  # 使用最早的时间戳
        'ms_first_response': 'mean'  # 使用平均响应时间
    }).reset_index()
    
    # 2. 计算每个问题的全局平均准确率
    problem_global_avg = shuffled_df.groupby('problem_id')['correct'].mean().reset_index(name='global_avg')
    
    # 3. 合并全局平均准确率
    merged_df = pd.merge(user_problem_avg, problem_global_avg, on='problem_id')
    
    # 4. 计算尝试次数
    attempt_counts = shuffled_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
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
    
    # 处理用户交互数据
    user_inters = []
    for user, group in merged_df.groupby('user_id', sort=False):
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_skills = group['skill_id'].tolist()
        seq_ans = group['correct'].tolist()
        seq_response_cost = group['ms_first_response'].tolist()
        seq_start_time = group['start_timestamp'].tolist()
        seq_problems = group['problem_id'].tolist()
        seq_len = len(group)
        
        user_inters.append(
            [[str(user), str(seq_len)],
            format_list2str(seq_problems),
            format_list2str(seq_skills),
            format_list2str(seq_ans),
            format_list2str(seq_start_time),
            format_list2str(seq_response_cost)])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return