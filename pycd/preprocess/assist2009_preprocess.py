import pandas as pd
import numpy as np
from .utils import sta_infos, write_txt, format_list2str

def set_seed(seed):
    """Set the global random seed.
    
    Args:
        seed (int): random seed
    """
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception as e:
        print("Set seed failed,details are ", e)
        pass
    import numpy as np
    np.random.seed(seed)
    import random as python_random
    python_random.seed(seed)
    # cuda env
    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

KEYS = ["user_id", "skill_id", "problem_id"]

def read_data_from_csv_mode_1(read_file, write_file, seed=42):
    set_seed(seed)  # 设置随机种子
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 移除缺失值
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in clean_df.groupby('user_id'):
        # 获取该学生的所有记录并随机打乱
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        # 更新order_id为新的顺序
        for i, record in enumerate(user_records):
            record['order_id'] = str(i)
            shuffled_rows.append(record)
    
    # 创建新的DataFrame并添加tmp_index
    shuffled_df = pd.DataFrame(shuffled_rows)
    shuffled_df['tmp_index'] = range(len(shuffled_df))
    
    # 只保留每个用户对每个问题的第一次记录
    clean_df = shuffled_df.sort_values(by=['user_id', 'problem_id', 'order_id', 'tmp_index'])
    clean_df = clean_df.drop_duplicates(subset=['user_id', 'problem_id'], keep='first')
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")

    # 按用户ID分组并保持随机顺序
    ui_df = clean_df.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['order_id'])  # 使用新的随机顺序
        seq_len = len(tmp_inter)
        seq_problems = tmp_inter['problem_id'].tolist()
        seq_skills = tmp_inter['skill_id'].tolist()
        seq_ans = tmp_inter['correct'].tolist()
        seq_start_time = ['NA']
        seq_response_cost = ['NA']
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans)
        user_inters.append(
            [[str(user), str(seq_len)], format_list2str(seq_problems), format_list2str(seq_skills), format_list2str(seq_ans), seq_start_time, seq_response_cost])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_2(read_file, write_file, seed=42):
    set_seed(seed)  # 设置随机种子
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 移除缺失值
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in clean_df.groupby('user_id'):
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        for i, record in enumerate(user_records):
            record['order_id'] = str(i)
            shuffled_rows.append(record)
    
    shuffled_df = pd.DataFrame(shuffled_rows)
    shuffled_df['tmp_index'] = range(len(shuffled_df))
    shuffled_df['correct'] = shuffled_df['correct'].astype(float)
    
    # 计算每个学生对每个问题的平均准确率
    avg_correct = shuffled_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',
        'order_id': 'first',
        'tmp_index': 'first'
    }).reset_index()
    
    # 计算每个问题被作答的次数
    attempt_counts = shuffled_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
    avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'problem_id'])
    
    # 打印多次尝试的信息
    multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
    print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
    print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 按用户ID分组
    ui_df = avg_correct.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['order_id'])  # 使用新的随机顺序
        seq_len = len(tmp_inter)
        seq_problems = tmp_inter['problem_id'].tolist()
        seq_skills = tmp_inter['skill_id'].tolist()
        seq_ans = tmp_inter['correct'].tolist()
        seq_start_time = ['NA']
        seq_response_cost = ['NA']
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans)
        user_inters.append(
            [[str(user), str(seq_len)], format_list2str(seq_problems), format_list2str(seq_skills), format_list2str(seq_ans), seq_start_time, seq_response_cost])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_3(read_file, write_file, alpha=0.5, seed=42):
    set_seed(seed)  # 设置随机种子
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 移除缺失值
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 为每个学生的答题序列随机打乱顺序
    shuffled_rows = []
    for user_id, user_data in clean_df.groupby('user_id'):
        user_records = user_data.to_dict('records')
        np.random.shuffle(user_records)
        for i, record in enumerate(user_records):
            record['order_id'] = str(i)
            shuffled_rows.append(record)
    
    shuffled_df = pd.DataFrame(shuffled_rows)
    shuffled_df['tmp_index'] = range(len(shuffled_df))
    shuffled_df['correct'] = shuffled_df['correct'].astype(float)
    
    # 1. 计算每个学生对每个问题的平均准确率
    user_problem_avg = shuffled_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',
        'order_id': 'first',
        'tmp_index': 'first'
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
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(merged_df, KEYS, stares)
    print(f"Processed data after handling multiple attempts: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 按用户ID分组
    ui_df = merged_df.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['order_id'])  # 使用新的随机顺序
        seq_len = len(tmp_inter)
        seq_problems = tmp_inter['problem_id'].tolist()
        seq_skills = tmp_inter['skill_id'].tolist()
        seq_ans = tmp_inter['correct'].tolist()
        seq_start_time = ['NA']
        seq_response_cost = ['NA']
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans)
        user_inters.append(
            [[str(user), str(seq_len)], format_list2str(seq_problems), format_list2str(seq_skills), format_list2str(seq_ans), seq_start_time, seq_response_cost])
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return