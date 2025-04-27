import pandas as pd
import numpy as np
import os
import json
from .utils import sta_infos, write_txt, replace_text, split_sequences_by_time_gap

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

def load_q2c(qname):
    """加载题目到主题的映射
    
    Args:
        qname (str): 映射文件路径
        
    Returns:
        dict: 题目到主题的映射字典
    """
    df = pd.read_csv(qname, encoding="utf-8", low_memory=False).dropna(subset=["name", "topic"])
    dq2c = dict()
    for name, topic in zip(df["name"], df["topic"]):
        if name not in dq2c:
            dq2c[name] = topic
        else:
            print(f"already has topic in dict: {name}: {topic}, {dq2c[name]}")
    print(f"dq2c: {len(dq2c)}")
    return dq2c

def split_sequences_by_time_gap(df, time_gap_weeks=0):
    """基于时间间隔切分用户序列，生成虚拟用户数据
    
    Args:
        df (DataFrame): 原始数据框，包含user_id, time_done等列
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分
        
    Returns:
        DataFrame: 切分后的数据框，包含可能的虚拟用户ID
        dict: 包含切分统计信息的字典
    """
    if time_gap_weeks <= 0:
        # 不进行切分，保持原样
        return df, {
            "original_users": df['user_id'].nunique(),
            "virtual_users": df['user_id'].nunique(),
            "split_count": 0,
            "max_splits_for_one_user": 0,
            "avg_sequence_length_before": df.groupby('user_id').size().mean(),
            "avg_sequence_length_after": df.groupby('user_id').size().mean()
        }
    
    # 时间间隔阈值（毫秒）- 此数据集的时间戳已是毫秒级别
    time_gap_ms = time_gap_weeks * 7 * 24 * 60 * 60 * 1000
    
    # 按用户ID分组，并对每个用户的序列按时间排序
    all_new_rows = []
    virtual_user_counter = 0
    max_splits = 0
    splits_by_user = {}
    
    # 记录原始序列长度
    orig_seq_lengths = df.groupby('user_id').size()
    
    for user_id, user_data in df.groupby('user_id'):
        # 按时间戳排序
        user_data = user_data.sort_values('time_done')
        
        # 检查相邻记录之间的时间差
        timestamps = user_data['time_done'].values
        split_indices = []
        
        for i in range(1, len(timestamps)):
            if (timestamps[i] - timestamps[i-1]) > time_gap_ms:
                split_indices.append(i)
        
        # 根据分割点切分序列
        splits_by_user[user_id] = len(split_indices)
        max_splits = max(max_splits, len(split_indices))
        
        if not split_indices:  # 没有分割点
            all_new_rows.append(user_data)
        else:
            # 生成虚拟用户ID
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
            
            virtual_user_counter += len(virtual_ids) - 1
    
    # 合并所有切分后的数据
    result_df = pd.concat(all_new_rows, ignore_index=True)
    
    # 计算切分后的序列长度
    new_seq_lengths = result_df.groupby('user_id').size()
    
    # 统计信息
    stats = {
        "original_users": df['user_id'].nunique(),
        "virtual_users": result_df['user_id'].nunique(),
        "new_users_created": virtual_user_counter,
        "split_count": sum(splits_by_user.values()),
        "max_splits_for_one_user": max_splits,
        "avg_sequence_length_before": orig_seq_lengths.mean(),
        "avg_sequence_length_after": new_seq_lengths.mean()
    }
    
    return result_df, stats
    
def generate_consistent_random_order(df, seed=42):
    """为所有用户和题目生成一致的随机顺序
    
    Args:
        df (DataFrame): 原始数据框
        seed (int): 随机种子
        
    Returns:
        dict: 用户题目对到随机顺序的映射
    """
    set_seed(seed)
    
    # 获取所有唯一的用户-题目对
    user_problem_pairs = df[['user_id', 'exercise_id']].drop_duplicates()
    
    # 为每个用户生成一致的随机顺序
    random_orders = {}
    
    # 对每个用户分别处理
    for user_id in user_problem_pairs['user_id'].unique():
        # 获取该用户的所有题目
        problems = user_problem_pairs[user_problem_pairs['user_id'] == user_id]['exercise_id'].tolist()
        # 生成随机索引
        random_indices = np.random.permutation(len(problems))
        # 为每个题目分配一个随机顺序
        for idx, problem_id in enumerate(problems):
            random_orders[(user_id, problem_id)] = random_indices[idx]
    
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
        "exercise": {},
        "topic": {}
    }
    
    # 按字母顺序排序以确保一致性
    users = sorted(df['user_id'].unique())
    problems = sorted(df['exercise'].unique())
    topics = sorted(df['topic'].unique())
    
    # 创建映射
    for i, user in enumerate(users):
        id_mappings["user_id"][str(user)] = i + 1
    
    for i, problem in enumerate(problems):
        id_mappings["exercise"][str(problem)] = i + 1
    
    for i, topic in enumerate(topics):
        id_mappings["topic"][str(topic)] = i + 1
    
    # 保存映射
    mapping_file = os.path.join(os.path.dirname(write_file_base), "id_mapping.json")
    os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
    
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(id_mappings, f, indent=4)
    
    print(f"ID mapping saved to: {mapping_file}")
    
    return id_mappings

def format_list2str(data_list):
    """将列表转换为字符串格式
    
    Args:
        data_list (list): 要转换的数据列表
        
    Returns:
        list: 转换后的字符串列表
    """
    return [str(x) for x in data_list]

def process_data_with_consistent_order(read_file, write_file, dq2c, mode=1, time_gap_weeks=0, alpha=0.5, seed=42):
    """使用一致的随机顺序处理数据
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        dq2c (dict): 题目到主题的映射字典
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    KEYS = ["user_id", "topic", "exercise_id"]  # 修改为使用exercise_id
    
    # 加载数据
    df = pd.read_csv(read_file)
    df["topic"] = df["exercise"].apply(lambda q: "NANA" if q not in dq2c else dq2c[q])
    df["exercise"] = df["exercise"].apply(replace_text)
    df["topic"] = df["topic"].apply(replace_text)
    df = df[df["topic"] != "NANA"]
    
    # 为exercise创建唯一的exercise_id（数值型）
    exercise_mapping = {ex: idx+1 for idx, ex in enumerate(df["exercise"].unique())}
    df["exercise_id"] = df["exercise"].map(exercise_mapping)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗和预处理
    df["index"] = range(df.shape[0])
    print(f"original records shape: {df.shape}")
    
    df = df[["index", "user_id", "exercise", "exercise_id", "time_done", "time_taken_attempts", "correct", "count_attempts", "topic"]]
    df = df.dropna(subset=["user_id", "exercise_id", "time_done", "correct"])
    df = df[df["correct"].isin([False, True])]
    
    # 转换correct为数值型
    df["correct"] = df["correct"].map({True: 1, False: 0})
    
    # 处理时间字段
    df["time_taken_attempts"] = (df["time_taken_attempts"].fillna(-100)).astype(str)
    df.loc[:, "time_taken_attempts"] = df["time_taken_attempts"].astype(str).apply(lambda x: int(x.split("&")[0])*1000)
    df.loc[:, "time_done"] = df["time_done"].astype(int)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 生成一致的ID映射
    write_file_base = os.path.dirname(write_file)
    id_mappings = create_consistent_id_mappings(df, write_file_base, seed)
    
    # 创建主题映射ID
    df['topic_id'] = df['topic'].apply(lambda x: id_mappings["topic"][str(x)])
    
    # 确保time_done是毫秒级别的整数
    df.loc[:, "time_done"] = df["time_done"].apply(lambda x: int(str(x)[:13]))
    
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
    df['random_order'] = df.apply(lambda row: random_orders.get((row['user_id'], row['exercise_id']), 0), axis=1)
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个题目的第一次作答
        clean_df = df.sort_values(by=['user_id', 'exercise_id', 'time_done', 'index'])
        clean_df = clean_df.drop_duplicates(subset=['user_id', 'exercise_id'], keep='first')
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
        print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = clean_df
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个题目的平均准确率
        avg_correct = df.groupby(['user_id', 'exercise_id']).agg({
            'correct': 'mean',
            'topic': 'first',
            'topic_id': 'first',
            'random_order': 'first',
            'time_done': 'min',
            'time_taken_attempts': 'mean'
        }).reset_index()
        
        # 计算每个题目被作答的次数
        attempt_counts = df.groupby(['user_id', 'exercise_id']).size().reset_index(name='attempt_count')
        avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'exercise_id'])
        
        # 打印多次尝试的信息
        multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
        print(f"Number of user-exercises with multiple attempts: {len(multi_attempts)}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
        print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = avg_correct
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        # 1. 计算每个用户对每个题目的平均准确率
        user_problem_avg = df.groupby(['user_id', 'exercise_id']).agg({
            'correct': 'mean',
            'topic': 'first',
            'topic_id': 'first',
            'random_order': 'first',
            'time_done': 'min',
            'time_taken_attempts': 'mean'
        }).reset_index()
        
        # 2. 计算每个题目的全局平均准确率
        problem_global_avg = df.groupby('exercise_id')['correct'].mean().reset_index(name='global_avg')
        
        # 3. 合并全局平均准确率
        merged_df = pd.merge(user_problem_avg, problem_global_avg, on='exercise_id')
        
        # 4. 计算尝试次数
        attempt_counts = df.groupby(['user_id', 'exercise_id']).size().reset_index(name='attempt_count')
        merged_df = pd.merge(merged_df, attempt_counts, on=['user_id', 'exercise_id'])
        
        # 5. 对多次回答的题目应用加权平均
        multi_attempt_mask = merged_df['attempt_count'] > 1
        merged_df.loc[multi_attempt_mask, 'correct'] = (
            alpha * merged_df.loc[multi_attempt_mask, 'correct'] + 
            (1 - alpha) * merged_df.loc[multi_attempt_mask, 'global_avg']
        )
        
        # 打印多次尝试的信息
        multi_attempts = merged_df[multi_attempt_mask]
        print(f"Number of user-exercises with multiple attempts: {len(multi_attempts)}")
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
    
    for user in sorted_students:
        group = processed_df[processed_df['user_id'] == user]
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_len = len(group)
        
        # 提取数据
        seq_problems = format_list2str(group['exercise_id'])  # 使用exercise_id而非exercise
        seq_topics = format_list2str(group['topic_id'])
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = format_list2str(group['correct'].astype(int))  # 模式1使用整数
        else:
            seq_ans = format_list2str(group['correct'])  # 模式2和3保留小数
            
        # 时间戳和响应时间处理 - time_done现在已经是毫秒级别
        seq_submit_time = format_list2str(group['time_done'].astype(int))
        seq_response_cost = format_list2str(group['time_taken_attempts'].astype(int))
        
        assert seq_len == len(seq_problems) == len(seq_topics) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inter.append(
            [[str(user), str(seq_len)], 
             seq_problems, 
             seq_topics, 
             seq_ans, 
             seq_submit_time, 
             seq_response_cost])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存主题映射字典以便后续使用
    topic_mapping_file = write_file.replace('.txt', '_topic_map.csv')
    os.makedirs(os.path.dirname(topic_mapping_file), exist_ok=True)
    
    with open(topic_mapping_file, 'w', encoding='utf-8') as f:
        f.write("topic,topic_id\n")
        for topic, id in sorted(id_mappings["topic"].items()):
            f.write(f"{topic},{id}\n")
    print(f"Topic mapping saved to: {topic_mapping_file}")
    
    # 保存exercise到exercise_id的映射，以便后续使用
    exercise_mapping_file = write_file.replace('.txt', '_exercise_map.csv')
    os.makedirs(os.path.dirname(exercise_mapping_file), exist_ok=True)
    
    with open(exercise_mapping_file, 'w', encoding='utf-8') as f:
        f.write("exercise,exercise_id\n")
        for exercise, ex_id in sorted(exercise_mapping.items()):
            f.write(f"{exercise},{ex_id}\n")
    print(f"Exercise mapping saved to: {exercise_mapping_file}")
    
    write_txt(write_file, user_inter)
    print("\n".join(stares))
    return

def read_data_from_csv_mode_1(read_file, write_file, dq2c, time_gap_weeks=0, seed=42):
    """模式1: 保留每个用户对每个题目的第一次作答，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        dq2c (dict): 题目到主题的映射字典
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, dq2c, mode=1, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_2(read_file, write_file, dq2c, time_gap_weeks=0, seed=42):
    """模式2: 计算每个用户对每个题目的平均准确率，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        dq2c (dict): 题目到主题的映射字典
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, dq2c, mode=2, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_3(read_file, write_file, dq2c, time_gap_weeks=0, alpha=0.5, seed=42):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        dq2c (dict): 题目到主题的映射字典
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
    """
    process_data_with_consistent_order(read_file, write_file, dq2c, mode=3, time_gap_weeks=time_gap_weeks, alpha=alpha, seed=seed)
