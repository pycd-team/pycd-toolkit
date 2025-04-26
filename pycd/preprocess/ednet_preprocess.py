import pandas as pd
import numpy as np
import random
import os
import json
from tqdm import tqdm
from .utils import sta_infos, write_txt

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
    """为所有用户和题目生成一致的随机顺序
    
    Args:
        df (DataFrame): 原始数据框
        seed (int): 随机种子
        
    Returns:
        dict: 用户题目对到随机顺序的映射
    """
    set_seed(seed)
    
    # 获取所有唯一的用户-题目对
    user_problem_pairs = df[['user_id', 'question_id']].drop_duplicates()
    
    # 为每个用户生成一致的随机顺序
    random_orders = {}
    
    # 对每个用户分别处理
    for user_id in user_problem_pairs['user_id'].unique():
        # 获取该用户的所有题目
        problems = user_problem_pairs[user_problem_pairs['user_id'] == user_id]['question_id'].tolist()
        # 生成随机索引
        random_indices = np.random.permutation(len(problems))
        # 为每个题目分配一个随机顺序
        for idx, problem_id in enumerate(problems):
            random_orders[(user_id, problem_id)] = random_indices[idx]
    
    return random_orders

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
    
    # 时间间隔阈值（毫秒）
    time_gap_ms = time_gap_weeks * 7 * 24 * 60 * 60 * 1000
    
    # 确保使用正确的时间列名
    time_col = 'time_done' if 'time_done' in df.columns else 'timestamp'
    id_col = 'user_id'
    
    # 按用户ID分组，并对每个用户的序列按时间排序
    all_new_rows = []
    virtual_user_counter = 0
    max_splits = 0
    splits_by_user = {}
    
    # 记录原始序列长度
    orig_seq_lengths = df.groupby(id_col).size()
    
    for user_id, user_data in df.groupby(id_col):
        # 按时间戳排序
        user_data = user_data.sort_values(time_col)
        
        # 检查相邻记录之间的时间差
        timestamps = user_data[time_col].values
        split_indices = []
        
        for i in range(1, len(timestamps)):
            if (timestamps[i] - timestamps[i-1]) > time_gap_ms:  # 比较毫秒级时间戳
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
                segment[id_col] = virtual_ids[seq_idx]
                all_new_rows.append(segment)
                start_idx = end_idx
            
            # 添加最后一个分段
            last_segment = user_data.iloc[start_idx:].copy()
            last_segment[id_col] = virtual_ids[-1]
            all_new_rows.append(last_segment)
            
            virtual_user_counter += len(virtual_ids) - 1
    
    # 合并所有切分后的数据
    result_df = pd.concat(all_new_rows, ignore_index=True)
    
    # 计算切分后的序列长度
    new_seq_lengths = result_df.groupby(id_col).size()
    
    # 统计信息
    stats = {
        "original_users": df[id_col].nunique(),
        "virtual_users": result_df[id_col].nunique(),
        "new_users_created": virtual_user_counter,
        "split_count": sum(splits_by_user.values()),
        "max_splits_for_one_user": max_splits,
        "avg_sequence_length_before": orig_seq_lengths.mean(),
        "avg_sequence_length_after": new_seq_lengths.mean()
    }
    
    return result_df, stats
    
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
        "question_id": {},
        "tags": {}
    }
    
    # 按字母顺序排序以确保一致性
    users = sorted(df['user_id'].unique())
    problems = sorted(df['question_id'].unique())
    tags = sorted(df['tags'].unique())
    
    # 创建映射
    for i, user in enumerate(users):
        id_mappings["user_id"][str(user)] = i + 1
    
    for i, problem in enumerate(problems):
        id_mappings["question_id"][str(problem)] = i + 1
    
    for i, tag in enumerate(tags):
        id_mappings["tags"][str(tag)] = i + 1
    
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

def read_data_from_csv(read_file, write_file, dataset_name=None, seed=42):
    """处理EdNet数据集
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        dataset_name (str, optional): 数据集名称，用于路径替换
        seed (int, optional): 随机种子，默认为42
    
    Returns:
        tuple: 处理后的写入目录和文件路径
    """
    # 设置随机种子确保可重复性
    set_seed(seed)
    
    # 处理路径
    if dataset_name is not None:
        write_file = write_file.replace("/ednet/", f"/{dataset_name}/")
        write_dir = read_file.replace("/ednet/", f"/{dataset_name}")
        print(f"write_dir is {write_dir}")
        print(f"write_file is {write_file}")
    else:
        write_dir = read_file
    
    stares = []
    KEYS = ["user_id", "tags", "question_id"]
    
    # 随机抽样用户
    random.seed(2)
    samp = [i for i in range(840473)]
    random.shuffle(samp)
    count = 0
    file_list = list()
    start_i = 0
    
    # 读取用户数据文件
    for unum in tqdm(samp):
        str_unum = str(unum)
        df_path = os.path.join(read_file, f"KT1/u{str_unum}.csv")
        if os.path.exists(df_path):
            df = pd.read_csv(df_path)
            df['user_id'] = unum
            file_list.append(df)
            count = count + 1
        if dataset_name == "ednet" and count == 5000:
            start_i = 0
            break
        elif dataset_name == "ednet5w" and count == 50000+5000:
            start_i = 5000
            break
    
    print(f"total user num: {count}")
    all_sa = pd.concat(file_list[start_i:])
    print(f"after sub all_sa: {len(all_sa)}")
    all_sa["index"] = range(all_sa.shape[0])
    
    # 读取问题内容文件
    ca = pd.read_csv(os.path.join(read_file, 'contents', 'questions.csv'))
    
    if dataset_name is not None:
        read_file = write_dir
    
    # 保存样本数据
    os.makedirs(read_file, exist_ok=True)
    all_sa.to_csv(os.path.join(read_file, 'ednet_sample.csv'), index=False)
    
    # 处理标签
    ca['tags'] = ca['tags'].apply(lambda x: x.replace(";", "_"))
    ca = ca[ca['tags'] != '-1']
    
    # 合并数据
    co = all_sa.merge(ca, sort=False, how='left')
    co = co.dropna(subset=["user_id", "question_id", "elapsed_time", "timestamp", "tags", "user_answer"])
    co['correct'] = (co['correct_answer'] == co['user_answer']).apply(int)
    
    # 确保时间戳是毫秒级别
    # EdNet 的 timestamp 是秒级时间戳，需要转换为毫秒
    co.loc[:, 'timestamp'] = (co['timestamp'] * 1000).astype(int)
    # 确保 elapsed_time 是毫秒
    co.loc[:, 'elapsed_time'] = co['elapsed_time'].astype(int)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(co, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(co, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 保存处理后的数据
    co.to_csv(os.path.join(read_file, 'ednet_sample_process.csv'), index=False)
    
    # 创建 ID 映射
    id_mappings = create_consistent_id_mappings(co, write_file, seed)
    
    # 添加标签ID
    co['tags_id'] = co['tags'].apply(lambda x: id_mappings["tags"][str(x)])
    
    # 为每个用户生成随机顺序
    random_orders = generate_consistent_random_order(co, seed)
    co['random_order'] = co.apply(lambda row: random_orders.get((row['user_id'], row['question_id']), 0), axis=1)
    
    # 按用户分组处理
    ui_df = co.groupby('user_id', sort=False)
    user_inters = []
    
    # 确保用户顺序一致 - 按用户ID排序
    sorted_users = sorted(co['user_id'].unique())
    
    for user in tqdm(sorted_users):
        tmp_inter = co[co['user_id'] == user]
        # 按随机顺序排序
        tmp_inter = tmp_inter.sort_values('random_order')
        seq_len = len(tmp_inter)
        
        seq_skills = format_list2str(tmp_inter['tags_id'])
        seq_ans = format_list2str(tmp_inter['correct'])
        seq_problems = format_list2str(tmp_inter['question_id'])
        seq_start_time = format_list2str(tmp_inter['timestamp'])
        seq_response_cost = format_list2str(tmp_inter['elapsed_time'])
        
        assert seq_len == len(seq_problems) == len(seq_ans)
        user_inters.append(
            [[str(user), str(seq_len)], seq_problems, seq_skills, seq_ans, seq_start_time, seq_response_cost])
       
    # 确保输出目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存标签映射
    tags_mapping_file = write_file.replace('.txt', '_tags_map.csv')
    os.makedirs(os.path.dirname(tags_mapping_file), exist_ok=True)
    
    with open(tags_mapping_file, 'w', encoding='utf-8') as f:
        f.write("tags,tags_id\n")
        for tags, id in sorted(id_mappings["tags"].items()):
            f.write(f"{tags},{id}\n")
    print(f"Tags mapping saved to: {tags_mapping_file}")
    
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return write_dir, write_file

def process_data_with_consistent_order(read_file, write_file, mode=1, time_gap_weeks=0, alpha=0.5, seed=42, dataset_name=None):
    """使用一致的随机顺序处理EdNet数据集
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
        dataset_name (str, optional): 数据集名称，用于路径替换
    
    Returns:
        tuple: 处理后的写入目录和文件路径
    """
    # 设置随机种子
    set_seed(seed)
    stares = []
    KEYS = ["user_id", "tags", "question_id"]
    
    # 处理路径
    if dataset_name is not None:
        write_file = write_file.replace("/ednet/", f"/{dataset_name}/")
        write_dir = read_file.replace("/ednet/", f"/{dataset_name}")
        print(f"write_dir is {write_dir}")
        print(f"write_file is {write_file}")
    else:
        write_dir = read_file
    
    # 读取预处理后的数据
    process_file = os.path.join(write_dir, 'ednet_sample_process.csv')
    if not os.path.exists(process_file):
        # 如果没有预处理数据，先生成
        write_dir, _ = read_data_from_csv(read_file, write_file, dataset_name, seed)
    
    # 读取处理后的数据
    co = pd.read_csv(process_file)
    
    # 创建 ID 映射
    id_mappings = create_consistent_id_mappings(co, write_file, seed)
    
    # 添加标签ID
    co['tags_id'] = co['tags'].apply(lambda x: id_mappings["tags"][str(x)])
    
    # 确保时间戳是毫秒级别
    if not ((co['timestamp'] > 1000000000000).any()):  # 检查是否已经是毫秒级时间戳
        co.loc[:, 'timestamp'] = (co['timestamp'] * 1000).astype(int)
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        co, gap_stats = split_sequences_by_time_gap(co.rename(columns={'timestamp': 'time_done', 'user_id': 'user_id'}), time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        # 重命名回原列名
        co = co.rename(columns={'time_done': 'timestamp', 'user_id': 'user_id'})
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(co, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 生成一致的随机顺序
    random_orders = generate_consistent_random_order(co, seed)
    co['random_order'] = co.apply(lambda row: random_orders.get((row['user_id'], row['question_id']), 0), axis=1)
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个题目的第一次作答
        clean_df = co.sort_values(by=['user_id', 'question_id', 'timestamp', 'index'])
        clean_df = clean_df.drop_duplicates(subset=['user_id', 'question_id'], keep='first')
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
        print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = clean_df
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个题目的平均准确率
        avg_correct = co.groupby(['user_id', 'question_id']).agg({
            'correct': 'mean',
            'tags': 'first',
            'tags_id': 'first',
            'random_order': 'first',
            'timestamp': 'min',
            'elapsed_time': 'mean',
            'index': 'first'
        }).reset_index()
        
        # 计算每个题目被作答的次数
        attempt_counts = co.groupby(['user_id', 'question_id']).size().reset_index(name='attempt_count')
        avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'question_id'])
        
        # 打印多次尝试的信息
        multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
        print(f"Number of user-questions with multiple attempts: {len(multi_attempts)}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
        print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = avg_correct
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        # 1. 计算每个用户对每个题目的平均准确率
        user_problem_avg = co.groupby(['user_id', 'question_id']).agg({
            'correct': 'mean',
            'tags': 'first',
            'tags_id': 'first',
            'random_order': 'first',
            'timestamp': 'min',
            'elapsed_time': 'mean',
            'index': 'first'
        }).reset_index()
        
        # 2. 计算每个题目的全局平均准确率
        problem_global_avg = co.groupby('question_id')['correct'].mean().reset_index(name='global_avg')
        
        # 3. 合并全局平均准确率
        merged_df = pd.merge(user_problem_avg, problem_global_avg, on='question_id')
        
        # 4. 计算尝试次数
        attempt_counts = co.groupby(['user_id', 'question_id']).size().reset_index(name='attempt_count')
        merged_df = pd.merge(merged_df, attempt_counts, on=['user_id', 'question_id'])
        
        # 5. 对多次回答的题目应用加权平均
        multi_attempt_mask = merged_df['attempt_count'] > 1
        merged_df.loc[multi_attempt_mask, 'correct'] = (
            alpha * merged_df.loc[multi_attempt_mask, 'correct'] + 
            (1 - alpha) * merged_df.loc[multi_attempt_mask, 'global_avg']
        )
        
        # 打印多次尝试的信息
        multi_attempts = merged_df[multi_attempt_mask]
        print(f"Number of user-questions with multiple attempts: {len(multi_attempts)}")
        print(f"Alpha value for weighting: {alpha}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(merged_df, KEYS, stares)
        print(f"Processed data after handling multiple attempts: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = merged_df
    
    # 处理用户交互数据
    user_inter = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    sorted_users = sorted(processed_df['user_id'].unique())
    
    for user in sorted_users:
        group = processed_df[processed_df['user_id'] == user]
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_len = len(group)
        
        # 提取数据
        seq_problems = format_list2str(group['question_id'])
        seq_skills = format_list2str(group['tags_id'])
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = format_list2str(group['correct'].astype(int))  # 模式1使用整数
        else:
            seq_ans = format_list2str(group['correct'])  # 模式2和3保留小数
            
        # 时间戳和响应时间处理
        seq_submit_time = format_list2str(group['timestamp'].astype(int))
        seq_response_cost = format_list2str(group['elapsed_time'].astype(int))
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inter.append(
            [[str(user), str(seq_len)], 
             seq_problems, 
             seq_skills, 
             seq_ans, 
             seq_submit_time, 
             seq_response_cost])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存标签映射字典以便后续使用
    tags_mapping_file = write_file.replace('.txt', '_tags_map.csv')
    os.makedirs(os.path.dirname(tags_mapping_file), exist_ok=True)
    
    with open(tags_mapping_file, 'w', encoding='utf-8') as f:
        f.write("tags,tags_id\n")
        for tags, id in sorted(id_mappings["tags"].items()):
            f.write(f"{tags},{id}\n")
    print(f"Tags mapping saved to: {tags_mapping_file}")
    
    write_txt(write_file, user_inter)
    print("\n".join(stares))
    return write_dir, write_file

def read_data_from_csv_mode_1(read_file, write_file, time_gap_weeks=0, seed=42, dataset_name=None):
    """模式1: 保留每个用户对每个题目的第一次作答，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
        dataset_name (str, optional): 数据集名称，用于路径替换
    """
    return process_data_with_consistent_order(read_file, write_file, mode=1, time_gap_weeks=time_gap_weeks, seed=seed, dataset_name=dataset_name)

def read_data_from_csv_mode_2(read_file, write_file, time_gap_weeks=0, seed=42, dataset_name=None):
    """模式2: 计算每个用户对每个题目的平均准确率，并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
        dataset_name (str, optional): 数据集名称，用于路径替换
    """
    return process_data_with_consistent_order(read_file, write_file, mode=2, time_gap_weeks=time_gap_weeks, seed=seed, dataset_name=dataset_name)

def read_data_from_csv_mode_3(read_file, write_file, time_gap_weeks=0, alpha=0.5, seed=42, dataset_name=None):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
        dataset_name (str, optional): 数据集名称，用于路径替换
    """
    return process_data_with_consistent_order(read_file, write_file, mode=3, time_gap_weeks=time_gap_weeks, alpha=alpha, seed=seed, dataset_name=dataset_name)