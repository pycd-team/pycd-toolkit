import pandas as pd
import numpy as np
import random
import os
from collections import defaultdict
from .utils import set_seed, sta_infos, write_txt, split_sequences_by_time_gap


def load_ednet_data(read_file, dataset_name=None):
    """加载EdNet数据集
    
    Args:
        read_file (str): 输入文件目录
        dataset_name (str, optional): 数据集名称，用于路径替换
        
    Returns:
        DataFrame: 加载和处理后的数据框
    """
    # 处理路径
    if dataset_name is not None:
        write_dir = read_file.replace("/ednet/", f"/{dataset_name}")
        print(f"数据目录: {write_dir}")
    else:
        write_dir = read_file
    
    # 随机抽样用户
    random.seed(2)
    samp = [i for i in range(840473)]
    random.shuffle(samp)
    count = 0
    file_list = list()
    start_i = 0
    
    # 读取用户数据文件
    print("正在加载用户数据...")
    for unum in samp:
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
    
    print(f"加载的用户总数: {count}")
    all_sa = pd.concat(file_list[start_i:])
    print(f"子集处理后的记录数: {len(all_sa)}")
    all_sa["index"] = range(all_sa.shape[0])
    
    # 读取问题内容文件
    ca = pd.read_csv(os.path.join(read_file, 'contents', 'questions.csv'))
    
    # 保存样本数据
    os.makedirs(write_dir, exist_ok=True)
    all_sa.to_csv(os.path.join(write_dir, 'ednet_sample.csv'), index=False)
    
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
    
    return co, write_dir

def process_data(read_file, write_file, mode=1, time_gap_weeks=0, seed=42, alpha=0.5, dataset_name=None):
    """处理EdNet数据集并输出到TXT文件，支持三种不同的处理模式
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，大于0时会切分序列
        seed (int): 随机种子
        alpha (float): 模式3中的个人准确率权重系数
        dataset_name (str): 数据集名称，用于路径替换
        
    Returns:
        tuple: 处理后的写入目录和文件路径
    """
    set_seed(seed)
    stares = []
    
    KEYS = ["user_id", "tags", "question_id"]
    
    # 处理路径
    if dataset_name is not None:
        write_file = write_file.replace("/ednet/", f"/{dataset_name}/")
        print(f"写入文件: {write_file}")
    
    # 加载数据
    process_file = os.path.join(read_file.replace("/ednet/", f"/{dataset_name}" if dataset_name else "/ednet/"), 'ednet_sample_process.csv')
    if os.path.exists(process_file):
        # 如果存在预处理数据，直接读取
        co = pd.read_csv(process_file)
        write_dir = os.path.dirname(process_file)
        print(f"从预处理文件加载数据: {process_file}")
    else:
        # 否则加载并预处理数据
        co, write_dir = load_ednet_data(read_file, dataset_name)
        # 保存处理后的数据
        co.to_csv(os.path.join(write_dir, 'ednet_sample_process.csv'), index=False)
    
    # 数据统计
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(co, KEYS, stares)
    print(f"原始数据: 交互数: {ins}, 用户数: {us}, 问题数: {qs}, 概念数: {cs}")
    
    # 为标签创建唯一的标签ID
    tag_mapping = {tag: idx+1 for idx, tag in enumerate(co["tags"].unique())}
    co["tags_id"] = co["tags"].map(tag_mapping)
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        co, gap_stats = split_sequences_by_time_gap(
            co, 
            time_gap_weeks=time_gap_weeks,
            user_id_col='user_id',
            timestamp_col='timestamp',
            timestamp_unit='ms'
        )
        print(f"时间间隔切分统计 (间隔={time_gap_weeks} 周):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
    
    # 预先为每个用户生成一致的问题随机顺序
    user_problem_orders = {}
    for user_id in co['user_id'].unique():
        # 获取该用户的所有唯一问题
        user_problems = co[co['user_id'] == user_id]['question_id'].unique()
        # 生成随机索引
        indices = np.arange(len(user_problems))
        np.random.shuffle(indices)
        # 创建问题到随机顺序的映射
        problem_order = {problem: order for problem, order in zip(user_problems, indices)}
        user_problem_orders[user_id] = problem_order  # {user:{question_id: index,xxx},xxx}
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个问题的第一次作答
        
        # 按用户ID、问题ID和回答顺序排序
        sorted_data = co.sort_values(by=['user_id', 'question_id', 'timestamp', 'index'])
        
        # 初始化结果列表
        processed_records = []
        
        # 使用一个集合来跟踪已经处理过的用户-问题对
        processed_pairs = set()
        
        # 遍历排序后的数据
        for _, row in sorted_data.iterrows():
            user_id = row['user_id']
            problem_id = row['question_id']
            pair = (user_id, problem_id)
            
            # 如果这个用户-问题对还没处理过，保留它
            if pair not in processed_pairs:
                processed_records.append(row.to_dict())
                processed_pairs.add(pair)
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个问题的平均准确率
        
        # 使用defaultdict(list)收集每个用户-问题对的所有答案，然后计算平均值
        user_problem_answers = defaultdict(list)
        user_problem_tags = {}  # 存储每个用户-问题对的标签
        user_problem_tags_ids = {}  # 存储每个用户-问题对的标签ID
        user_problem_timestamps = {}  # 存储最早的时间戳
        user_problem_elapsed_times = defaultdict(list)  # 存储响应时间
        
        # 收集所有回答
        for _, row in co.iterrows():
            user_id = row['user_id']
            problem_id = row['question_id']
            correct = float(row['correct'])
            tag = row['tags']
            tag_id = row['tags_id']
            timestamp = row['timestamp']
            elapsed_time = row['elapsed_time']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_tags[pair] = tag  # 假设标签对于同一问题是一致的(以最后一次为准)
            user_problem_tags_ids[pair] = tag_id
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
                
            # 存储响应时间
            user_problem_elapsed_times[pair].append(elapsed_time)
        
        # 计算平均值
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            tag = user_problem_tags[(user_id, problem_id)]
            tag_id = user_problem_tags_ids[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            avg_elapsed_time = sum(user_problem_elapsed_times[(user_id, problem_id)]) / len(user_problem_elapsed_times[(user_id, problem_id)])
            
            processed_records.append({
                'user_id': user_id,
                'question_id': problem_id,
                'tags': tag,
                'tags_id': tag_id,
                'correct': avg_correct,
                'timestamp': timestamp,
                'elapsed_time': avg_elapsed_time,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的用户-问题对数量: {len(multi_attempts)}")
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        
        # 第1步: 收集每个用户-问题对的所有回答
        user_problem_answers = defaultdict(list)
        user_problem_tags = {}  # 存储每个用户-问题对的标签
        user_problem_tags_ids = {}  # 存储每个用户-问题对的标签ID
        user_problem_timestamps = {}  # 存储最早的时间戳
        user_problem_elapsed_times = defaultdict(list)  # 存储响应时间
        
        for _, row in co.iterrows():
            user_id = row['user_id']
            problem_id = row['question_id']
            correct = float(row['correct'])
            tag = row['tags']
            tag_id = row['tags_id']
            timestamp = row['timestamp']
            elapsed_time = row['elapsed_time']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_tags[pair] = tag
            user_problem_tags_ids[pair] = tag_id
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
                
            # 存储响应时间
            user_problem_elapsed_times[pair].append(elapsed_time)
        
        # 第2步: 计算每个问题的全局平均准确率
        problem_all_answers = defaultdict(list)
        for (user_id, problem_id), answers in user_problem_answers.items():
            for answer in answers:
                problem_all_answers[problem_id].append(answer)
        
        problem_global_avg = {}
        for problem_id, answers in problem_all_answers.items():
            problem_global_avg[problem_id] = sum(answers) / len(answers)
        
        # 第3步: 计算每个用户-问题对的加权平均
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            # 计算个人平均准确率
            personal_avg = sum(answers) / len(answers)
            tag = user_problem_tags[(user_id, problem_id)]
            tag_id = user_problem_tags_ids[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            avg_elapsed_time = sum(user_problem_elapsed_times[(user_id, problem_id)]) / len(user_problem_elapsed_times[(user_id, problem_id)])
            
            # 如果有多次尝试，应用加权平均
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg
            
            processed_records.append({
                'user_id': user_id,
                'question_id': problem_id,
                'tags': tag,
                'tags_id': tag_id,
                'correct': weighted_avg,
                'timestamp': timestamp,
                'elapsed_time': avg_elapsed_time,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的用户-问题对数量: {len(multi_attempts)}")
        print(f"加权平均的alpha值: {alpha}")
    
    # 为数据添加随机顺序
    processed_df['random_order'] = processed_df.apply(lambda row: user_problem_orders.get((row['user_id'], row['question_id']), 0), axis=1)
    
    # 处理用户交互数据 - 使用预先生成的随机顺序
    user_inters = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    sorted_users = sorted(processed_df['user_id'].unique())
    
    for user_id in sorted_users:
        user_data = processed_df[processed_df['user_id'] == user_id].copy()
        
        # 获取该用户的问题列表和对应的数据
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['question_id']
            problem_data.append({
                'problem_id': problem_id,
                'tag_id': row['tags_id'],
                'correct': row['correct'],
                'timestamp': row['timestamp'],
                'elapsed_time': row['elapsed_time'],
                'random_order': row['random_order']
            })
        
        # 按随机顺序排序
        problem_data.sort(key=lambda x: x['random_order'])
        
        # 提取排序后的数据
        seq_len = len(problem_data)
        seq_problems = [str(item['problem_id']) for item in problem_data]
        seq_tags = [str(item['tag_id']) for item in problem_data]
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = [str(int(item['correct'])) for item in problem_data]  # 模式1使用整数
        else:
            seq_ans = [str(item['correct']) for item in problem_data]  # 模式2和3保留小数
            
        seq_submit_time = [str(int(item['timestamp'])) for item in problem_data]
        seq_response_cost = [str(int(item['elapsed_time'])) for item in problem_data]
        
        assert seq_len == len(seq_problems) == len(seq_tags) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inters.append(
            [[str(user_id), str(seq_len)], 
             seq_problems, 
             seq_tags, 
             seq_ans, 
             seq_submit_time, 
             seq_response_cost])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存标签映射
    tags_mapping_file = write_file.replace('.txt', '_tags_map.csv')
    os.makedirs(os.path.dirname(tags_mapping_file), exist_ok=True)
    
    with open(tags_mapping_file, 'w', encoding='utf-8') as f:
        f.write("tags,tags_id\n")
        for tag, id in sorted(tag_mapping.items()):
            f.write(f"{tag},{id}\n")
    print(f"标签映射保存至: {tags_mapping_file}")
    
    # 输出结果
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return write_dir, write_file

def read_data_from_csv(read_file, write_file, split_mode=1, time_gap_weeks=0, seed=42, dataset_name='ednet'):
    """处理CSV数据的主函数
    
    Args:
        read_file (str): 输入文件目录
        write_file (str): 输出文件路径
        split_mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，用于切分长序列
        seed (int): 随机种子
        dataset_name (str, optional): 数据集名称，用于路径替换
    """
    if split_mode not in [1, 2, 3]:
        raise ValueError(f"不支持的处理模式: {split_mode}")
    
    # 调用处理函数
    process_data(read_file, write_file, mode=split_mode, time_gap_weeks=time_gap_weeks, seed=seed, dataset_name=dataset_name)
