import pandas as pd
import numpy as np
import os
import random
from collections import defaultdict
from tqdm import tqdm
from .utils import set_seed, sta_infos, write_txt, replace_text, format_list2str, split_sequences_by_time_gap

KEYS = ["user_id", "topic", "exercise_id"]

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
            print(f"已存在于字典中的题目: {name}: {topic}, {dq2c[name]}")
    print(f"题目到主题映射数量: {len(dq2c)}")
    return dq2c

def process_data(read_file, write_file, mode=1, time_gap_weeks=0, dq2c=None, seed=42, alpha=0.5, sample_size=5000, min_seq_len=15):
    """处理CSV数据并输出到TXT文件，支持三种不同的处理模式，并添加学生采样功能
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，大于0时会切分序列
        dq2c (dict): 题目到主题的映射字典
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
        sample_size (int): 要采样的学生数量
        min_seq_len (int): 最小序列长度，用于筛选有足够交互的学生
    """
    set_seed(seed)
    stares = []
    
    # 加载数据
    df = pd.read_csv(read_file)
    print(f"原始数据形状: {df.shape}")
    
    # 计算每个用户的序列长度
    user_seq_lengths = df.groupby('user_id').size()
    print(f"原始数据中的用户数量: {len(user_seq_lengths)}")
    
    # 找出序列长度大于等于最小长度要求的用户
    qualified_users = user_seq_lengths[user_seq_lengths >= min_seq_len].index.tolist()
    print(f"序列长度 >= {min_seq_len} 的用户数量: {len(qualified_users)}")
    
    if len(qualified_users) < sample_size:
        print(f"警告: 符合最小长度要求的用户数({len(qualified_users)})少于采样数量({sample_size})")
        print(f"将使用所有符合条件的用户，共 {len(qualified_users)} 个")
        sample_size = len(qualified_users)
    
    if sample_size > 0 and sample_size < len(qualified_users):
        # 设置随机种子并从合格用户中随机抽样
        random.seed(seed)
        sampled_users = random.sample(qualified_users, sample_size)
        print(f"已采样 {len(sampled_users)} 个用户，所有用户序列长度 >= {min_seq_len}")
    else:
        # 使用所有合格用户
        sampled_users = qualified_users
        print(f"使用所有符合条件的用户，共 {len(sampled_users)} 个")
    
    # 筛选包含采样用户的数据
    df = df[df['user_id'].isin(sampled_users)]
    print(f"采样后的数据形状: {df.shape}")
    
    # 验证采样后的用户序列长度
    sampled_seq_lengths = df.groupby('user_id').size()
    print(f"采样用户的平均序列长度: {sampled_seq_lengths.mean():.2f}")
    print(f"采样用户的最小序列长度: {sampled_seq_lengths.min()}")
    print(f"采样用户的最大序列长度: {sampled_seq_lengths.max()}")
    
    # 加载题目到主题的映射，并处理题目和主题文本
    df["topic"] = df["exercise"].apply(lambda q: "NANA" if q not in dq2c else dq2c[q])
    df["exercise"] = df["exercise"].apply(replace_text)
    df["topic"] = df["topic"].apply(replace_text)
    df = df[df["topic"] != "NANA"]
    
    # 为exercise创建唯一的exercise_id（数值型）
    exercise_mapping = {ex: idx+1 for idx, ex in enumerate(df["exercise"].unique())}
    df["exercise_id"] = df["exercise"].map(exercise_mapping)
    
    # 数据统计
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"预处理后数据: 交互数: {ins}, 用户数: {us}, 问题数: {qs}, 概念数: {cs}")
    
    # 数据清洗和预处理
    df["index"] = range(df.shape[0])
    print(f"预处理记录形状: {df.shape}")
    
    df = df[["index", "user_id", "exercise", "exercise_id", "time_done", "time_taken_attempts", "correct", "count_attempts", "topic"]]
    df = df.dropna(subset=["user_id", "exercise_id", "time_done", "correct"])
    df = df[df["correct"].isin([False, True])]
    
    # 转换correct为数值型
    df["correct"] = df["correct"].map({True: 1, False: 0})
    
    # 处理时间字段
    df["time_taken_attempts"] = (df["time_taken_attempts"].fillna(-100)).astype(str)
    df.loc[:, "time_taken_attempts"] = df["time_taken_attempts"].astype(str).apply(lambda x: int(x.split("&")[0])*1000)
    df.loc[:, "time_done"] = df["time_done"].astype(int)
    
    # 确保time_done是毫秒级别的整数
    df.loc[:, "time_done"] = df["time_done"].apply(lambda x: int(str(x)[:13]))
    
    # 为主题创建一个唯一ID
    topic_mapping = {topic: idx+1 for idx, topic in enumerate(df["topic"].unique())}
    df["topic_id"] = df["topic"].map(topic_mapping)
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(
            df, 
            time_gap_weeks=time_gap_weeks,
            user_id_col='user_id',
            timestamp_col='time_done',
            timestamp_unit='ms'
        )
        print(f"时间间隔切分统计 (间隔={time_gap_weeks} 周):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
    
    # 预先为每个用户生成一致的问题随机顺序
    user_problem_orders = {}
    for user_id in df['user_id'].unique():
        # 获取该用户的所有唯一问题
        user_problems = df[df['user_id'] == user_id]['exercise_id'].unique()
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
        sorted_data = df.sort_values(by=['user_id', 'exercise_id', 'time_done', 'index'])
        
        # 初始化结果列表
        processed_records = []
        
        # 使用一个集合来跟踪已经处理过的用户-问题对
        processed_pairs = set()
        
        # 遍历排序后的数据
        for _, row in sorted_data.iterrows():
            user_id = row['user_id']
            problem_id = row['exercise_id']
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
        user_problem_topics = {}  # 存储每个用户-问题对的主题
        user_problem_timestamps = {}  # 存储最早的时间戳
        user_problem_response_times = defaultdict(list)  # 存储响应时间
        
        # 收集所有回答
        for _, row in df.iterrows():
            user_id = row['user_id']
            problem_id = row['exercise_id']
            correct = float(row['correct'])
            topic_id = row['topic_id']
            timestamp = row['time_done']
            response_time = row['time_taken_attempts']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_topics[pair] = topic_id  # 假设主题ID对于同一问题是一致的(以最后一次为准)
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
                
            # 存储响应时间
            user_problem_response_times[pair].append(response_time)
        
        # 计算平均值
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            topic_id = user_problem_topics[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            avg_response_time = sum(user_problem_response_times[(user_id, problem_id)]) / len(user_problem_response_times[(user_id, problem_id)])
            
            processed_records.append({
                'user_id': user_id,
                'exercise_id': problem_id,
                'topic_id': topic_id,
                'correct': avg_correct,
                'time_done': timestamp,
                'time_taken_attempts': avg_response_time,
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
        user_problem_topics = {}  # 存储每个用户-问题对的主题
        user_problem_timestamps = {}  # 存储最早的时间戳
        user_problem_response_times = defaultdict(list)  # 存储响应时间
        
        for _, row in df.iterrows():
            user_id = row['user_id']
            problem_id = row['exercise_id']
            correct = float(row['correct'])
            topic_id = row['topic_id']
            timestamp = row['time_done']
            response_time = row['time_taken_attempts']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_topics[pair] = topic_id
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
                
            # 存储响应时间
            user_problem_response_times[pair].append(response_time)
        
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
            topic_id = user_problem_topics[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            avg_response_time = sum(user_problem_response_times[(user_id, problem_id)]) / len(user_problem_response_times[(user_id, problem_id)])
            
            # 如果有多次尝试，应用加权平均
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg
            
            processed_records.append({
                'user_id': user_id,
                'exercise_id': problem_id,
                'topic_id': topic_id,
                'correct': weighted_avg,
                'time_done': timestamp,
                'time_taken_attempts': avg_response_time,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的用户-问题对数量: {len(multi_attempts)}")
        print(f"加权平均的alpha值: {alpha}")
    
    # 处理用户交互数据 - 使用预先生成的随机顺序
    user_inters = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    if time_gap_weeks > 0:
        # 当应用时间间隔切分时，使用字符串排序
        sorted_users = sorted(processed_df['user_id'].unique(), key=str)
    else:
        # 未应用时间间隔切分时，使用默认排序
        sorted_users = sorted(processed_df['user_id'].unique())
    
    for user_id in tqdm(sorted_users, desc="处理用户数据"):
        user_data = processed_df[processed_df['user_id'] == user_id].copy()
        
        # 获取该用户的问题列表和对应的数据
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['exercise_id']
            problem_data.append({
                'problem_id': problem_id,
                'topic_id': row['topic_id'],
                'correct': row['correct'],
                'time_done': row['time_done'],
                'time_taken': row['time_taken_attempts'],
                'random_order': user_problem_orders[user_id].get(problem_id, 0)
            })
        
        # 按随机顺序排序
        problem_data.sort(key=lambda x: x['random_order'])
        
        # 提取排序后的数据
        seq_len = len(problem_data)
        seq_problems = [int(item['problem_id']) for item in problem_data]
        seq_topics = [int(item['topic_id']) for item in problem_data]
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = [int(item['correct']) for item in problem_data]  # 模式1使用整数
        else:
            seq_ans = [item['correct'] for item in problem_data]  # 模式2和3保留小数
            
        seq_submit_time = [str(int(item['time_done'])) for item in problem_data]
        seq_response_cost = [str(int(item['time_taken'])) for item in problem_data]
        
        assert seq_len == len(seq_problems) == len(seq_topics) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inters.append(
            [[str(user_id), str(seq_len)], 
             format_list2str(seq_problems), 
             format_list2str(seq_topics), 
             format_list2str(seq_ans), 
             format_list2str(seq_submit_time), 
             format_list2str(seq_response_cost)])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 保存主题映射和习题映射
    topic_mapping_file = write_file.replace('.txt', '_topic_map.csv')
    os.makedirs(os.path.dirname(topic_mapping_file), exist_ok=True)
    
    with open(topic_mapping_file, 'w', encoding='utf-8') as f:
        f.write("topic,topic_id\n")
        for topic, id in sorted(topic_mapping.items()):
            f.write(f"{topic},{id}\n")
    print(f"主题映射保存至: {topic_mapping_file}")
    
    # 保存exercise到exercise_id的映射
    exercise_mapping_file = write_file.replace('.txt', '_exercise_map.csv')
    os.makedirs(os.path.dirname(exercise_mapping_file), exist_ok=True)
    
    with open(exercise_mapping_file, 'w', encoding='utf-8') as f:
        f.write("exercise,exercise_id\n")
        for exercise, ex_id in sorted(exercise_mapping.items()):
            f.write(f"{exercise},{ex_id}\n")
    print(f"习题映射保存至: {exercise_mapping_file}")
    
    # 输出结果
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv(read_file, write_file, split_mode, time_gap_weeks, dq2c, seed=42, sample_size=5000, min_seq_len=15):
    """处理CSV数据的主函数，添加学生采样功能
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        split_mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，用于切分长序列
        dq2c (dict): 题目到主题的映射字典
        seed (int): 随机种子
        sample_size (int): 要采样的学生数量，默认为5000
        min_seq_len (int): 最小序列长度，用于筛选有足够交互的学生
    """
    if split_mode not in [1, 2, 3]:
        raise ValueError(f"不支持的处理模式: {split_mode}")
    
    # 调用处理函数，添加sample_size和min_seq_len参数
    process_data(read_file, write_file, mode=split_mode, time_gap_weeks=time_gap_weeks, 
                 dq2c=dq2c, seed=seed, sample_size=sample_size, min_seq_len=min_seq_len)