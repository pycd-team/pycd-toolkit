import os
import pandas as pd
import numpy as np
from collections import defaultdict
from .utils import set_seed, sta_infos, write_txt, change2timestamp, format_list2str, split_sequences_by_time_gap

KEYS = ["UserId", "SubjectId_level3_str", "QuestionId"]

def load_nips_data(primary_data_path, meta_data_dir, task_name):
    """加载NIPS数据集
    
    数据来源: https://competitions.codalab.org/competitions/25449 
    文档: https://arxiv.org/abs/2007.12061

    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称，如task_1_2或task_3_4

    Returns:
        DataFrame: 合并后的数据框
    """
    print("开始加载数据")
    answer_metadata_path = os.path.join(meta_data_dir, f"answer_metadata_{task_name}.csv")
    question_metadata_path = os.path.join(meta_data_dir, f"question_metadata_{task_name}.csv")
    subject_metadata_path = os.path.join(meta_data_dir, f"subject_metadata.csv")
    
    df_primary = pd.read_csv(primary_data_path)
    print(f"主数据长度: {len(df_primary)}")
    
    # 添加时间戳
    df_answer = pd.read_csv(answer_metadata_path)
    df_answer['answer_timestamp'] = df_answer['DateAnswered'].apply(change2timestamp)
    # 确保时间戳是毫秒级别的
    if not ((df_answer['answer_timestamp'] > 1000000000000).any()):
        df_answer['answer_timestamp'] = (df_answer['answer_timestamp'] * 1000).astype(int)
    
    df_question = pd.read_csv(question_metadata_path)
    df_subject = pd.read_csv(subject_metadata_path)
    
    # 只保留level 3
    keep_subject_ids = set(df_subject[df_subject['Level'] == 3]['SubjectId'])
    df_question['SubjectId_level3'] = df_question['SubjectId'].apply(lambda x: set(eval(x)) & keep_subject_ids)
    
    # 合并数据
    df_merge = df_primary.merge(df_answer[['AnswerId', 'answer_timestamp']], how='left')  # 合并答题时间
    df_merge = df_merge.merge(df_question[["QuestionId", "SubjectId_level3"]], how='left')  # 合并问题主题
    df_merge['SubjectId_level3_str'] = df_merge['SubjectId_level3'].apply(lambda x: "_".join([str(i) for i in x]) if isinstance(x, set) else "")
    
    print(f"合并后数据长度: {len(df_merge)}")
    print("数据加载完成")
    print(f"学生数量: {df_merge['UserId'].unique().size}")
    print(f"问题数量: {df_merge['QuestionId'].unique().size}")
    
    kcs = []
    for item in df_merge['SubjectId_level3'].values:
        if isinstance(item, set):
            kcs.extend(item)
    print(f"知识点数量: {len(set(kcs))}")
    
    return df_merge

def process_data(primary_data_path, write_file, mode=1, time_gap_weeks=0, meta_data_dir=None, task_name="task_3_4", seed=42, alpha=0.5):
    """处理NIPS数据集并输出到TXT文件，支持三种不同的处理模式
    
    Args:
        primary_data_path (str): 主数据路径
        write_file (str): 输出TXT文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，大于0时会切分序列
        meta_data_dir (str): 元数据目录路径
        task_name (str): 任务名称
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    # 加载数据
    df = load_nips_data(primary_data_path, meta_data_dir, task_name)
    
    # 数据统计
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗和预处理
    df['tmp_index'] = range(len(df))
    df = df.dropna(subset=["UserId", "answer_timestamp", "SubjectId_level3_str", "IsCorrect", "QuestionId"])
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")

    # 转换IsCorrect为数值类型
    df['IsCorrect'] = df['IsCorrect'].astype(int)
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        # 临时重命名列以适应split_sequences_by_time_gap函数
        df_temp = df.rename(columns={'UserId': 'user_id', 'answer_timestamp': 'time_done'})
        df_temp, gap_stats = split_sequences_by_time_gap(
            df_temp, 
            time_gap_weeks=time_gap_weeks,
            user_id_col='user_id',
            timestamp_col='time_done',
            timestamp_unit='ms'
        )
        # 恢复原列名
        df = df_temp.rename(columns={'user_id': 'UserId', 'time_done': 'answer_timestamp'})
        
        print(f"时间间隔切分统计 (间隔={time_gap_weeks} 周):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
    
    # 预先为每个用户生成一致的问题随机顺序
    user_problem_orders = {}
    for user_id in df['UserId'].unique():
        # 获取该用户的所有唯一问题
        user_problems = df[df['UserId'] == user_id]['QuestionId'].unique()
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
        sorted_data = df.sort_values(by=['UserId', 'QuestionId', 'answer_timestamp', 'tmp_index'])
        
        # 初始化结果列表
        processed_records = []
        
        # 使用一个集合来跟踪已经处理过的用户-问题对
        processed_pairs = set()
        
        # 遍历排序后的数据
        for _, row in sorted_data.iterrows():
            user_id = row['UserId']
            problem_id = row['QuestionId']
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
        user_problem_subjects = {}  # 存储每个用户-问题对的科目
        user_problem_timestamps = {}  # 存储最早的时间戳
        
        # 收集所有回答
        for _, row in df.iterrows():
            user_id = row['UserId']
            problem_id = row['QuestionId']
            correct = float(row['IsCorrect'])
            subject_id = row['SubjectId_level3_str']
            timestamp = row['answer_timestamp']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_subjects[pair] = subject_id  # 假设科目ID对于同一问题是一致的(以最后一次为准)
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
        
        # 计算平均值
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            subject_id = user_problem_subjects[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            
            processed_records.append({
                'UserId': user_id,
                'QuestionId': problem_id,
                'SubjectId_level3_str': subject_id,
                'IsCorrect': avg_correct,
                'answer_timestamp': timestamp,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的学生-问题对数量: {len(multi_attempts)}")
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        
        # 第1步: 收集每个用户-问题对的所有回答
        user_problem_answers = defaultdict(list)
        user_problem_subjects = {}  # 存储每个用户-问题对的科目
        user_problem_timestamps = {}  # 存储最早的时间戳
        
        for _, row in df.iterrows():
            user_id = row['UserId']
            problem_id = row['QuestionId']
            correct = float(row['IsCorrect'])
            subject_id = row['SubjectId_level3_str']
            timestamp = row['answer_timestamp']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_subjects[pair] = subject_id
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
        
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
            subject_id = user_problem_subjects[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            
            # 如果有多次尝试，应用加权平均
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg
            
            processed_records.append({
                'UserId': user_id,
                'QuestionId': problem_id,
                'SubjectId_level3_str': subject_id,
                'IsCorrect': weighted_avg,
                'answer_timestamp': timestamp,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的学生-问题对数量: {len(multi_attempts)}")
        print(f"加权平均的alpha值: {alpha}")
    
    processed_df = processed_df.sort_values(by=['UserId', 'QuestionId'])
    # 处理用户交互数据 - 使用预先生成的随机顺序
    user_inters = []
    
    # 确保用户顺序一致 - 按用户ID排序以保持三种模式输出一致
    if time_gap_weeks > 0:
        # 当应用时间间隔切分时，使用字符串排序
        sorted_users = sorted(processed_df['UserId'].unique(), key=str)
    else:
        # 未应用时间间隔切分时，使用默认排序
        sorted_users = sorted(processed_df['UserId'].unique())
    
    for user_id in sorted_users:
        user_data = processed_df[processed_df['UserId'] == user_id].copy()
        
        # 获取该用户的问题列表和对应的数据
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['QuestionId']
            problem_data.append({
                'problem_id': problem_id,
                'subject_id': row['SubjectId_level3_str'],
                'correct': row['IsCorrect'],
                'timestamp': row['answer_timestamp'],
                'random_order': user_problem_orders[user_id].get(problem_id, 0)
            })
        
        # 按随机顺序排序
        problem_data.sort(key=lambda x: x['random_order'])
        
        # 提取排序后的数据
        seq_len = len(problem_data)
        seq_problems = [item['problem_id'] for item in problem_data]
        seq_skills = [item['subject_id'] for item in problem_data]
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = [int(item['correct']) for item in problem_data]  # 模式1使用整数
        else:
            seq_ans = [float(item['correct']) for item in problem_data]  # 模式2和3保留小数
            
        seq_submit_time = [int(item['timestamp']) for item in problem_data]
        # NIPS数据集中没有响应时间信息，使用占位符
        seq_response_cost = ["NA"] * seq_len
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_submit_time) == len(seq_response_cost)
        
        user_inters.append(
            [[str(user_id), str(seq_len)], 
             format_list2str(seq_problems), 
             format_list2str(seq_skills), 
             format_list2str(seq_ans), 
             format_list2str(seq_submit_time), 
             format_list2str(seq_response_cost)])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 输出结果
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv(primary_data_path, write_file, split_mode=1, time_gap_weeks=0, meta_data_dir=None, task_name="task_3_4", seed=42):
    """处理CSV数据的主函数
    
    Args:
        primary_data_path (str): 主数据路径
        write_file (str): 输出TXT文件路径
        split_mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，用于切分长序列
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        seed (int): 随机种子
    """
    if split_mode not in [1, 2, 3]:
        raise ValueError(f"不支持的处理模式: {split_mode}")
    
    # 调用处理函数
    process_data(primary_data_path, write_file, mode=split_mode, time_gap_weeks=time_gap_weeks, 
               meta_data_dir=meta_data_dir, task_name=task_name, seed=seed)