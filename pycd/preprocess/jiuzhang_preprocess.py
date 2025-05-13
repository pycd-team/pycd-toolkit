import pandas as pd
import numpy as np
import os
from collections import defaultdict
from .utils import set_seed, sta_infos, write_txt, format_list2str, change2timestamp, replace_text, split_sequences_by_time_gap

KEYS = ["user_id", "knowledge_list", "jy_question_id"]

def process_knowledge_list(knowledge_str):
    """
    处理知识点列表字符串，统一格式并替换逗号，下划线
    """
    try:
        knowledge_list = eval(knowledge_str)
        if not knowledge_list:
            return ""
        
        # 处理每个知识点
        processed_list = []
        for kc in knowledge_list:
            # 替换英文逗号和中文逗号为破折号
            processed_kc = kc.replace(',', '@@@@').replace('，', '@@@@')
            processed_list.append(processed_kc)
            
        # 用下划线连接所有处理后的知识点
        return "_".join(processed_list)
    except Exception as e:
        print(f"Error processing knowledge string: {knowledge_str}, Error: {e}")
        return ""

def process_data(read_file, write_file, mode=1, time_gap_weeks=0, seed=42, alpha=0.5):
    """处理CSV数据并输出到TXT文件，支持三种不同的处理模式
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，大于0时会切分序列
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    # 读取数据
    df = pd.read_csv(read_file, encoding='utf-8', low_memory=False)
    
    # 处理用户ID中的下划线
    df.loc[:, 'user_id'] = df['user_id'].apply(replace_text)  # 将下划线替换为'####'
    df.loc[:, 'jy_question_id'] = df['jy_question_id'].astype(str).apply(replace_text)
    
    # 原始数据统计
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗
    df['tmp_index'] = range(len(df))
    _df = df.copy()
    
    # 处理知识点列表
    _df.loc[:, 'knowledge_list'] = _df['knowledge_list'].apply(process_knowledge_list)
    
    _df = _df[_df['knowledge_list'] != ""]
    _df = _df.dropna(subset=['user_id', 'jy_question_id', 'knowledge_list', 'is_correct', 'created_at'])
    
    # 验证数据格式
    assert all(_df['is_correct'].isin([0, 1])), "答案格式不正确"
    
    # 转换时间戳
    _df.loc[:, 'created_at'] = _df.loc[:, 'created_at'].apply(lambda t: change2timestamp(t, False))
    _df['is_correct'] = _df['is_correct'].astype(float)  # 确保可以计算平均值
    
    # 清洗后的数据统计
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(_df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        _df, gap_stats = split_sequences_by_time_gap(_df, time_gap_weeks, 'user_id', 'created_at', timestamp_unit='ms')
        print(f"时间间隔切分统计 (间隔={time_gap_weeks} 周):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
    
    # 预先为每个用户生成一致的问题随机顺序
    user_problem_orders = {}
    for user_id in _df['user_id'].unique():
        # 获取该用户的所有唯一问题
        user_problems = _df[_df['user_id'] == user_id]['jy_question_id'].unique()
        # 生成随机索引
        indices = np.arange(len(user_problems))
        np.random.shuffle(indices)
        # 创建问题到随机顺序的映射
        problem_order = {problem: order for problem, order in zip(user_problems, indices)}
        user_problem_orders[user_id] = problem_order
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个问题的第一次作答
        
        # 按用户ID、问题ID和回答顺序排序
        sorted_data = _df.sort_values(by=['user_id', 'jy_question_id', 'created_at', 'tmp_index'])
        
        # 初始化结果列表
        processed_records = []
        
        # 使用一个集合来跟踪已经处理过的用户-问题对
        processed_pairs = set()
        
        # 遍历排序后的数据
        for _, row in sorted_data.iterrows():
            user_id = row['user_id']
            problem_id = row['jy_question_id']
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
        user_problem_skills = {}  # 存储每个用户-问题对的技能ID
        user_problem_timestamps = {}  # 存储最早的时间戳
        
        # 收集所有回答
        for _, row in _df.iterrows():
            user_id = row['user_id']
            problem_id = row['jy_question_id']
            correct = float(row['is_correct'])
            skill_id = row['knowledge_list']
            timestamp = row['created_at']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id  # 假设技能ID对于同一问题是一致的(以最后一次为准)
            
            # 存储最早的时间戳
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp
        
        # 计算平均值
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            skill_id = user_problem_skills[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            
            processed_records.append({
                'user_id': user_id,
                'jy_question_id': problem_id,
                'knowledge_list': skill_id,
                'is_correct': avg_correct,
                'created_at': timestamp,  # 直接使用timestamp
                'response_time': 'NA',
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
        user_problem_skills = {}  # 存储每个用户-问题对的技能ID
        user_problem_timestamps = {}  # 存储最早的时间戳
        
        for _, row in _df.iterrows():
            user_id = row['user_id']
            problem_id = row['jy_question_id']
            correct = float(row['is_correct'])
            skill_id = row['knowledge_list']
            timestamp = row['created_at']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id
            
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
            skill_id = user_problem_skills[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            
            # 如果有多次尝试，应用加权平均
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg
            
            processed_records.append({
                'user_id': user_id,
                'jy_question_id': problem_id,
                'knowledge_list': skill_id,
                'is_correct': weighted_avg,
                'created_at': timestamp,  # 直接使用timestamp
                'response_time': 'NA',
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的学生-问题对数量: {len(multi_attempts)}")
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
    
    for user_id in sorted_users:
        user_data = processed_df[processed_df['user_id'] == user_id].copy()
        
        # 获取该用户的问题列表和对应的数据
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['jy_question_id']
            problem_data.append({
                'jy_question_id': problem_id,
                'knowledge_list': row['knowledge_list'],
                'is_correct': row['is_correct'],
                'created_at': row['created_at'],
                'response_time': 'NA',
                'random_order': user_problem_orders[user_id].get(problem_id, 0)
            })
        
        # 按随机顺序排序
        problem_data.sort(key=lambda x: x['random_order'])
        
        # 提取排序后的数据
        seq_len = len(problem_data)
        seq_problems = [str(item['jy_question_id']) for item in problem_data]
        seq_skills = [str(item['knowledge_list']) for item in problem_data]
        
        # 根据模式选择是否保留小数
        if mode == 1:
            seq_ans = [str(round(item['is_correct'])) for item in problem_data]  # 模式1使用整数
        else:
            seq_ans = [str(float(item['is_correct'])) for item in problem_data]  # 模式2和3保留小数
            
        seq_start_time = [str(int(item['created_at'])) for item in problem_data]
        seq_response_cost = ['NA'] * seq_len  # 确保长度匹配
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_start_time) == len(seq_response_cost)
        
        user_inters.append([
            [str(user_id), str(seq_len)],
            format_list2str(seq_problems),
            format_list2str(seq_skills),
            format_list2str(seq_ans),
            format_list2str(seq_start_time),
            format_list2str(seq_response_cost)
        ])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 输出结果
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    
    return

def read_data_from_csv(read_file, write_file, split_mode=1, time_gap_weeks=0, seed=42):
    """处理九章数据集的主函数
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        split_mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值(周)，用于切分长序列
        seed (int): 随机种子
    """
    if split_mode not in [1, 2, 3]:
        raise ValueError(f"不支持的处理模式: {split_mode}")
    
    # 调用处理函数
    process_data(read_file, write_file, mode=split_mode, time_gap_weeks=time_gap_weeks, seed=seed)
    
    return