import pandas as pd
import numpy as np
from .utils import sta_infos, write_txt, format_list2str, set_seed
from collections import defaultdict

KEYS = ["user_id", "skill_id", "problem_id"]

def process_data(read_file, write_file, mode=1, seed=42, alpha=0.5):
    """处理CSV数据并输出到TXT文件，支持三种不同的处理模式
    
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
    df = pd.read_csv(read_file, encoding='latin-1', dtype=str)

    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")

    # 删除关键字段中有缺失值的行
    df = df.dropna(subset=["user_id", "problem_id", "skill_id", "correct", "order_id"])
    # 将correct列转换为浮点数(mode用)
    df['correct'] = df['correct'].astype(float)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 预先为每个用户生成一致的问题随机顺序(确保不同mode下问题以随机但一致的顺序出现)
    user_problem_orders = {} # {user_id1: {problem_id1: random_index1, problem_id2: random_index2, ...},xxx}
    for user_id in df['user_id'].unique():
        # 获取该用户的所有唯一问题
        user_problems = df[df['user_id'] == user_id]['problem_id'].unique()
        # 生成随机索引
        indices = np.arange(len(user_problems))
        np.random.shuffle(indices)
        # 创建问题到随机顺序的映射
        problem_order = {problem: order for problem, order in zip(user_problems, indices)}
        user_problem_orders[user_id] = problem_order # {user:{question_id: index,xxx},xxx}
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个问题的第一次作答
        
        # 按用户ID、问题ID和回答顺序排序
        sorted_data = df.sort_values(by=['user_id', 'problem_id', 'order_id'])
        
        # 初始化结果列表
        processed_records = []
        
        # 使用一个集合来跟踪已经处理过的用户-问题对
        processed_pairs = set()
        
        # 遍历排序后的数据
        for _, row in sorted_data.iterrows():
            user_id = row['user_id']
            problem_id = row['problem_id']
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
        user_problem_answers = defaultdict(list) # {(user_id, problem_id): [correct1, correct2, ...]}
        user_problem_skills = {}  # 存储每个用户-问题对的技能ID {(user_id, problem_id): skill_id}
        
        # 收集所有回答
        for _, row in df.iterrows():
            user_id = row['user_id']
            problem_id = row['problem_id']
            correct = float(row['correct'])
            skill_id = row['skill_id']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id  # 假设技能ID对于同一问题是一致的 (以最后一次为准)
        
        # 计算平均值
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            skill_id = user_problem_skills[(user_id, problem_id)]
            
            processed_records.append({
                'user_id': user_id,
                'problem_id': problem_id,
                'skill_id': skill_id,
                'correct': avg_correct,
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
        user_problem_skills = {}

        for _, row in df.iterrows():
            user_id = row['user_id']
            problem_id = row['problem_id']
            correct = float(row['correct'])
            skill_id = row['skill_id']
            
            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id
        
        # 第2步: 计算每个问题的全局平均准确率
        problem_all_answers = defaultdict(list) #{problem_id: [correct1, correct2, ...]}
        for (user_id, problem_id), answers in user_problem_answers.items():
            for answer in answers:
                problem_all_answers[problem_id].append(answer)

        problem_global_avg = {} # {problem_id: avg_correct}
        for problem_id, answers in problem_all_answers.items():
            problem_global_avg[problem_id] = sum(answers) / len(answers)
        
        # 第3步: 计算每个用户-问题对的加权平均
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            # 计算个人平均准确率
            personal_avg = sum(answers) / len(answers)
            skill_id = user_problem_skills[(user_id, problem_id)]
            
            # 如果有多次尝试，应用加权平均
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg
            
            processed_records.append({
                'user_id': user_id,
                'problem_id': problem_id,
                'skill_id': skill_id,
                'correct': weighted_avg,
                'attempt_count': len(answers)
            })
        
        # 转换回DataFrame
        processed_df = pd.DataFrame(processed_records)
        
        # 打印多次尝试的信息
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"多次尝试的学生-问题对数量: {len(multi_attempts)}")
        print(f"加权平均的alpha值: {alpha}")
    
    processed_df = processed_df.sort_values(by=['user_id', 'problem_id'])
    # 打印处理后的统计信息
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(processed_df, KEYS, stares)
    print(f"处理后数据: 交互数: {ins}, 用户数: {us}, 问题数: {qs}, 概念数: {cs}")
    
    # 处理用户交互数据 - 使用预先生成的随机顺序
    user_inters = []
    
    for user_id in processed_df['user_id'].unique():
        user_data = processed_df[processed_df['user_id'] == user_id].copy()
        
        # 获取该用户的问题列表和对应的数据
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['problem_id']
            problem_data.append({
                'problem_id': problem_id,
                'skill_id': row['skill_id'],
                'correct': row['correct'],
                'random_order': user_problem_orders[user_id].get(problem_id, 0)
            })
        
        # 按随机顺序排序
        problem_data.sort(key=lambda x: x['random_order'])
        
        # 提取排序后的数据
        seq_len = len(problem_data)
        seq_problems = [item['problem_id'] for item in problem_data]
        seq_skills = [item['skill_id'] for item in problem_data]
        if mode == 1:
            seq_ans = [int(item['correct']) for item in problem_data]  # 模式1使用整数
        else:
            seq_ans = [item['correct'] for item in problem_data]  # 模式2和3保留小数
        seq_start_time = ['NA']
        seq_response_cost = ['NA']
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans)
        
        user_inters.append(
            [[str(user_id), str(seq_len)], 
             format_list2str(seq_problems), 
             format_list2str(seq_skills), 
             format_list2str(seq_ans), 
             seq_start_time, 
             seq_response_cost])
    
    # 输出结果
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv(read_file, write_file, split_mode, seed=42):
    """处理CSV数据的主函数
    
    Args:
        read_file (str): 输入CSV文件路径
        write_file (str): 输出TXT文件路径
        split_mode (int): 处理模式 (1, 2, 或 3)
        seed (int): 随机种子
    """
    if split_mode not in [1, 2, 3]:
        raise ValueError(f"不支持的处理模式: {split_mode}")
    
    # 调用处理函数
    process_data(read_file, write_file, mode=split_mode, seed=seed)