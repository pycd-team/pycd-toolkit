import os
import pandas as pd
import numpy as np
import json
from tqdm import tqdm
from .utils import sta_infos, write_txt, change2timestamp, format_list2str, split_sequences_by_time_gap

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
    user_problem_pairs = df[['UserId', 'QuestionId']].drop_duplicates()
    
    # 为每个用户生成一致的随机顺序
    random_orders = {}
    
    # 对每个用户分别处理
    for user_id in user_problem_pairs['UserId'].unique():
        # 获取该用户的所有题目
        problems = user_problem_pairs[user_problem_pairs['UserId'] == user_id]['QuestionId'].tolist()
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
        "UserId": {},
        "QuestionId": {}
    }
    
    # 按字母顺序排序以确保一致性
    users = sorted(df['UserId'].unique())
    problems = sorted(df['QuestionId'].unique())
    
    # 创建映射
    for i, user in enumerate(users):
        id_mappings["UserId"][str(user)] = i + 1
    
    for i, problem in enumerate(problems):
        id_mappings["QuestionId"][str(problem)] = i + 1
    
    # 保存映射
    mapping_file = os.path.join(os.path.dirname(write_file_base), "id_mapping.json")
    os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
    
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(id_mappings, f, indent=4)
    
    print(f"ID mapping saved to: {mapping_file}")
    
    return id_mappings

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
    print("Start load data")
    answer_metadata_path = os.path.join(meta_data_dir, f"answer_metadata_{task_name}.csv")
    question_metadata_path = os.path.join(meta_data_dir, f"question_metadata_{task_name}.csv")
    student_metadata_path = os.path.join(meta_data_dir, f"student_metadata_{task_name}.csv")
    subject_metadata_path = os.path.join(meta_data_dir, f"subject_metadata.csv")
    
    df_primary = pd.read_csv(primary_data_path)
    print(f"len df_primary is {len(df_primary)}")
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
    
    print(f"len df_merge is {len(df_merge)}")
    print("Finish load data")
    print(f"Num of student {df_merge['UserId'].unique().size}")
    print(f"Num of question {df_merge['QuestionId'].unique().size}")
    
    kcs = []
    for item in df_merge['SubjectId_level3'].values:
        if isinstance(item, set):
            kcs.extend(item)
    print(f"Num of knowledge {len(set(kcs))}")
    
    return df_merge

def process_data_with_consistent_order(primary_data_path, meta_data_dir, task_name, write_file, mode=1, time_gap_weeks=0, alpha=0.5, seed=42):
    """使用一致的随机顺序处理NIPS数据集
    
    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        write_file (str): 输出文件路径
        mode (int): 处理模式 (1, 2, 或 3)
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 模式3中的个人准确率权重系数
        seed (int): 随机种子
    """
    set_seed(seed)
    stares = []
    
    KEYS = ["UserId", "SubjectId_level3_str", "QuestionId"]
    
    # 加载数据
    df = load_nips_data(primary_data_path, meta_data_dir, task_name)
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 数据清洗和预处理
    df['tmp_index'] = range(len(df))
    df = df.dropna(subset=["UserId", "answer_timestamp", "SubjectId_level3_str", "IsCorrect", "QuestionId"])
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 生成一致的ID映射
    write_file_base = os.path.dirname(write_file)
    id_mappings = create_consistent_id_mappings(df, write_file_base, seed)
    
    # 由于subject本身就是数值，直接使用原始值
    # 不需要额外的ID映射
    
    # 基于时间间隔切分序列
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df.rename(columns={'answer_timestamp': 'time_done', 'UserId': 'user_id'}), time_gap_weeks)
        print(f"Time gap splitting stats (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
        
        # 重命名回原列名
        df = df.rename(columns={'time_done': 'answer_timestamp', 'user_id': 'UserId'})
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
        print(f"after time gap splitting interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 生成一致的随机顺序
    random_orders = generate_consistent_random_order(df, seed)
    df['random_order'] = df.apply(lambda row: random_orders.get((row['UserId'], row['QuestionId']), 0), axis=1)
    
    # 转换IsCorrect为数值类型
    df['IsCorrect'] = df['IsCorrect'].astype(int)
    
    # 根据不同模式处理数据
    if mode == 1:
        # 模式1: 保留每个用户对每个题目的第一次作答
        clean_df = df.sort_values(by=['UserId', 'QuestionId', 'answer_timestamp', 'tmp_index'])
        clean_df = clean_df.drop_duplicates(subset=['UserId', 'QuestionId'], keep='first')
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
        print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = clean_df
        
    elif mode == 2:
        # 模式2: 计算每个用户对每个题目的平均准确率
        avg_correct = df.groupby(['UserId', 'QuestionId']).agg({
            'IsCorrect': 'mean',
            'SubjectId_level3_str': 'first',
            'random_order': 'first',
            'answer_timestamp': 'min',
            'tmp_index': 'first'
        }).reset_index()
        
        # 计算每个题目被作答的次数
        attempt_counts = df.groupby(['UserId', 'QuestionId']).size().reset_index(name='attempt_count')
        avg_correct = pd.merge(avg_correct, attempt_counts, on=['UserId', 'QuestionId'])
        
        # 打印多次尝试的信息
        multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
        print(f"Number of user-questions with multiple attempts: {len(multi_attempts)}")
        
        ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
        print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
        
        processed_df = avg_correct
        
    elif mode == 3:
        # 模式3: 对多次作答使用加权平均
        # 1. 计算每个用户对每个题目的平均准确率
        user_problem_avg = df.groupby(['UserId', 'QuestionId']).agg({
            'IsCorrect': 'mean',
            'SubjectId_level3_str': 'first',
            'random_order': 'first',
            'answer_timestamp': 'min',
            'tmp_index': 'first'
        }).reset_index()
        
        # 2. 计算每个题目的全局平均准确率
        problem_global_avg = df.groupby('QuestionId')['IsCorrect'].mean().reset_index(name='global_avg')
        
        # 3. 合并全局平均准确率
        merged_df = pd.merge(user_problem_avg, problem_global_avg, on='QuestionId')
        
        # 4. 计算尝试次数
        attempt_counts = df.groupby(['UserId', 'QuestionId']).size().reset_index(name='attempt_count')
        merged_df = pd.merge(merged_df, attempt_counts, on=['UserId', 'QuestionId'])
        
        # 5. 对多次回答的题目应用加权平均
        multi_attempt_mask = merged_df['attempt_count'] > 1
        merged_df.loc[multi_attempt_mask, 'IsCorrect'] = (
            alpha * merged_df.loc[multi_attempt_mask, 'IsCorrect'] + 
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
    if time_gap_weeks > 0:
        # 当应用时间间隔切分时，使用字符串排序
        sorted_students = sorted(processed_df['studentId'].unique(), key=str)
    else:
        # 未应用时间间隔切分时，使用默认排序
        sorted_students = sorted(processed_df['studentId'].unique())
    
    
    for student in sorted_students:
        group = processed_df[processed_df['UserId'] == user]
        # 按照随机顺序排序
        group = group.sort_values('random_order')
        seq_len = len(group)
        
        # 提取数据
        seq_problems = format_list2str(group['QuestionId'])
        seq_skills = format_list2str(group['SubjectId_level3_str'])
        
        # 根据模式选择是否保留小数准确率
        if mode == 1:
            seq_ans = format_list2str(group['IsCorrect'].astype(int))  # 模式1使用整数
        else:
            seq_ans = format_list2str(group['IsCorrect'])  # 模式2和3保留小数
            
        # 时间戳处理 - 确保是毫秒级别
        seq_start_time = format_list2str(group['answer_timestamp'].astype(int))
        # NIPS数据集中没有响应时间，使用NA
        seq_response_cost = ["NA"] * seq_len
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_start_time) == len(seq_response_cost)
        
        user_inter.append(
            [[str(user), str(seq_len)], 
             seq_problems, 
             seq_skills, 
             seq_ans, 
             seq_start_time, 
             seq_response_cost])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    
    # 不需要保存主题映射，因为主题本身已经是数值ID
    
    write_txt(write_file, user_inter)
    print("\n".join(stares))

def read_data_from_csv_mode_1(primary_data_path, meta_data_dir, task_name, write_file, time_gap_weeks=0, seed=42):
    """模式1: 保留每个用户对每个题目的第一次作答，并随机打乱用户的作答序列
    
    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(primary_data_path, meta_data_dir, task_name, write_file, mode=1, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_2(primary_data_path, meta_data_dir, task_name, write_file, time_gap_weeks=0, seed=42):
    """模式2: 计算每个用户对每个题目的平均准确率，并随机打乱用户的作答序列
    
    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        seed (int): 随机种子
    """
    process_data_with_consistent_order(primary_data_path, meta_data_dir, task_name, write_file, mode=2, time_gap_weeks=time_gap_weeks, seed=seed)

def read_data_from_csv_mode_3(primary_data_path, meta_data_dir, task_name, write_file, time_gap_weeks=0, alpha=0.5, seed=42):
    """模式3: 对多次作答使用加权平均（结合个人和全局平均），并随机打乱用户的作答序列
    
    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        write_file (str): 输出文件路径
        time_gap_weeks (int): 时间间隔阈值，单位为周，0表示不切分序列
        alpha (float): 个人准确率权重系数（0-1之间）
        seed (int): 随机种子
    """
    process_data_with_consistent_order(primary_data_path, meta_data_dir, task_name, write_file, mode=3, time_gap_weeks=time_gap_weeks, alpha=alpha, seed=seed)

# 保留原始函数以确保向后兼容性
def read_data_from_csv(primary_data_path, meta_data_dir, task_name, write_file):
    """原始NIPS数据处理函数
    
    Args:
        primary_data_path (str): 主数据路径
        meta_data_dir (str): 元数据目录
        task_name (str): 任务名称
        write_file (str): 输出文件路径
        
    Returns:
        tuple: 写入目录和写入文件路径
    """
    stares = []
    df = load_nips_data(primary_data_path, meta_data_dir, task_name)
    
    KEYS = ["UserId", "SubjectId_level3_str", "QuestionId"]
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    df = df.dropna(subset=["UserId", "answer_timestamp", "SubjectId_level3_str", "IsCorrect", "QuestionId"])
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")

    user_inters = get_user_inters(df)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(write_file), exist_ok=True)
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    
    return os.path.dirname(write_file), write_file

def get_user_inters(df):
    """将数据框转换为用户序列
    
    Args:
        df (DataFrame): 合并后的数据框

    Returns:
        List: 用户交互序列列表
    """
    # 确保用户顺序一致 - 按用户ID排序
    sorted_users = sorted(df['UserId'].unique())
    
    for user in sorted_users:
        group = df[df['UserId'] == user]
        group = group.sort_values(["answer_timestamp", "tmp_index"], ascending=True)

        seq_skills = group['SubjectId_level3_str'].tolist()
        seq_ans = group['IsCorrect'].astype(int).tolist()
        seq_response_cost = ["NA"] * len(group)
        # 确保时间戳是毫秒级别的
        seq_start_time = group['answer_timestamp'].astype(int).tolist()
        seq_problems = group['QuestionId'].tolist()
        seq_len = len(group)
        
        user_inters.append(
            [[str(user), str(seq_len)],
             format_list2str(seq_problems),
             format_list2str(seq_skills),
             format_list2str(seq_ans),
             format_list2str(seq_start_time),
             format_list2str(seq_response_cost)])
    return user_inters
