import pandas as pd
from .utils import sta_infos, write_txt, format_list2str

KEYS = ["user_id", "skill_id", "problem_id"]

def read_data_from_csv_mode_1(read_file, write_file):
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    # 正确处理：移除带星号的语法错误
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 新增：只保留每个用户对每个问题的第一次记录
    clean_df = clean_df.sort_values(by=['user_id', 'problem_id', 'order_id', 'tmp_index'])
    clean_df = clean_df.drop_duplicates(subset=['user_id', 'problem_id'], keep='first')
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    

    # 修正：移除带星号的语法错误
    ui_df = clean_df.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['tmp_index'])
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
    # return read_file, write_file


def read_data_from_csv_mode_2(read_file, write_file):
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    
    # 移除缺失值
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 转换correct列为数值型，以便计算平均值
    clean_df['correct'] = clean_df['correct'].astype(float)
    
    # 计算每个学生对每个问题的平均准确率
    avg_correct = clean_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',  # 保留第一次出现的skill_id
        'order_id': 'first',  # 保留第一次出现的order_id
        'tmp_index': 'first'  # 保留第一次出现的tmp_index
    }).reset_index()
    
    # 按用户ID和问题ID分组，计算每个问题被作答的次数
    attempt_counts = clean_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
    
    # 将尝试次数信息合并回平均准确率数据框
    avg_correct = pd.merge(avg_correct, attempt_counts, on=['user_id', 'problem_id'])
    
    # 打印有关多次尝试问题的信息
    multi_attempts = avg_correct[avg_correct['attempt_count'] > 1]
    print(f"Number of studeng-questions with multiple attempts: {len(multi_attempts)}")
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(avg_correct, KEYS, stares)
    print(f"Average accuracy after grouping interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 按用户ID分组
    ui_df = avg_correct.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['tmp_index'])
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


def read_data_from_csv_mode_3(read_file, write_file, alpha=0.5):
    """
    处理数据，对多次作答的题目，使用个人准确率和全局题目准确率的加权平均
    对于只回答一次的题目，保持原始值不变
    
    Args:
        read_file: 输入CSV文件路径
        write_file: 输出TXT文件路径
        alpha: 个人准确率的权重，全局准确率权重为(1-alpha)
    """
    stares = []
    df = pd.read_csv(read_file, encoding = 'latin-1', dtype=str)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    
    # 移除缺失值
    clean_df = df.dropna(subset=["user_id","problem_id", "skill_id", "correct", "order_id"])
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"NA after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 转换correct列为数值型，以便计算平均值
    clean_df['correct'] = clean_df['correct'].astype(float)
    
    # 1. 计算每个学生对每个问题的平均准确率
    user_problem_avg = clean_df.groupby(['user_id', 'problem_id']).agg({
        'correct': 'mean',
        'skill_id': 'first',  # 保留第一次出现的skill_id
        'order_id': 'first',  # 保留第一次出现的order_id
        'tmp_index': 'first'  # 保留第一次出现的tmp_index
    }).reset_index()
    
    # 2. 计算每个问题的全局平均准确率
    problem_global_avg = clean_df.groupby('problem_id')['correct'].mean().reset_index(name='global_avg')
    
    # 3. 将全局平均准确率合并到用户-问题数据框
    merged_df = pd.merge(user_problem_avg, problem_global_avg, on='problem_id')
    
    # 4. 按用户ID和问题ID分组，计算每个问题被作答的次数
    attempt_counts = clean_df.groupby(['user_id', 'problem_id']).size().reset_index(name='attempt_count')
    
    # 5. 将尝试次数信息合并回平均准确率数据框
    merged_df = pd.merge(merged_df, attempt_counts, on=['user_id', 'problem_id'])
    
    # 6. 仅对多次回答的问题应用加权平均，保持correct列名
    multi_attempt_mask = merged_df['attempt_count'] > 1
    merged_df.loc[multi_attempt_mask, 'correct'] = (
        alpha * merged_df.loc[multi_attempt_mask, 'correct'] + 
        (1 - alpha) * merged_df.loc[multi_attempt_mask, 'global_avg']
    )
    
    # 打印有关多次尝试问题的信息
    multi_attempts = merged_df[multi_attempt_mask]
    print(f"Number of student-questions with multiple attempts: {len(multi_attempts)}")
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(merged_df, KEYS, stares)
    print(f"Processed data after handling multiple attempts: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # 按用户ID分组
    ui_df = merged_df.groupby('user_id', sort=False)
    user_inters = []
    for ui in ui_df:
        user, tmp_inter = ui[0], ui[1]
        tmp_inter = tmp_inter.sort_values(by=['tmp_index'])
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