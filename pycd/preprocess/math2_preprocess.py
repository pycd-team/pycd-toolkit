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

q_file = "../data/math2/q.txt"
KEYS = ["user_id", "skill_id", "problem_id"]

def read_data_from_txt_mode(math2_file, write_file, seed=42):
    """
    处理方式1：只保留每个学生对每个问题的第一次作答记录，并对每个学生的答题顺序随机打乱
    """
    set_seed(seed)  # 设置随机种子
    stares = []
    
    # 读取数据
    math2_data = pd.read_csv(math2_file, sep='\t', header=None)
    q_data = pd.read_csv(q_file, sep='\t', header=None)
    
    # 排除math2_data最后4列，q_data最后4行(主观题)
    math2_data = math2_data.iloc[:, :-4]
    q_data = q_data.iloc[:-4, :] 
    
    # 转换为DataFrame格式，并在转换时进行随机打乱
    rows = []
    for student_id in range(len(math2_data)):
        # 为每个学生创建问题列表并随机打乱
        problem_indices = np.arange(math2_data.shape[1])
        np.random.shuffle(problem_indices)
        
        for idx in problem_indices:
            skill = '_'.join([str(i) for i, x in enumerate(q_data.iloc[idx]) if x == 1])
            rows.append({
                'user_id': str(student_id),
                'problem_id': str(idx),
                'skill_id': skill,
                'correct': str(math2_data.iloc[student_id, idx]),
                'order_id': str(len(rows))  # 使用新的顺序作为order_id
            })
    
    df = pd.DataFrame(rows)
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"original interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    df['tmp_index'] = range(len(df))
    
    # 只保留每个用户对每个问题的第一次记录
    clean_df = df.sort_values(by=['user_id', 'problem_id', 'order_id', 'tmp_index'])
    clean_df = clean_df.drop_duplicates(subset=['user_id', 'problem_id'], keep='first')
    
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(clean_df, KEYS, stares)
    print(f"First interaction keep after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")

    # 按用户ID分组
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

