import os
import sys
import pandas as pd
import numpy as np
import json
import copy
from .utils import sta_infos, set_seed

def read_data(fname, min_seq_len=3, response_set=None):
    """
    读取原始数据，删除长度小于min_seq_len的用户序列
    支持各种类型的response值
    
    Args:
        fname: 数据文件路径
        min_seq_len: 最小序列长度
        response_set: 有效的回答值集合，如果为None则接受任何数值
        
    Returns:
        DataFrame: 处理后的数据框
        set: 有效字段集合
    """
    effective_keys = set()
    dres = dict()
    delstu, delnum, badr = 0, 0, 0
    goodnum = 0
    with open(fname, "r", encoding="utf8") as fin:
        i = 0
        lines = fin.readlines()
        dcur = dict()
        while i < len(lines):
            line = lines[i].strip()
            if i % 6 == 0:  # stuid
                effective_keys.add("uid")
                tmps = line.split(",")
                if "(" in tmps[0]:
                    stuid, seq_len = tmps[0].replace('(', ''), int(tmps[2])
                else:
                    stuid, seq_len = tmps[0], int(tmps[1])
                if seq_len < min_seq_len:  # 删除长度小于min_seq_len的序列
                    i += 6
                    dcur = dict()
                    delstu += 1
                    delnum += seq_len
                    continue
                dcur["uid"] = stuid
                goodnum += seq_len
            elif i % 6 == 1:  # question ids
                qs = []
                if line.find("NA") == -1:
                    effective_keys.add("questions")
                    qs = line.split(",")
                dcur["questions"] = qs
            elif i % 6 == 2:  # concept ids
                cs = []
                if line.find("NA") == -1:
                    effective_keys.add("concepts")
                    cs = line.split(",")
                dcur["concepts"] = cs
            elif i % 6 == 3:  # responses
                effective_keys.add("responses")
                rs = []
                if line.find("NA") == -1:
                    flag = True
                    for r in line.split(","):
                        try:
                            # 尝试将response转换为浮点数以支持小数值
                            r_value = float(r)
                            
                            # 只有在指定了response_set的情况下才检查值是否有效
                            if response_set is not None and r_value not in response_set:
                                print(f"警告：第{i}行的回答值 {r_value} 不在设定的有效值集合中")
                                # 注意：这里不中断处理，只是发出警告
                            
                            rs.append(r_value)
                        except ValueError:
                            print(f"错误：第{i}行的回答值 '{r}' 不是有效的数值")
                            flag = False
                            break
                    
                    if not flag:
                        i += 3
                        dcur = dict()
                        badr += 1
                        continue
                
                dcur["responses"] = rs
            elif i % 6 == 4:  # timestamps
                ts = []
                if line.find("NA") == -1:
                    effective_keys.add("timestamps")
                    ts = line.split(",")
                dcur["timestamps"] = ts
            elif i % 6 == 5:  # usets
                usets = []
                if line.find("NA") == -1:
                    effective_keys.add("usetimes")
                    usets = line.split(",")
                dcur["usetimes"] = usets

                for key in effective_keys:
                    dres.setdefault(key, [])
                    if key != "uid":
                        # 确保数值正确转换为字符串
                        if key == "responses":
                            dres[key].append(",".join([str(float(k)) for k in dcur[key]]))
                        else:
                            dres[key].append(",".join([str(k) for k in dcur[key]]))
                    else:
                        dres[key].append(dcur[key])
                dcur = dict()
            i += 1
    
    df = pd.DataFrame(dres)
    print(f"删除序列长度不足{min_seq_len}的学生数: {delstu}, 删除的交互数: {delnum}, 无效回答数: {badr}, 有效交互数: {goodnum}")
    return df, effective_keys

def build_item_matrix(df, save_path):
    """
    (问题-知识点矩阵)并保存为txt文件，使用id原始值
    
    Args:
        df: 包含问题和概念的数据框
        save_path: 保存路径
    """
    q_kc_dict = {}
    
    for _, row in df.iterrows():
        questions = row["questions"].split(",")
        concepts = row["concepts"].split(",")
        
        for q, c in zip(questions, concepts):
            if q == "NA" or c == "NA":
                continue
            
            if q not in q_kc_dict:
                q_kc_dict[q] = []  # 使用列表而不是集合，保持顺序
            
            # 处理多概念情况
            if "_" in c:
                concepts_list = c.split("_")
                for concept in concepts_list:
                    # 只添加不重复的概念
                    if concept not in q_kc_dict[q]:
                        q_kc_dict[q].append(concept)
            else:
                if c not in q_kc_dict[q]:
                    q_kc_dict[q].append(c)
    
    # 写入txt文件
    with open(save_path, "w", encoding="utf8") as f:
        for q, kcs in q_kc_dict.items():
            f.write(f"{q}:{','.join(kcs)}\n")
    
    print(f"问题-知识点对应关系已保存到 {save_path}, 包含 {len(q_kc_dict)} 个问题")
    return q_kc_dict

def id_mapping(df):
    """
    将原始ID映射为连续的索引值，并确保每个ID都被正确映射
    """
    id_keys = ["questions", "concepts", "uid"]
    dkeyid2idx = dict()
    
    # 处理所有ID类型
    for key in id_keys:
        if key not in df.columns:
            continue
            
        dkeyid2idx.setdefault(key, dict())
        
        if key == "concepts":
            # 特殊处理概念ID，包括拆分复合概念
            all_concept_ids = set()
            for _, row in df.iterrows():
                for c in row[key].split(","):
                    # 先添加原始概念ID（不再需要）
                    # all_concept_ids.add(c)
                    # 拆分复合概念ID
                    if "_" in c:
                        for sub_c in c.split("_"):
                            all_concept_ids.add(sub_c)
                    else:
                        all_concept_ids.add(c)
            
            # 为所有概念ID创建映射
            for c in sorted(all_concept_ids):
                if c not in dkeyid2idx[key]:
                    dkeyid2idx[key][c] = len(dkeyid2idx[key])
        else:
            # 处理其他ID类型
            for _, row in df.iterrows():
                if key == "uid":
                    # uid列是直接值而不是逗号分隔列表
                    id_val = row[key]
                    if id_val not in dkeyid2idx[key]:
                        dkeyid2idx[key][id_val] = len(dkeyid2idx[key])
                else:
                    # 处理逗号分隔的ID列表
                    for id_val in row[key].split(","):
                        if id_val not in dkeyid2idx[key]:
                            dkeyid2idx[key][id_val] = len(dkeyid2idx[key])
    
    return dkeyid2idx

def split_user_sequence(df, id_maps=None, train_ratio=0.7, val_ratio=0.1):
    """
    对每个学生的序列使用留出法train_ratio: val_ratio: 1-train_ratio-val_ratio 划分数据集
    处理多次作答题目，保留平均正确率
    仅在训练集中使用非0/1值数据
    """
    train_rows = []
    valid_rows = []
    test_rows = []
    print(f"数据划分比例大小: {train_ratio:.1f}:{val_ratio:.1f}:{(1-train_ratio-val_ratio):.1f}")

    for user_id, group in df.groupby("uid"):
        # 提取用户序列信息
        for _, row in group.iterrows():
            questions = row["questions"].split(",")
            responses = row["responses"].split(",")
            
            # 计算划分位置
            seq_len = len(questions)
            train_end = int(seq_len * train_ratio)
            valid_end = train_end + int(seq_len * val_ratio)
            
            for i in range(seq_len):
                q_id = questions[i]
                correct = float(responses[i])
                
                # 使用原始ID或映射后的ID
                if id_maps:
                    mapped_user_id = str(id_maps["uid"][user_id])
                    mapped_q_id = str(id_maps["questions"][q_id])
                    new_row = {
                        "user_id": mapped_user_id,
                        "question_id": mapped_q_id,
                        "correct": correct
                    }
                else:
                    new_row = {
                        "user_id": user_id,
                        "question_id": q_id,
                        "correct": correct
                    }
                
                # 检查label是否为0或1(mode=2/3用)
                is_binary = (correct == 0.0 or correct == 1.0)
                
                if i < train_end:
                    # 训练集包含所有数据，包括非0/1值
                    train_rows.append(new_row)
                elif i < valid_end:
                    # 验证集只包含0/1值的数据
                    if is_binary:
                        valid_rows.append(new_row)
                else:
                    # 测试集只包含0/1值的数据
                    if is_binary:
                        test_rows.append(new_row)
    
    train_df = pd.DataFrame(train_rows)
    valid_df = pd.DataFrame(valid_rows)
    test_df = pd.DataFrame(test_rows)
    
    print(f"训练集大小: {len(train_rows)}")
    print(f"验证集大小: {len(valid_rows)} (仅包含二分类标签)")
    print(f"测试集大小: {len(test_rows)} (仅包含二分类标签)")
    
    # 报告有多少非二分类数据点被排除在验证和测试集之外
    non_binary_train = sum(1 for row in train_rows if row["correct"] != 0.0 and row["correct"] != 1.0)
    print(f"训练集中非二分类数据点数量: {non_binary_train} ({non_binary_train/len(train_rows)*100:.2f}%)")
    
    return train_df, valid_df, test_df

def split_user_sequence_cv(df, id_maps=None, test_ratio=0.2, n_folds=5, random_seed=42):
    """
    对每个学生的序列进行交叉验证划分:
    1. 取后test_ratio比例的数据作为测试集（只保留二分类数据）
    2. 将剩余数据作为训练/验证集，并添加fold列指示交叉验证分组
    
    Args:
        df: 包含用户序列的数据框
        id_maps: ID映射字典
        test_ratio: 测试集比例
        n_folds: 交叉验证的折数
        
    Returns:
        DataFrame: 训练/验证数据框（带fold列）
        DataFrame: 测试集数据框
    """
    # 设置随机种子
    set_seed(random_seed)
    
    # 初始化数据存储
    train_valid_rows = []
    test_rows = []
    
    print(f"数据划分: 测试集{test_ratio:.1f}(取后部分), 其余为训练/验证集并添加{n_folds}折交叉验证分组")
    
    for user_id, group in df.groupby("uid"):
        # 提取用户的所有问题和回答
        user_questions = []
        user_responses = []
        
        for _, row in group.iterrows():
            questions = row["questions"].split(",")
            responses = row["responses"].split(",")
            
            user_questions.extend(questions)
            user_responses.extend(responses)
        
        # 计算测试集和训练集大小
        total_len = len(user_questions)
        test_size = int(total_len * test_ratio)
        train_size = total_len - test_size
        
        # 取后20%作为测试集
        for i in range(train_size, total_len):
            q_id = user_questions[i]
            correct = float(user_responses[i])
            
            # 测试集只保留二分类数据
            if correct != 0.0 and correct != 1.0:
                continue
            
            # 创建新行
            if id_maps:
                mapped_user_id = str(id_maps["uid"][user_id])
                mapped_q_id = str(id_maps["questions"][q_id])
                new_row = {
                    "user_id": mapped_user_id,
                    "question_id": mapped_q_id,
                    "correct": correct,
                    "fold": -1
                }
            else:
                new_row = {
                    "user_id": user_id,
                    "question_id": q_id,
                    "correct": correct,
                    "fold": -1
                }
            
            test_rows.append(new_row)
        
        # 前80%用于训练/验证
        if train_size == 0:
            continue
        
        # 计算每个子集的大小
        subset_size = train_size // n_folds
        remainder = train_size % n_folds
        
        # 计算每个fold的范围
        fold_ranges = []
        start = 0
        for fold in range(n_folds):
            curr_size = subset_size + (1 if fold < remainder else 0)
            fold_ranges.append((start, start + curr_size))
            start += curr_size
        
        # 分配数据到训练/验证集并标记fold
        for i in range(train_size):
            q_id = user_questions[i]
            correct = float(user_responses[i])
            
            # 创建新行
            if id_maps:
                mapped_user_id = str(id_maps["uid"][user_id])
                mapped_q_id = str(id_maps["questions"][q_id])
                new_row = {
                    "user_id": mapped_user_id,
                    "question_id": mapped_q_id,
                    "correct": correct
                }
            else:
                new_row = {
                    "user_id": user_id,
                    "question_id": q_id,
                    "correct": correct
                }
            
            # 找出该记录属于哪个fold
            current_fold = -1
            for fold, (start, end) in enumerate(fold_ranges):
                if start <= i < end:
                    current_fold = fold
                    break
            
            # 添加fold列
            new_row["fold"] = current_fold
            train_valid_rows.append(new_row)
    
    # 转换为DataFrame
    train_valid_df = pd.DataFrame(train_valid_rows)
    test_df = pd.DataFrame(test_rows)
    
    # 输出统计信息
    print(f"测试集大小: {len(test_rows)} (仅包含二分类标签)")
    print(f"训练/验证集大小: {len(train_valid_rows)}")
    
    # 计算每个fold的数据量
    for fold in range(n_folds):
        fold_count = len(train_valid_df[train_valid_df["fold"] == fold])
        print(f"Fold {fold}: {fold_count} 条记录")
    
    return train_valid_df, test_df

def create_q_matrix_file(df, id_maps, save_path):
    """
    创建q_matrix.csv文件，使用正确的引号格式表示概念列表
    直接写入CSV以避免pandas的引号转义行为
    """
    # 构建问题-概念映射
    q_kc_dict = {}
    
    for _, row in df.iterrows():
        questions = row["questions"].split(",")
        concepts = row["concepts"].split(",")
        
        for q, c in zip(questions, concepts):
            if q not in q_kc_dict:
                q_kc_dict[q] = set()
            
            # 处理多概念情况
            if "_" in c:
                sub_concepts = c.split("_")
                for sub_c in sub_concepts:
                    q_kc_dict[q].add(sub_c)
            else:
                q_kc_dict[q].add(c)
    
    # 直接写入CSV文件
    with open(save_path, 'w', newline='') as f:
        f.write("question_id,concept_ids\n")  # 写入标题行
        
        # 处理每个问题-概念对
        for q_orig, kcs in q_kc_dict.items():
            if q_orig not in id_maps["questions"]:
                print(f"警告：问题ID {q_orig} 不在映射中，跳过")
                continue
                
            # 映射问题ID
            q_idx = str(id_maps["questions"][q_orig])
            
            # 映射概念ID
            mapped_kcs = []
            for kc in kcs:
                if kc in id_maps["concepts"]:
                    mapped_kcs.append(str(id_maps["concepts"][kc]))
                else:
                    print(f"警告：概念ID {kc} 不在映射中，跳过")
            
            if not mapped_kcs:
                print(f"警告：问题ID {q_orig} 没有有效的概念ID，使用默认概念ID 0")
                f.write(f"{q_idx},[0]\n")
                continue
            
            # 使用方括号格式表示概念列表
            if len(mapped_kcs) > 1:
                # 多个概念使用方括号和逗号，只用一对双引号
                kc_str = f"[{', '.join(mapped_kcs)}]"
                f.write(f'{q_idx},"{kc_str}"\n')
            else:
                # 单个概念也使用方括号，不需要引号
                f.write(f"{q_idx},[{mapped_kcs[0]}]\n")
    
    print(f"Q-matrix文件已保存到 {save_path}")
    
    return pd.read_csv(save_path)


def calculate_statistics_cv(train_valid_df, test_df, item_df, n_folds):
    """
    计算交叉验证数据集的统计信息
    
    Args:
        train_valid_df: 训练/验证数据框（带fold列）
        test_df: 测试集数据框
        item_df: 问题-概念映射数据框
        n_folds: 交叉验证折数
        
    Returns:
        dict: 统计信息字典
    """
    # 初始化统计信息字典
    stats = {
        "users": {"test": test_df["user_id"].nunique()},
        "questions": {"test": test_df["question_id"].nunique()},
        "interactions": {"test": test_df.shape[0]},
        "folds": {}
    }
    
    # 计算总体统计信息
    stats["users"]["train_valid"] = train_valid_df["user_id"].nunique()
    stats["questions"]["train_valid"] = train_valid_df["question_id"].nunique()
    stats["interactions"]["train_valid"] = train_valid_df.shape[0]
    
    # 计算每个fold的统计信息
    for fold in range(n_folds):
        fold_df = train_valid_df[train_valid_df["fold"] == fold]
        other_folds_df = train_valid_df[train_valid_df["fold"] != fold]
        
        stats["folds"][fold] = {
            "validation": {
                "users": fold_df["user_id"].nunique(),
                "questions": fold_df["question_id"].nunique(),
                "interactions": fold_df.shape[0]
            },
            "training": {
                "users": other_folds_df["user_id"].nunique(),
                "questions": other_folds_df["question_id"].nunique(),
                "interactions": other_folds_df.shape[0]
            }
        }
    
    # 计算总的用户、问题和交互数
    stats["users"]["total"] = len(set(test_df["user_id"].tolist() + train_valid_df["user_id"].tolist()))
    stats["questions"]["total"] = len(set(test_df["question_id"].tolist() + train_valid_df["question_id"].tolist()))
    stats["interactions"]["total"] = test_df.shape[0] + train_valid_df.shape[0]
    
    # 计算唯一概念数量
    all_concepts = set()
    for concept_str in item_df["concept_ids"]:
        # 去除可能的引号和方括号，提取纯数字
        cleaned = concept_str.replace('"', '').replace('[', '').replace(']', '')
        for c in cleaned.split(','):
            c = c.strip()
            if c:  # 确保不是空字符串
                all_concepts.add(c)
    
    stats["concepts"] = {"total": len(all_concepts)}
    
    # 打印统计信息
    print("\n===== 数据集统计 =====")
    print(f"用户总数: {stats['users']['total']}")
    print(f"问题总数: {stats['questions']['total']}")
    print(f"交互总数: {stats['interactions']['total']}")
    print(f"概念总数: {stats['concepts']['total']}")
    
    print(f"\n训练/验证集: 用户数 {stats['users']['train_valid']}, "
          f"问题数 {stats['questions']['train_valid']}, "
          f"交互数 {stats['interactions']['train_valid']}")
    print(f"测试集: 用户数 {stats['users']['test']}, "
          f"问题数 {stats['questions']['test']}, "
          f"交互数 {stats['interactions']['test']}")
    
    print("\n各折统计:")
    for fold in range(n_folds):
        print(f"Fold {fold}:")
        print(f"  验证集: 用户数 {stats['folds'][fold]['validation']['users']}, "
              f"问题数 {stats['folds'][fold]['validation']['questions']}, "
              f"交互数 {stats['folds'][fold]['validation']['interactions']}")
        print(f"  训练集: 用户数 {stats['folds'][fold]['training']['users']}, "
              f"问题数 {stats['folds'][fold]['training']['questions']}, "
              f"交互数 {stats['folds'][fold]['training']['interactions']}")
    
    # 计算平均正确率
    test_acc = test_df["correct"].astype(float).mean() * 100
    train_valid_acc = train_valid_df["correct"].astype(float).mean() * 100
    
    print(f"\n正确率: 训练/验证集 {train_valid_acc:.2f}%, 测试集 {test_acc:.2f}%")
    
    return stats


def write_config_cv(config_path, dataset_name, stats, id_maps, data_path, n_folds=5, split_mode=1, time_info=0, min_seq_len=15):
    """
    将交叉验证数据集的配置信息写入配置文件
    
    Args:
        config_path: 配置文件路径
        dataset_name: 数据集名称
        stats: 统计信息
        id_maps: ID映射信息
        data_path: 数据保存路径
        n_folds: 交叉验证折数
        split_mode: 数据集划分模式
    """
    folds = list(range(0, n_folds))
    config = {
        "data_path": data_path,
        "num_users": stats["users"]["total"],
        "num_questions": stats["questions"]["total"],
        "num_concepts": stats["concepts"]["total"],
        "num_interactions": stats["interactions"]["total"],
        "train_valid_file": "train_valid.csv",
        "test_file": "test.csv",
        "q_matrix_file": "q_matrix.csv",
        "id_mapping_file": "id_mapping.json",
        "que_kc_file": "que_kc_lookup.txt",
        "min_seq_len": min_seq_len,
        "split_mode": split_mode,
        "time_info": time_info,
        "folds": folds
    }
    
    # 读取现有配置或创建新的
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            content = f.read().strip()
            if content:
                all_configs = json.loads(content)
            else:
                all_configs = {}
    else:
        all_configs = {}
    
    # 更新配置
    all_configs[dataset_name] = config
    
    # 写入配置文件
    with open(config_path, "w") as f:
        json.dump(all_configs, f, indent=4)
    
    print(f"配置信息已保存到 {config_path}")

def main(dname, fname, dataset_name, config_path, min_seq_len=15, split_mode=1, time_info=0, test_ratio=0.2, n_folds=5, random_seed=42):
    """
    处理数据集的主函数
    """
    # 创建目录
    os.makedirs(dname, exist_ok=True)
    
    # 1. 读取原始数据，删除短序列
    df, effective_keys = read_data(fname, min_seq_len)
    
    # 检查必要的字段
    if "questions" not in effective_keys or "concepts" not in effective_keys or "responses" not in effective_keys:
        print("错误: 数据缺少必要的字段(questions, concepts, responses)")
        return
    
    # 2. 构建Q矩阵-映射前id值
    q_matrix_path = os.path.join(dname, "que_kc_lookup.txt")
    q_kc_dict = build_item_matrix(df, q_matrix_path)
    
    # 3. 创建ID映射字典
    id_maps = id_mapping(df)
    
    # 保存ID映射
    id_map_path = os.path.join(dname, "id_mapping.json")
    with open(id_map_path, "w") as f:
        json.dump(id_maps, f, indent=4)
    print(f"ID映射已保存到 {id_map_path}")
    
    # 4. 数据集划分 - 使用映射后的ID
    train_valid_df, test_df = split_user_sequence_cv(df, id_maps, test_ratio, n_folds, random_seed)
    
    # 5. 保存数据集
    train_valid_df.to_csv(os.path.join(dname, "train_valid.csv"), index=False)
    test_df.to_csv(os.path.join(dname, "test.csv"), index=False)
    
    # 6. 创建Q矩阵-映射后id值
    item_path = os.path.join(dname, "q_matrix.csv")
    item_df = create_q_matrix_file(df, id_maps, item_path)
    
    # 7. 计算统计信息
    stats = calculate_statistics_cv(train_valid_df, test_df, item_df, n_folds)
    
    # 8. 写入配置文件
    write_config_cv(config_path, dataset_name, stats, id_maps, dname, n_folds, split_mode, time_info, min_seq_len)
    
    
    print(f"\n数据处理完成! 数据集 {dataset_name} 已保存到 {dname}")

# 主函数调用示例
if __name__ == "__main__":
   
    main(data_dir, input_file, dataset_name, config_file, min_seq_len, split_mode, test_ratio, n_folds, random_seed)