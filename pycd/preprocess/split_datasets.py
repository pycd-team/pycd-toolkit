import os
import sys
import pandas as pd
import numpy as np
import json
import copy
from .utils import sta_infos, set_seed

def read_data(fname, min_seq_len=3, response_set=None, keep_all_sequences=True):
    """
    读取原始数据，可选是否删除长度小于min_seq_len的用户序列
    支持各种类型的response值和测试集标记
    
    Args:
        fname: 数据文件路径
        min_seq_len: 最小序列长度
        response_set: 有效的回答值集合，如果为None则接受任何数值
        keep_all_sequences: 是否保留所有序列，包括短序列
        
    Returns:
        DataFrame: 处理后的数据框
        set: 有效字段集合
    """
    effective_keys = set()
    dres = dict()
    delstu, delnum, badr = 0, 0, 0
    goodnum = 0
    short_seqs = []  # 记录短序列信息
    
    with open(fname, "r", encoding="utf8") as fin:
        i = 0
        lines = fin.readlines()
        dcur = dict()
        while i < len(lines):
            line = lines[i].strip()
            if i % 7 == 0:  # stuid - 注意: 现在一个用户有7行数据！
                effective_keys.add("uid")
                tmps = line.split(",")
                if "(" in tmps[0]:
                    stuid, seq_len = tmps[0].replace('(', ''), int(tmps[2])
                else:
                    stuid, seq_len = tmps[0], int(tmps[1])
                
                # 检查序列长度
                if seq_len < min_seq_len:
                    if not keep_all_sequences:
                        # 原有逻辑：跳过短序列
                        i += 7
                        dcur = dict()
                        delstu += 1
                        delnum += seq_len
                        continue
                    else:
                        # 记录短序列，但不跳过
                        short_seqs.append({"uid": stuid, "length": seq_len})
                
                dcur["uid"] = stuid
                goodnum += seq_len
            elif i % 7 == 1:  # question ids
                qs = []
                if line.find("NA") == -1:
                    effective_keys.add("questions")
                    qs = line.split(",")
                dcur["questions"] = qs
            elif i % 7 == 2:  # concept ids
                cs = []
                if line.find("NA") == -1:
                    effective_keys.add("concepts")
                    cs = line.split(",")
                dcur["concepts"] = cs
            elif i % 7 == 3:  # responses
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
                        i += 4  # 跳到下一个用户
                        dcur = dict()
                        badr += 1
                        continue
                
                dcur["responses"] = rs
            elif i % 7 == 4:  # timestamps
                ts = []
                if line.find("NA") == -1:
                    effective_keys.add("timestamps")
                    ts = line.split(",")
                dcur["timestamps"] = ts
            elif i % 7 == 5:  # usets
                usets = []
                if line.find("NA") == -1:
                    effective_keys.add("usetimes")
                    usets = line.split(",")
                dcur["usetimes"] = usets
            elif i % 7 == 6:  # is_test标记 - 新增的测试集标记行
                effective_keys.add("is_test")
                is_test = []
                if line.find("NA") == -1:
                    is_test = line.split(",")
                dcur["is_test"] = is_test

                # 在处理完一个用户的所有7行数据后，将数据添加到结果中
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
    
    # 输出统计信息
    if keep_all_sequences and short_seqs:
        print(f"保留了 {len(short_seqs)} 个长度小于 {min_seq_len} 的短序列，最短长度为 {min([s['length'] for s in short_seqs])}")
    else:
        print(f"删除序列长度不足{min_seq_len}的学生数: {delstu}, 删除的交互数: {delnum}")
    
    print(f"无效回答数: {badr}, 有效交互数: {goodnum}")
    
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

def split_user_sequence_cv(df, id_maps=None, n_folds=5, random_seed=42):
    """
    对学生序列进行交叉验证划分:
    1. 使用已有的测试集标记(is_test)来划分测试集
    2. 对非测试集数据基于回答正确率进行分层交叉验证划分
    
    Args:
        df: 包含用户序列和测试集标记的数据框
        id_maps: ID映射字典
        n_folds: 交叉验证的折数
        random_seed: 随机种子
        
    Returns:
        DataFrame: 训练/验证数据框（带fold列）
        DataFrame: 测试集数据框
    """
    # 设置随机种子
    set_seed(random_seed)
    
    # 初始化数据结构
    train_valid_rows = []
    test_rows = []
    
    print(f"数据划分: 使用已有测试集标记，为非测试数据添加{n_folds}折基于正确率的分层交叉验证")
    
    # 检查是否有测试集标记列
    if "is_test" not in df.columns:
        print("警告: 数据中没有测试集标记列，将所有数据作为训练集")
    
    # 处理每个用户的序列数据
    for _, row in df.iterrows():
        user_id = row["uid"]
        questions = row["questions"].split(",")
        responses = row["responses"].split(",")
        
        # 获取测试集标记
        is_test_flags = []
        if "is_test" in df.columns and not pd.isna(row["is_test"]):
            is_test_flags = [int(t) for t in row["is_test"].split(",")]
        
        # 确保测试集标记与问题数量匹配
        if len(is_test_flags) != len(questions):
            print(f"警告: 用户 {user_id} 的测试集标记长度 ({len(is_test_flags)}) 与问题数量 ({len(questions)}) 不匹配")
            # 填充或截断测试集标记
            is_test_flags = is_test_flags[:len(questions)] if len(is_test_flags) > len(questions) else is_test_flags + [0] * (len(questions) - len(is_test_flags))
        
        # 处理每个问题
        for i in range(len(questions)):
            q_id = questions[i]
            correct = float(responses[i])
            
            # 确定是否为测试集
            is_test = (i < len(is_test_flags) and is_test_flags[i] == 1)
            
            # 创建数据行（使用ID映射或原始ID）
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
            
            # 根据测试集标记分配
            if is_test:
                # 对于测试集数据，标记fold为-1
                new_row["fold"] = -1
                test_rows.append(new_row)
            else:
                # 先不分配fold，只添加到训练/验证集
                train_valid_rows.append(new_row)
    
    # 基于正确率对非测试集数据进行分层
    if train_valid_rows:
        # 将训练/验证数据按正确率分组
        correct_records = [row for row in train_valid_rows if row["correct"] == 1.0]
        incorrect_records = [row for row in train_valid_rows if row["correct"] == 0.0]
        
        # 设置随机种子确保可重现性
        np.random.seed(random_seed)
        
        # 随机打乱两组数据
        np.random.shuffle(correct_records)
        np.random.shuffle(incorrect_records)
        
        # 计算每个fold应包含的记录数（向上取整以确保所有数据都被分配）
        n_correct_per_fold = (len(correct_records) + n_folds - 1) // n_folds
        n_incorrect_per_fold = (len(incorrect_records) + n_folds - 1) // n_folds
        
        # 分配fold
        for i, record in enumerate(correct_records):
            fold = min(i // n_correct_per_fold, n_folds - 1)
            record["fold"] = fold
        
        for i, record in enumerate(incorrect_records):
            fold = min(i // n_incorrect_per_fold, n_folds - 1)
            record["fold"] = fold
        
        # 合并分层后的记录
        train_valid_rows = correct_records + incorrect_records
    
    # 转换为DataFrame
    train_valid_df = pd.DataFrame(train_valid_rows)
    test_df = pd.DataFrame(test_rows)
    
    # 计算统计信息
    test_count = len(test_df)
    train_valid_count = len(train_valid_df)
    
    print(f"测试集大小: {test_count} 条记录")
    print(f"训练/验证集大小: {train_valid_count} 条记录")
    
    # 计算正确率统计
    if not test_df.empty:
        test_acc = test_df["correct"].mean()
        print(f"测试集正确率: {test_acc:.4f}")
    
    if not train_valid_df.empty:
        train_valid_acc = train_valid_df["correct"].mean()
        print(f"训练/验证集正确率: {train_valid_acc:.4f}")
        
        # 打印每个fold的统计信息
        for fold in range(n_folds):
            fold_data = train_valid_df[train_valid_df["fold"] == fold]
            fold_count = len(fold_data)
            if fold_count > 0:
                fold_acc = fold_data["correct"].mean()
                print(f"Fold {fold}: {fold_count} 条记录, 正确率: {fold_acc:.4f}")
            else:
                print(f"Fold {fold}: 0 条记录")
    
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
    train_valid_df, test_df = split_user_sequence_cv(df, id_maps, n_folds, random_seed)
    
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