import os
import sys
import pandas as pd
import numpy as np
import json
import copy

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

def build_q_matrix(df, save_path):
    """
    构建Q矩阵(问题-知识点矩阵)并保存为txt文件，保持概念的原始顺序
    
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
    
    print(f"Q矩阵已保存到 {save_path}, 包含 {len(q_kc_dict)} 个问题")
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

def split_user_sequence(df, id_maps=None):
    """
    对每个学生的序列使用留出法7：1：2划分数据集
    处理多次作答题目，保留平均正确率
    仅在训练集中使用非0/1值数据
    """
    train_rows = []
    valid_rows = []
    test_rows = []
    
    for user_id, group in df.groupby("uid"):
        # 提取用户序列信息
        for _, row in group.iterrows():
            questions = row["questions"].split(",")
            responses = row["responses"].split(",")
            
            # 计算划分位置
            seq_len = len(questions)
            train_end = int(seq_len * 0.7)
            valid_end = train_end + int(seq_len * 0.1)
            
            # 创建三个子序列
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
                
                # 检查正确率是否为0或1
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

def create_item_file(df, id_maps, save_path):
    """
    创建item.csv文件，使用正确的引号格式表示概念列表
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
        f.write("item_id,concept_ids\n")  # 写入标题行
        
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
    
    print(f"Item文件已保存到 {save_path}")
    
    # 返回一个虚拟的DataFrame以保持API兼容性
    return pd.read_csv(save_path)

def calculate_statistics(train_df, valid_df, test_df, item_df):
    """
    计算并输出数据集统计信息
    """
    stats = {
        "users": {
            "train": train_df["user_id"].nunique(),
            "valid": valid_df["user_id"].nunique(),
            "test": test_df["user_id"].nunique(),
            "total": pd.concat([train_df, valid_df, test_df])["user_id"].nunique()
        },
        "questions": {
            "train": train_df["question_id"].nunique(),
            "valid": valid_df["question_id"].nunique(),
            "test": test_df["question_id"].nunique(),
            "total": item_df["item_id"].nunique()
        },
        "interactions": {
            "train": train_df.shape[0],
            "valid": valid_df.shape[0],
            "test": test_df.shape[0],
            "total": train_df.shape[0] + valid_df.shape[0] + test_df.shape[0]
        }
    }
    
    # 正确计算唯一概念数量
    all_concepts = set()
    for concept_str in item_df["concept_ids"]:
        # 去除可能的引号和方括号，提取纯数字
        cleaned = concept_str.replace('"', '').replace('[', '').replace(']', '')
        for c in cleaned.split(','):
            c = c.strip()
            if c:  # 确保不是空字符串
                all_concepts.add(c)
    
    stats["concepts"] = {
        "total": len(all_concepts)
    }
    
    print("\n===== 数据集统计 =====")
    print(f"用户数: 训练集 {stats['users']['train']}, 验证集 {stats['users']['valid']}, 测试集 {stats['users']['test']}, 总计 {stats['users']['total']}")
    print(f"问题数: 训练集 {stats['questions']['train']}, 验证集 {stats['questions']['valid']}, 测试集 {stats['questions']['test']}, 总计 {stats['questions']['total']}")
    print(f"交互数: 训练集 {stats['interactions']['train']}, 验证集 {stats['interactions']['valid']}, 测试集 {stats['interactions']['test']}, 总计 {stats['interactions']['total']}")
    print(f"概念数: {stats['concepts']['total']}")
    
    # 计算平均正确率
    train_acc = train_df["correct"].astype(float).mean() * 100
    valid_acc = valid_df["correct"].astype(float).mean() * 100
    test_acc = test_df["correct"].astype(float).mean() * 100
    
    print(f"正确率: 训练集 {train_acc:.2f}%, 验证集 {valid_acc:.2f}%, 测试集 {test_acc:.2f}%")
    
    return stats

def write_config(config_path, dataset_name, stats, id_maps, data_path, split_mode=1):
    """
    将数据集配置信息写入配置文件
    
    Args:
        config_path: 配置文件路径
        dataset_name: 数据集名称
        stats: 统计信息
        id_maps: ID映射信息
        data_path: 数据保存路径
        split_mode: 数据集划分模式
    """
    config = {
        "dataset_name": dataset_name,
        "data_path": data_path,
        "num_users": stats["users"]["total"],
        "num_questions": stats["questions"]["total"],
        "num_concepts": stats["concepts"]["total"],
        "num_interactions": stats["interactions"]["total"],
        "train_file": "train.csv",
        "valid_file": "valid.csv",
        "test_file": "test.csv",
        "item_file": "item.csv",
        "id_mapping_file": "id_mapping.json",
        "q_matrix_file": "q_matrix.txt",
        "split_mode": split_mode 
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

def main(dname, fname, dataset_name, config_path, min_seq_len=3, split_mode=1):
    """
    处理数据集的主函数，修正数据处理流程
    """
    # 创建目录
    os.makedirs(dname, exist_ok=True)
    
    # 1. 读取原始数据，删除短序列
    df, effective_keys = read_data(fname, min_seq_len)
    
    # 检查必要的字段
    if "questions" not in effective_keys or "concepts" not in effective_keys or "responses" not in effective_keys:
        print("错误: 数据缺少必要的字段(questions, concepts, responses)")
        return
    
    # 2. 构建Q矩阵
    q_matrix_path = os.path.join(dname, "q_matrix.txt")
    q_kc_dict = build_q_matrix(df, q_matrix_path)
    
    # 3. 创建ID映射字典
    id_maps = id_mapping(df)
    
    # 保存ID映射
    id_map_path = os.path.join(dname, "id_mapping.json")
    with open(id_map_path, "w") as f:
        json.dump(id_maps, f, indent=4)
    print(f"ID映射已保存到 {id_map_path}")
    
    # 4. 数据集划分 - 使用映射后的ID
    train_df, valid_df, test_df = split_user_sequence(df, id_maps)
    
    # 5. 保存数据集
    train_df.to_csv(os.path.join(dname, "train.csv"), index=False)
    valid_df.to_csv(os.path.join(dname, "valid.csv"), index=False)
    test_df.to_csv(os.path.join(dname, "test.csv"), index=False)
    
    # 6. 创建item文件 - 使用正确格式的多概念表示
    item_path = os.path.join(dname, "item.csv")
    item_df = create_item_file(df, id_maps, item_path)
    
    # 7. 计算统计信息
    stats = calculate_statistics(train_df, valid_df, test_df, item_df)
    
    # 8. 写入配置文件
    write_config(config_path, dataset_name, stats, id_maps, dname, split_mode)
    
    print(f"\n数据处理完成! 数据集 {dataset_name} 已保存到 {dname}")

# 主函数调用示例
if __name__ == "__main__":
    # 在Jupyter中测试时使用的参数设置
    # # 将这些替换为你想要的值
    # data_dir = './gen/processed_data'  
    # input_file = './data.txt'  
    # dataset_name = 'assist2009'  
    # config_file = './gen/data_config.json'  
    # min_seq_len = 10

    # 直接调用函数
    main(data_dir, input_file, dataset_name, config_file, min_seq_len, split_mode)
    # 可以通过命令行参数设置
    # import argparse
    # parser = argparse.ArgumentParser(description='处理教育数据集')
    # parser.add_argument('--data_dir', type=str, required=True, help='数据保存目录')
    # parser.add_argument('--input_file', type=str, required=True, help='输入文件路径')
    # parser.add_argument('--dataset_name', type=str, required=True, help='数据集名称')
    # parser.add_argument('--config_file', type=str, required=True, help='配置文件路径')
    # parser.add_argument('--min_seq_len', type=int, default=3, help='最小序列长度')
    
    # args = parser.parse_args()
    
    # process_dataset(args.data_dir, args.input_file, args.dataset_name, args.config_file, args.min_seq_len)