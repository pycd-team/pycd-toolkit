import os, sys
import pandas as pd

def load_q2c(qname):
    df = pd.read_csv(qname, encoding = "utf-8",low_memory=False).dropna(subset=["name", "topic"])
    dq2c = dict()
    for name, topic in zip(df["name"], df["topic"]):
        if name not in dq2c:
            dq2c[name] = topic
        else:
            print(f"already has topic in dict: {name}: {topic}, {dq2c[name]}")
    print(f"dq2c: {len(dq2c)}")
    return dq2c

def process_raw_data(dataset_name, dname2paths, split_mode=1, time_info=0):
    """
    根据数据集名称处理原始数据
    
    Args:
        dataset_name: 数据集名称
        dname2paths: 数据集路径字典
        split_mode: 处理策略模式 (1, 2, 3)
        
    Returns:
        tuple: (数据目录, 中间TXT文件路径)
    """
    print(f"开始处理数据集: {dataset_name}")
    
    if dataset_name not in dname2paths:
        raise ValueError(f"未知的数据集: {dataset_name}")
        
    readf = dname2paths[dataset_name]
    dname = "/".join(readf.split("/")[0:-1])
    writef = os.path.join(dname, "data.txt")
    print(f"数据集路径: {readf}")
    print(f"数据集目录: {dname}")
    print(f"中间TXT文件路径: {writef}")
    # import sys
    # sys.exit()
    # 根据不同的数据集调用不同的处理函数
    if dataset_name == "assist2009":
        if split_mode == 1:
            from .assist2009_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, writef) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .assist2009_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, writef) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .assist2009_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, writef) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")
    
    elif dataset_name == "math1":
        if split_mode == 1:
            from .math1_preprocess import read_data_from_txt_mode
            read_data_from_txt_mode(readf, writef) 
        else:
            raise ValueError(f"不支持的处理模式,所有学生对问题回答记录只有1次: {split_mode}")
    
    elif dataset_name == "math2":
        if split_mode == 1:
            from .math2_preprocess import read_data_from_txt_mode
            read_data_from_txt_mode(readf, writef) 
        else:
            raise ValueError(f"不支持的处理模式,所有学生对问题回答记录只有1次: {split_mode}")

    elif dataset_name == "assist2012":
        if split_mode == 1:
            from .assist2012_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .assist2012_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .assist2012_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, writef, time_info) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")

    elif dataset_name == "assist2017":
        if split_mode == 1:
            from .assist2017_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .assist2017_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .assist2017_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, writef, time_info) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")
    
    elif dataset_name == "junyi":
        dq2c = load_q2c(readf.replace("junyi_ProblemLog_original.csv","junyi_Exercise_table.csv"))
        if split_mode == 1:
            from .junyi_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, writef, dq2c, time_info) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .junyi_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, writef, dq2c, time_info) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .junyi_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, writef, dq2c, time_info) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")

    elif dataset_name == "ednet":
        if split_mode == 1:
            from .ednet_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .ednet_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .ednet_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, writef, time_info) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")
    
    elif dataset_name == "nips_task34":
        metap = os.path.join(dname, "metadata")
        if split_mode == 1:
            from .nipd_task34_preprocess import read_data_from_csv_mode_1
            read_data_from_csv_mode_1(readf, metap, "task_3_4", writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 2:
            from .nipd_task34_preprocess import read_data_from_csv_mode_2
            read_data_from_csv_mode_2(readf, metap, "task_3_4", writef, time_info) # 数据集地址，data文件地址
        elif split_mode == 3:
            from .nipd_task34_preprocess import read_data_from_csv_mode_3
            read_data_from_csv_mode_3(readf, metap, "task_3_4", writef, time_info) # 数据集地址，data文件地址
        else:
            raise ValueError(f"不支持的处理模式: {split_mode}")

    return dname, writef