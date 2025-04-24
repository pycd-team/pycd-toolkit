import os, sys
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
    
    return dname, writef