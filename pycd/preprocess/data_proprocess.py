import os, sys, json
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

def load_q2c_py(fname):
    dq2c = dict()
    with open(fname, "r") as fin:
        obj = json.load(fin)
        for qid in obj:
            cur = obj[qid]
            content = cur["content"]
            concept_routes = cur["concept_routes"]
            analysis = cur["analysis"]
            cs = []
            for route in concept_routes:
                tailc = route.split("----")[-1]
                if tailc not in cs:
                    cs.append(tailc)
            dq2c[qid] = "_".join(cs)
    return dq2c


def process_raw_data(dataset_name, dname2paths, split_mode=1, time_info=0, test_ratio=0.2, min_seq_len=15):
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

    # 根据不同的数据集调用不同的处理函数
    # 处理 math1 和 math2 特殊情况
    if dataset_name in ["math1", "math2"] and split_mode != 1:
        raise ValueError(f"不支持的处理模式,所有学生对问题回答记录只有1次: {split_mode}")
        
    # 根据不同的数据集调用不同的处理函数
    if dataset_name == "assist2009":
        from .assist2009_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode)  # 传入split_mode作为参数
        
    elif dataset_name == "math1":
        from .math1_preprocess import read_data_from_txt
        read_data_from_txt(readf, writef)
        
    elif dataset_name == "math2":
        from .math2_preprocess import read_data_from_txt
        read_data_from_txt(readf, writef)
    
    elif dataset_name == "frcsub":
        from .frcsub_preprocess import read_data_from_txt
        read_data_from_txt(readf, writef)

    elif dataset_name == "assist2012":
        from .assist2012_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info)  

    elif dataset_name == "assist2017":
        from .assist2017_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, test_ratio, min_seq_len) 
    
    elif dataset_name == "junyi":
        dq2c = load_q2c(readf.replace("junyi_ProblemLog_original.csv","junyi_Exercise_table.csv"))
        from .junyi_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, dq2c, test_ratio, min_seq_len)  

    elif dataset_name == "ednet":
        from .ednet_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, test_ratio, min_seq_len) 
    
    elif dataset_name == "nips_task34":
        metap = os.path.join(dname, "metadata")
        from .nipd_task34_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, metap, "task_3_4", test_ratio, min_seq_len)
    
    elif dataset_name == "slp_math":
        from .slp_math_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info) 

    elif dataset_name == "peiyou":
        fname = readf.split("/")[-1]
        dq2c = load_q2c_py(readf.replace(fname,"questions.json"))
        from .peiyou_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, test_ratio, min_seq_len, dq2c) 
    
    elif dataset_name == "jiuzhang":
        from .jiuzhang_preprocess import read_data_from_csv
        read_data_from_csv(readf, writef, split_mode, time_info, test_ratio, min_seq_len) 
    
    else:
        raise ValueError(f"未知的数据集: {dataset_name}")

    return dname, writef