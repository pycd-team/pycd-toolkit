import os, sys
import argparse

from pycd.preprocess import data_proprocess, process_raw_data

from pycd.preprocess.split_datasets import main as split_dataset

# 数据集路径配置
dname2paths = {
    "assist2009": "../data/assist2009/skill_builder_data_corrected_collapsed.csv",
    "math1": "../data/math1/math1.txt",
    "math2": "../data/math2/math2.txt", 
    "frcsub": "../data/frcsub/frcsub.txt", 
    "junyi": "../data/junyi/junyi_ProblemLog_original.csv", 
    "assist2012": "../data/assist2012/2012-2013-data-with-predictions-4-final.csv", 
    "assist2017": "../data/assist2017/anonymized_full_release_competition_dataset.csv", 
    "ednet": "../data/ednet/",
    "nips_task34": "../data/nips_task34/train_task_3_4.csv",
    "slp_math": "../data/slp_math/term-mat.csv",
    "jiuzhang": "../data/jiuzhang/practice_record_dump_0~2025.02.25_clean_add_info.csv"
}

# 配置文件路径
configf = "../configs/data_config.json"

if __name__ == "__main__":

    # 命令行参数设置
    
    parser = argparse.ArgumentParser(description='教育数据处理工具 - 从原始CSV到标准数据集')
    # parser.add_argument('--input_csv', type=str, help='输入的原始CSV文件路径')
    # parser.add_argument('--input_txt', type=str, help='输入的中间TXT文件路径（如果已有，可跳过CSV处理阶段）')
    # parser.add_argument('--output_dir', type=str, required=True, help='输出目录，存放处理后的数据文件')
    parser.add_argument('--dataset_name', type=str, required=True, help='数据集名称')
    parser.add_argument('--min_seq_len', type=int, default=15, help='最小序列长度 (默认为15)')
    parser.add_argument('--split_mode', type=int,  default=1, help='题目多次回答处理策略,1保留第1次交互,2取学生在题目上多次的平均acc,3平均acc+所有学生在该题的acc')
    parser.add_argument('--time_info', type=int, default=0, help='是否考虑时间信息, 0不考虑, 1考虑')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='验证集比例')

    args = parser.parse_args()
    print(args)

    dname, writef = process_raw_data(args.dataset_name, dname2paths, args.split_mode, args.time_info)

    split_dataset(dname, writef, args.dataset_name, configf, args.min_seq_len, args.split_mode, args.train_ratio, args.val_ratio)