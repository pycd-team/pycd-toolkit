import os, sys
import argparse

from pycd.preprocess import data_proprocess, process_raw_data

from pycd.preprocess.split_datasets import main as split_dataset

# 数据集路径配置
dname2paths = {
    "assist2009": "../data/assist2009/skill_builder_data_corrected_collapsed.csv",
    "math1": "../data/math1/math1.txt",
    "math2": "../data/math2/math2.txt"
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
    # parser.add_argument('--config_file', type=str, required=True, help='配置文件路径')
    parser.add_argument('--min_seq_len', type=int, default=15, help='最小序列长度（默认为15）')
    parser.add_argument('--split_mode', type=int,  default=1, help='题目多次回答处理策略')
    # parser.add_argument('--temp_txt', type=str, help='中间TXT文件保存路径（当处理CSV时）')

    args = parser.parse_args()
    print(args)

    dname, writef = process_raw_data(args.dataset_name, dname2paths, args.split_mode)

    split_dataset(dname, writef, args.dataset_name, configf, args.min_seq_len, args.split_mode)