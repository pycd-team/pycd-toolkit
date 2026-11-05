import os, sys
import argparse

from pycd.preprocess import data_preprocess, process_raw_data

from pycd.preprocess.split_datasets import main as split_dataset

# Dataset path configuration
dname2paths = {
    "assist2009": "../data/assist2009/skill_builder_data_corrected_collapsed.csv",
    "math1": "../data/math1/math1.txt",
    "math2": "../data/math2/math2.txt", 
    "frcsub": "../data/frcsub/frcsub.txt", 
    "junyi": "../data/junyi/junyi_ProblemLog_original.csv", 
    "assist2012": "../data/assist2012/2012-2013-data-with-predictions-4-final.csv", 
    "peiyou": "../data/peiyou/grade3_students_b_200.csv"
}

# Configuration file path
configf = "../configs/data_config.json"

if __name__ == "__main__":

    # Command-line argument settings
    
    parser = argparse.ArgumentParser(description='Educational data processing tool - from raw CSV to standard dataset')
    parser.add_argument('--dataset_name', type=str, required=True, help='Dataset name')
    parser.add_argument('--min_seq_len', type=int, default=15, help='Min sequence length (default: 15)')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='Test set ratio')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of cross-validation folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    print(args)

    dname, writef = process_raw_data(args.dataset_name, dname2paths, args.test_ratio, args.min_seq_len)
    
    split_dataset(dname, writef, args.dataset_name, configf, args.min_seq_len, args.test_ratio, args.n_folds, args.seed)
