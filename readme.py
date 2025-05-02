配置开发环境
cd /mnt/cfs/baiyouheng/CD_Project/pycd
pip install -e .

切换目录
cd /mnt/cfs/baiyouheng/CD_Project/pycd/examples

处理数据集
数据集地址:/mnt/cfs/baiyouheng/CD/Data/assist2009/skill_builder_data_corrected_collapsed.csv,放到data目录下

# 保留第1记录
python data_preprocess.py --dataset_name=assist2009 --min_seq_len=15 --split_mode=1
python data_preprocess.py --dataset_name=slp_math --min_seq_len=15 --split_mode=2

# 学生的平均准确率
python data_preprocess.py --dataset_name=assist2009 --min_seq_len=15 --split_mode=2

# 整体学生在该题目上平均准确率
python data_preprocess.py --dataset_name=assist2009 --min_seq_len=15 --split_mode=3
