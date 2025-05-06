# 环境配置
conda 环境
```
conda create --name=env_name python=3.8.17
conda activate env_name
```

项目环境
```
git clone https://github.com/lycyhrc/PYCD.git
cd xxx/PYCD
pip install -r requirements.txt
pip install -e . # 可选：开发模式安装项目
```


# 数据集预处理
数据集下载链接🔗: https://drive.google.com/drive/folders/1DvJBvYTXmnjl6IeavQ0at1S5FSmTXfDL?usp=sharing

```
cd examples

python data_preprocess.py --dataset_name=assist2009 --min_seq_len=15 --split_mode=1 --time_info=0
```
参数说明:

**题目多次练习策略**
>  现有CD模型对于学生对多个问题的尝试只保留第1次交互记录，这里我们考虑三种情况:

- split_mode=1（默认）: 题目多次交互，保留第一次记录
- split_mode=2: 题目多次交互，计算平均准确率作为标签
- split_mode=3: 题目多次交互，计算平均准确率+题目的全局平均准确率加权平均值作为标签

**时间策略**
>  现有CD模型对于学生的答题序列不考虑时间信息，我们对学生交互序列引入time_info参数按照周划分新学生，如果两个交互时间间隔超过time_info，那么切分为新学生:

- time_info=0（默认）: 不考虑时间信息
- time_info=1: 按交互的时间间隔1周切分
- time_info=2: 按交互的时间间隔2周切分
- time_info=4: 按交互的时间间隔4周切分

*注意：在两种模式下，（切分）数据长度小于min_seq_len=15的学生交互记录都会被删除掉*


# 模型训练与评估

```
python example_neuralcdm.py --dataset assist2009
```

训练完毕，模型存储在`xx/PYCD/examples/model_save`下

# Baselines复现

- NeuralCDM（侯明良）
- RCD（侯明良）
- KaNCD（白友恒）
- MIRT（白友恒）