# 【由于pyCD没有发布，发表论文需若要公开源码请联系我！！！】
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

# Wandb 调参

本项目支持使用Weights & Biases (wandb)进行超参数搜索和实验跟踪。以下是使用wandb进行模型调优的步骤。

## 前置准备

1. 安装wandb & 注册wandb账号并获取API密钥
   ```bash
   pip install wandb
   ```

2. 配置API密钥
   - 创建配置文件 `configs/wandb.json`
   ```json
   {
      "uid": "用户名",
      "api_key": "wandb API密钥"
   }
   ```

## Sweep配置文件

在`seedwandb`目录中创建模型的yaml配置文件，例如`neuralcdm.yaml`：


此配置文件探索不同的超参数组合，包括隐藏层维度、dropout率、学习率等。

## 自动化调参流程

我们提供了一个自动化脚本`start_sweep.sh`来简化wandb调参流程：

```bash
#!/bin/bash
# 设置参数
PROJECT_NAME="pycd-neuralcdm"  # wandb项目名称
MODEL_NAME="neuralcdm"         # 模型名称
DATASET_NAME="assist2009"      # 数据集名称
FOLDS="0,1,2,3,4"              # 交叉验证折数
GPU_IDS="0,1,2,3"              # 使用的GPU ID
AGENT_SCRIPT="run_agents.sh"   # 生成的agent执行脚本
LOG_FILE="wandb_agents.log"    # 日志文件

# 执行脚本启动sweep
bash start_sweep.sh
```

执行这个脚本将：
1. 生成折特定的sweep配置
2. 创建wandb sweep
3. 生成一个`run_agents.sh`脚本用于启动agent

## 启动Sweep Agent

完成sweep创建后，可以执行生成的`run_agents.sh`脚本来启动agent：

```bash
bash run_agents.sh
```

这将在后台启动所有sweep agent，并将输出重定向到`wandb_agents.log`文件。每个agent将在指定的GPU上运行，自动执行网格搜索中定义的实验。

## 查看实验结果

所有实验结果都会自动上传到wandb平台，你可以在wandb网站上：
- 比较不同超参数组合的性能
- 可视化训练过程
- 分析参数重要性
- 选择最佳模型配置

## 自定义配置

你可以根据需要修改以下参数：
- 模型名称和数据集
- 超参数搜索空间
- GPU分配

例如，要为KaNCD模型创建sweep，只需修改`MODEL_NAME`和对应的yaml配置文件即可。



# 项目结构

```bash
PYCD/
├── examples/                               # 示例和实验脚本
│   ├── data_preprocess.py                  # 数据集处理入口
│   ├── example_dina.py                     # DINA模型示例
│   ├── example_disengcd.py                 # DisengCD模型示例
│   ├── example_hypercdm.py                 # HyperCDM模型示例
│   ├── example_icdm.py                     # ICDM模型示例
│   ├── example_irt.py                      # IRT模型示例
│   ├── example_kancd.py                    # KANCD模型示例
│   ├── example_kscd.py                     # KSCD模型示例
│   ├── example_mirt.py                     # MIRT模型示例
│   ├── example_neuralcdm.py                # NeuralCDM模型示例
│   ├── example_orcdf.py                    # ORCDF模型示例
│   ├── example_rcd.py                      # RCD模型示例
│   ├── example_scd.py                      # SCD模型示例
│   ├── generate_sweeps.py                  # 生成超参数搜索配置
│   ├── run_sweeps.py                       # 运行超参数搜索
│   ├── start_sweep.sh                      # 启动搜索脚本
│   ├── wandb_train_test.py                 # WandB训练测试
│   ├── wandb_utils.py                      # WandB工具函数
│   └── seedwandb/                          # WandB配置文件
│       ├── dina.yaml
│       ├── disengcd.yaml
│       ├── hypercdm.yaml
│       ├── icdm.yaml
│       ├── irt.yaml
│       ├── kancd.yaml
│       ├── kscd.yaml
│       ├── mirt.yaml
│       ├── neuralcdm.yaml
│       ├── orcdf.yaml
│       ├── rcd.yaml
│       └── scd.yaml
├── data/                                   # 数据处理模块
│   ├── __init__.py
│   ├── dataset.py                          # 数据加载器
│   ├── graph_utils.py                      # RCD中建图相关方法
│   ├── utils.py                            # 数据处理工具函数
│   └── assist2009/                         # ASSISTments 2009数据集
│       ├── data.txt
│       ├── id_mapping.json
│       ├── q_matrix.csv
│       ├── que_kc_lookup.txt
│       ├── skill_builder_data_corrected_collapsed.csv
│       ├── test.csv
│       ├── test_problems.json
│       └── train_valid.csv
├── pycd/                                   # 核心包
│   ├── __init__.py
│   ├── configs/                            # 配置模块
│   │   └── __init__.py
│   ├── models/                             # 模型实现
│   │   ├── __init__.py
│   │   ├── base.py                         # 基础模型类
│   │   ├── dina.py                         # DINA模型
│   │   ├── disengcd.py                     # DisengCD模型
│   │   ├── hypercdm.py                     # HyperCDM模型
│   │   ├── icdm.py                         # ICDM模型
│   │   ├── init_model.py                   # 模型初始化
│   │   ├── irt.py                          # IRT模型
│   │   ├── kancd.py                        # KANCD模型
│   │   ├── kscd.py                         # KSCD模型
│   │   ├── mirt.py                         # MIRT模型
│   │   ├── neuralcdm.py                    # NeuralCDM模型
│   │   ├── orcdf.py                        # ORCDF模型
│   │   ├── rcd.py                          # RCD模型
│   │   └── scd.py                          # SCD模型
│   ├── train/                              # 训练模块
│   │   ├── __init__.py
│   │   └── trainer.py                      # 训练器
│   ├── evaluate/                           # 评估模块
│   │   ├── __init__.py
│   │   └── metrics.py                      # 评估指标
│   ├── utils/                              # 工具模块
│   │   ├── __init__.py
│   │   ├── config.py                       # 配置工具
│   │   ├── logging.py                      # 日志工具
│   │   └── utils.py                        # 通用工具函数
│   └── preprocess/                         # 数据预处理模块
│       ├── __init__.py
│       ├── assist2009_preprocess.py        # ASSISTments 2009预处理
│       ├── assist2012_preprocess.py        # ASSISTments 2012预处理
│       ├── assist2017_preprocess.py        # ASSISTments 2017预处理
│       ├── data_preprocess.py              # 通用数据预处理
│       ├── ednet_preprocess.py             # EdNet预处理
│       ├── frcsub_preprocess.py            # FrcSub预处理
│       ├── jiuzhang_g3_preprocess.py       # 九章算术G3预处理
│       ├── jiuzhang_g4_g5_g7_preprocess.py # 九章算术G4/G5/G7预处理
│       ├── junyi_preprocess.py             # Junyi预处理
│       ├── math1_preprocess.py             # Math1预处理
│       ├── math2_preprocess.py             # Math2预处理
│       ├── nipd_task34_preprocess.py       # NIPD Task34预处理
│       ├── nips_task34_preprocess.py       # NIPS Task34预处理
│       ├── peiyou_preprocess.py            # 培优预处理
│       ├── slp_math_preprocess.py          # SLP Math预处理
│       ├── split_datasets.py               # 数据集分割
│       └── utils.py                        # 预处理工具函数
├── configs/                                # 全局配置
│   ├── __init__.py
│   └── data_config.json                    # 数据配置
├── tests/                                  # 测试模块
│   ├── test_pipeline.py                   # 训练流程测试
│   └── test_data_optional_imports.py      # 可选依赖测试
├── setup.py                                # 安装配置
├── pytest.ini                              # pytest配置
├── requirements.txt                        # 依赖包列表
├── README.md                               # 项目说明
└── .gitignore                              # Git忽略文件

```

### Historical ICDM and DisenGCD checkpoints

ICDM keeps registered graph layers by default. For historical checkpoints that
omit **all** graph-layer parameters, `legacy_graph_layers=True` can be passed to
`ICDM` or through `create_model` arguments. This mode reproduces the old ordinary
Python lists, including their original precision and module traversal behavior.
It requires the recorded random seed and original construction order; it is not
a general repair for missing weights. The audited legacy protocol seeds before
construction, builds once inside `create_model`, then calls `model.build(np_train)`
once more before strictly loading the checkpoint. Use the saved evaluation batch
size. Checkpoints with registered layers use the normal path; the audited Junyi
runs evaluate the entire test set in one batch. Validate reconstructed outputs
against preserved predictions. `icdm_uses_legacy_graph_layers` in
`pycd.models.checkpoint_compat` distinguishes fully absent from partial graph
state, so partially damaged checkpoints still fail strict loading.

ICDM supports ordinary `model.eval()` and `model.train(bool)` again. Its historical
multi-argument training call is retained and is also available as `model.fit(...)`.

DisenGCD now registers architecture parameters in `state_dict`, separates their
optimizer from ordinary weights, and uses deterministic operation selection and
cached graph propagation during evaluation. This implementation matches the
retrained checkpoints. Load strictly and retain each run's complete architecture
configuration. `require_disengcd_architecture` explicitly rejects missing trained
architecture tensors. Historical checkpoints require an explicit, validated
replay protocol; arbitrary initialization does not establish reproduction. `prepare_disengcd_graph` reuses saved graph files without
modifying datasets or allocating dense adjacency matrices.

Run the focused compatibility checks from this repository:

```bash
python -m unittest discover -s tests -p test_checkpoint_compat.py -v
```

For a diagnostic Junyi-only replay of the historical implementation, explicitly
set `args.disengcd_legacy_junyi = True` before calling `create_model`. This flag is
false by default and rejected for other datasets. It selects the isolated
`disengcd_legacy_junyi.py` implementation and emits a warning: missing architecture
is initialized, not restored. The default DisenGCD implementation and strict
architecture checks remain in effect otherwise. Running this diagnostic is not
proof of checkpoint reproduction; compare every prediction against the saved
outputs. Missing historical hyperparameters must be reported as assumptions.

The Junyi diagnostic uses the published student/exercise/knowledge node order.
Its fivefold AUC is 0.8291 versus the table's 0.8290, but maximum per-sample
prediction error is 0.03989. It remains diagnostic, not an accepted restoration.

For the audited July XES3G5M (dataset name `peiyou`) checkpoints, use
`pycd.models.disengcd_legacy_replay.FOLDS[fold]` for the recorded configuration and
call `install_legacy_replay(fold)` **in a fresh evaluation-only process before
model construction**. Supply checkpoint/data paths locally, seed with the recorded
seed, reuse saved graphs with `prepare_disengcd_graph`, construct the model, and
strictly load the matching checkpoint. Preserve the recorded evaluation batch
size. This process-local adapter restores knowledge/exercise/student ordering,
seeded architecture initialization, and historical random-operation sampling.
It changes class methods for the process lifetime: do not use it for training,
modern checkpoints, or multiple folds in one process. It is deliberately not
enabled by default. Fivefold AUC/ACC/RMSE are respectively
0.8073 +/- 0.0096, 0.8229 +/- 0.0031, and 0.3560 +/- 0.0036;
maximum per-sample error versus historical predictions is 1.11e-16.

These checks establish checkpoint inference compatibility, not independent
training reproduction. KAN2CD and RMCD implementations are available through
`create_model`; RMCD callers must provide the training graph as `args.rmcd_graph`.
Local experiment outputs, datasets, and checkpoints are not part of this update.
