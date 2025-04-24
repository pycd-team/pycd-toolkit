# pycd/utils/logging.py
import datetime
import logging
import sys, os
def init_logger(level: int = logging.INFO, log_file: str = None):
    """
    初始化全局日志：
      - level: 日志级别，默认为 INFO
      - log_file: 如果不为 None，则把日志同时写入该文件
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )

def get_experiment_dir(base_dir, model_name, dataset_name, params=None, seed=None):
    """
    生成实验目录路径，支持任意参数组合
    
    Args:
        base_dir: 基础目录
        model_name: 模型名称
        dataset_name: 数据集名称
        params: 字典，包含所有需要记录的参数，如 {'lr': 0.001, 'hidden_dims': (512, 256)}
        seed: 随机种子
    
    Returns:
        str: 实验目录路径
    """
    import datetime
    
    # 获取当前时间戳
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 构建基础目录名
    dirname = f"{model_name}_{dataset_name}"
    
    # 如果有额外参数，添加到目录名中
    if params:
        # 对参数进行排序，确保相同参数生成相同的目录名
        param_strs = []
        for k, v in sorted(params.items()):
            # 处理不同类型的参数
            if isinstance(v, (tuple, list)):
                param_str = f"{k}{'-'.join(map(str, v))}"
            elif isinstance(v, float):
                param_str = f"{k}{v:.0e}"
            else:
                param_str = f"{k}{v}"
            param_strs.append(param_str)
        
        dirname += "_" + "_".join(param_strs)
    
    # 添加随机种子（如果提供）
    if seed is not None:
        dirname += f"_seed{seed}"
    
    # 添加时间戳
    dirname += f"_{timestamp}"

    # 创建完整的实验目录路径
    exp_dir = os.path.join(base_dir, dirname)
    os.makedirs(exp_dir, exist_ok=True)
    
    return exp_dir
    
def save_experiment_config(exp_dir, model_name, dataset_name, model_params):
    """
    保存实验配置到文件
    
    Args:
        exp_dir: 实验目录路径
        model_name: 模型名称
        dataset_name: 数据集名称
        model_params: 模型参数字典
    """
    config_path = os.path.join(exp_dir, 'config.txt')
    with open(config_path, 'w') as f:
        f.write("Experiment Configuration:\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Dataset: {dataset_name}\n")
        for k, v in model_params.items():
            f.write(f"{k}: {v}\n")
