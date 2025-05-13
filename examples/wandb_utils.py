# pycd/utils/wandb_utils.py
import os
import json
import uuid
import torch
from pycd.train.trainer import Trainer

def init_wandb_run(params):
    """
    初始化wandb运行
    - 默认使用wandb自动生成的随机名称（形容词-名词-数字）
    - 如果指定了run_name，则使用指定的名称
    """
    if "use_wandb" not in params or params['use_wandb'] != 1:
        return None
    
    try:
        import wandb
        
        # 项目名称: 优先使用用户指定的，否则自动生成
        project_name = params.get('project_name', None)
        if not project_name:
            model_name = params.get('model_name', 'model')
            project_name = f"pycd-{model_name}"
        
        # 初始化参数
        init_args = {"project": project_name}
        
        # 只有明确提供了run_name时才使用自定义名称
        if 'run_name' in params and params['run_name']:
            init_args["name"] = params['run_name']
        
        # 初始化wandb
        wandb_run = wandb.init(**init_args)
        
        print(f"Wandb: 项目 '{project_name}', 运行 '{wandb_run.name}'")
        return wandb
        
    except ImportError:
        print("Warning: wandb not installed. Running without wandb tracking.")
        return None

# def generate_run_name(params, exclude_keys=None):
#     """生成运行名称，可选添加UUID"""
#     if exclude_keys is None:
#         exclude_keys = ['other_config', 'save_dir', 'data_dir', 'device', 'use_wandb', 
#                         'project_name', 'run_name', 'add_uuid']
    
#     # 过滤掉不需要的参数
#     params_str = "_".join([f"{k}_{v}" for k, v in params.items() 
#                          if k not in exclude_keys])
    
#     # 如果启用wandb并需要UUID，则添加
#     if params.get('use_wandb', 0) == 1 and params.get('add_uuid', 0) == 1:
#         params_str = params_str + f"_{str(uuid.uuid4())[:8]}"  # 使用较短的UUID
    
#     return params_str

def log_metrics(wandb_instance, metrics):
    """记录指标到wandb（如果启用）"""
    if wandb_instance:
        wandb_instance.log(metrics)

def log_model(wandb_instance, model_path, aliases=None):
    """将模型保存到wandb（如果启用）"""
    if wandb_instance:
        try:
            artifact = wandb_instance.Artifact(
                name=f"model-{wandb_instance.run.id}", 
                type="model",
                description="训练好的模型检查点")
            artifact.add_file(model_path)
            wandb_instance.log_artifact(artifact, aliases=aliases)
        except Exception as e:
            print(f"Warning: 保存模型到wandb失败: {e}")

def finish_run(wandb_instance):
    """完成wandb运行（如果启用）"""
    if wandb_instance:
        wandb_instance.finish()

def collect_hyperparams(params, model_params):
    """
    自动收集所有相关超参数，不需要为每个模型手动指定
    
    参数:
        params: 完整的参数字典
        model_params: 模型特定的参数字典
        
    返回:
        hyperparams: 所有相关超参数的字典
    """
    # 定义非超参数的参数名列表
    non_hyperparams = {
        'device', 'save_dir', 'data_dir', 'ckpt_path', 
        'use_wandb', 'add_uuid', 'project_name', 'run_name'
    }
    
    # 收集基本信息
    hyperparams = {
        'dataset': params['dataset'],
        'fold': params['fold'],
        'seed': params['seed'],
    }
    
    # 收集核心训练超参数
    train_hyperparams = ['lr', 'batch_size', 'epochs', 'optimizer']
    for param in train_hyperparams:
        if param in params and params[param] is not None:
            hyperparams[param] = params[param]
    
    # 从params中收集所有其他超参数
    for key, value in params.items():
        if (key not in hyperparams and 
            key not in non_hyperparams and 
            value is not None and
            not key.startswith('_')):
            hyperparams[key] = value
    
    # 从model_params中收集所有模型特定超参数
    for key, value in model_params.items():
        if (key not in hyperparams and 
            key not in non_hyperparams and 
            value is not None and
            not key.startswith('_')):
            hyperparams[key] = value
    
    return hyperparams


class WandbTrainer(Trainer):
    """
    扩展Trainer类，添加wandb支持
    """
    def __init__(self, wandb_instance=None, **kwargs):
        super().__init__(**kwargs)
        self.wandb = wandb_instance
    
    def fit(self, train_loader, val_loader, metrics_fn, epochs=10, extra_inputs=None):
        """
        重写fit方法，添加wandb记录
        """
        best_metric = None
        best_epoch = -1
        
        for epoch in range(1, epochs + 1):
            # 训练一个epoch
            train_loss = self.train_epoch(train_loader, extra_inputs)
            
            # 验证
            val_metric = self.eval_epoch(val_loader, metrics_fn, extra_inputs)
            
            # 当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 打印信息
            print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Metric: {val_metric:.4f}")
            
            # 记录到wandb
            if self.wandb:
                log_metrics(self.wandb, {
                    'epoch': epoch
                })
            
            # 保存最优模型
            if best_metric is None or val_metric > best_metric:
                best_metric = val_metric
                best_epoch = epoch
                if self.ckpt_path is not None:
                    torch.save(self.model.state_dict(), self.ckpt_path)
                    print(f"  → Saved best model to {self.ckpt_path}")
            
            # 早停判断
            if self.early_stop is not None:
                if self.early_stop.step(val_metric):
                    print(f"  → Early stopping at epoch {epoch}")
                    break
        
        # 训练结束后，加载最优参数
        if self.ckpt_path is not None and os.path.exists(self.ckpt_path):
            self.model.load_state_dict(torch.load(self.ckpt_path))
        
        return best_metric, best_epoch