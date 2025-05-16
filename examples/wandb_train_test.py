import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import torch
import pandas as pd
from argparse import Namespace
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from data.dataset import CDMDataset, load_question_mapping, load_q_matrix
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse
from torch.utils.data import DataLoader
from pycd.models.init_model import create_model
from examples.wandb_utils import init_wandb_run, WandbTrainer




def process_common_args(args_or_dict, model_name=None):
    """
    处理通用参数，填充默认值，可以处理字典或Namespace对象
    
    参数:
        args_or_dict: 命令行参数对象或字典
        model_name: 模型名称，用于设置默认保存目录
        
    返回:
        处理后的参数字典
    """
    # 确保处理的是字典
    if not isinstance(args_or_dict, dict):
        args_dict = vars(args_or_dict)
    else:
        args_dict = args_or_dict
    
    # 获取项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(script_dir, '..'))
    
    # 使用提供的模型名称或从字典中获取
    model = model_name if model_name else args_dict.get('model', 'default')
    
    # 设置数据目录默认值
    if 'data_dir' not in args_dict or args_dict['data_dir'] is None:
        if 'dataset' in args_dict:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', args_dict['dataset'])
        else:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', 'default')
    
    # 设置设备默认值
    if 'device' not in args_dict or args_dict['device'] is None:
        args_dict['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 设置保存目录默认值
    if 'save_dir' not in args_dict or args_dict['save_dir'] is None:
        args_dict['save_dir'] = os.path.join(script_dir, 'model_save', model)
    
    # 确保保存目录存在
    os.makedirs(args_dict['save_dir'], exist_ok=True)
    
    # 检查并设置其他常见的默认参数
    if 'seed' not in args_dict or args_dict['seed'] is None:
        args_dict['seed'] = 42
        
    if 'batch_size' not in args_dict:
        args_dict['batch_size'] = 256
        
    if 'epochs' not in args_dict:
        args_dict['epochs'] = 30
        
    if 'fold' not in args_dict:
        args_dict['fold'] = 0
    
    return args_dict

def main(params):
    """通用训练流程"""
    # 处理通用参数
    params = process_common_args(params, params.get('model_name', None))
    # print(params)
    # 为了兼容性，确保从字典中获取值
    from argparse import Namespace
    args = Namespace(**params)

    # Wandb 初始化
    wandb_instance = init_wandb_run(params) if params.get('use_wandb', 0) == 1 else None

    # 设置随机种子
    set_seed(params['seed'])
    
    # 通用路径设置
    base_dir = params['data_dir']
    mapping_path = os.path.join(base_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(base_dir, 'q_matrix.csv')
    train_valid_csv = os.path.join(base_dir, 'train_valid.csv')
    test_csv = os.path.join(base_dir, 'test.csv')
    fold = params['fold']
    
    # 加载通用数据
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, num_exercises=len(question2idx), num_concepts=None)
    #print(q_matrix)
    concept_count = q_matrix.shape[1]
    
    # 用户数统计
    df_train_valid = pd.read_csv(train_valid_csv)
    user_count = int(df_train_valid['user_id'].max()) + 1
    
    # 初始化日志
    init_logger()
    
    # 打印基本配置
    print(f"Training config: model={params['model_name']}, dataset={params['dataset']}, data_dir={base_dir}, device={params['device']}, fold={fold}")
    
    # 数据加载
    if params['model_name'] in ['neuralcdm', 'kancd', 'mirt','irt', 'kscd']:
        train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
        
    elif params['model_name'] in ['icdm']:
        import numpy as np
        from pycd.models.icdm import build_graph4CE, build_graph4SE, build_graph4SC
        params['stu_num'] = user_count
        params['prob_num'] = len(question2idx)
        params['know_num'] = concept_count

        np_train =  pd.read_csv(train_valid_csv)
        np_train = np_train[np_train['fold'] != fold].reset_index(drop=True)
        np_train = np_train.values.astype(np.float64)
        # print(np_train.shape)
        params['np_train'] = np_train

        np_val =  pd.read_csv(train_valid_csv)
        np_val = np_val[np_val['fold'] == fold].reset_index(drop=True)
        np_val = np_val.values.astype(np.float64)
        # print(np_test.shape)
        params['np_val'] = np_val
        
        np_test =  pd.read_csv(test_csv)
        np_test = np_test.values.astype(np.float64)
        # print(np_test.shape)
        params['np_test'] = np_test

        params['q'] =  torch.tensor(q_matrix).to(params['device'])
        
        right, wrong = build_graph4SE(params)
        graph_dict = {
        'right': right,
        'wrong': wrong,
        'Q': build_graph4CE(params),
        'I': build_graph4SC(params)
        }
        
        params['graph_dict'] = graph_dict
        args = Namespace(**params)
        model, model_params, optimizer = create_model(args, concept_count, len(question2idx), user_count)

        os.makedirs(params['save_dir'], exist_ok=True)
        exp_dir = get_experiment_dir(params['save_dir'], params['model_name'], params['dataset'], params=model_params, seed=None)

        #返回的是测试集的结果，验证集只打印不返回
        auc_, accuracy_, rmse_, f1_, doa_ = model.train(params['np_train'], params['np_val'], params['np_test'], q=params['q'], 
        batch_size=params['batch_size'], exp_dir=exp_dir,epoch=params['epochs'], lr=params['lr'])


        # 测试集评估
        print(f"Evaluating fold {fold} on test set...")
        
        print(f"Fold {fold} Test AUC: {auc_:.4f}, Test Accuracy: {accuracy_:.4f}, Test RMSE: {rmse_:.4f}， Test F1: {f1_:.4f}，Test Doa: {doa_:.4f}")
        
        # 保存实验结果
        results = {
            'fold': fold,
            'test_auc': auc_,
            'test_acc': accuracy_,
            'test_rmse': rmse_,
            'test_f1': f1_,
            'model_params': doa_
        }

        # 保存实验配置
        
        save_experiment_config(exp_dir, params['model_name'], params['dataset'], model_params)
        
        # 保存结果
        results_path = os.path.join(exp_dir, f'results_fold{fold}.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"实验结果已保存到: {results_path}")

        # results = model
        # print(results)
        import sys
        sys.exit() #因为保存模型和测试部分放在模型里面完成，这里直接提前停止，
        
    elif params['model_name'] == 'hypercdm':
        print(" Hypercdm，构建超图结构...")
        from pycd.models.hypercdm import HyperCDM, extract_response_logs, build_r_matrix
        train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
        
    else:
        # 其他模型数据集处理占位
        train_ds = None
        valid_ds = None
        test_ds = None
        pass
    
    train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=params['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=params['batch_size'])
    
    # 使用工厂函数创建模型、获取参数和优化器
    model, model_params, optimizer = create_model(
        args, 
        concept_count, 
        len(question2idx), 
        user_count
    )
    # wandb save hyperparams
    if wandb_instance:
        from examples.wandb_utils import collect_hyperparams
        hyperparams = collect_hyperparams(params, model_params)
        wandb_instance.config.update(hyperparams)

    #hypercdm建图
    if params['model_name'] == 'hypercdm':
        response_logs = extract_response_logs(train_ds)
        r_matrix = build_r_matrix(train_ds, user_count, len(question2idx))
        model.hyper_build(response_logs, q_matrix, r_matrix)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )
    
    # 早停
    early_stop = EarlyStopping(patience=5, mode='max')
    
    # 设置保存目录
    model_name = params['model_name']
    dataset_name = params['dataset']
    save_dir = params['save_dir']
    # print(save_dir)
    
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 生成实验目录
    exp_dir = get_experiment_dir(
        save_dir,
        model_name,
        dataset_name,
        params=model_params,
        seed=None
    )
    ckpt_path = os.path.join(exp_dir, f'best_model.pth')
    print(f"model save to: {ckpt_path}")
    
    # 训练器设置
    trainer = WandbTrainer(
        wandb_instance=wandb_instance,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=params['device'],
        early_stop=early_stop,
        ckpt_path=ckpt_path
    )
    
    # 训练模型
    trainer.fit(
        train_loader,
        valid_loader,
        metrics_fn=lambda t, p: auc(t, p),
        epochs=params['epochs']
    )
    
    # 测试集评估
    print(f"Evaluating fold {fold} on test set...")
    test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
    test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
    test_rmse = trainer.eval_epoch(test_loader, lambda t, p: rmse(t, p))
    
    print(f"Fold {fold} Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}, Test RMSE: {test_rmse:.4f}")
    
    # 保存实验结果
    results = {
        'fold': fold,
        'test_auc': test_auc,
        'test_acc': test_acc,
        'test_rmse': test_rmse,
        'model_params': model_params
    }
    if wandb_instance:
        wandb_instance.summary["test_auc"] = test_auc
        wandb_instance.summary["test_accuracy"] = test_acc
        wandb_instance.summary["test_rmse"] = test_rmse
    
    # 保存实验配置
    save_experiment_config(exp_dir, model_name, dataset_name, model_params)
    
    # 保存结果
    results_path = os.path.join(exp_dir, f'results_fold{fold}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"实验结果已保存到: {results_path}")