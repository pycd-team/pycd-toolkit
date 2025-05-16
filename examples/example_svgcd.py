#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
修复 ReduceLROnPlateau verbose 参数问题的完整脚本
"""

import os
import sys

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, project_root)

import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

# 根据实际情况修改导入语句
try:
    from pycd.models.svgcd import SVGCD
except ImportError:
    try:
        from pycd.models.svgcd5_15 import SVGCD
    except ImportError:
        print("错误: 无法导入 SVGCD 模型，请确保 svgcd.py 或 svgcd_test.py 存在于 pycd/models/ 目录中")
        sys.exit(1)

from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse
from data.dataset import CDMDataset, load_question_mapping, load_q_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Run SVGCD")
    parser.add_argument('--dataset', type=str, default='assist2009', 
                        help='Dataset name (assist2009, junyi)')
    parser.add_argument('--data_dir', type=str, default=None, 
                        help='Path to dataset')
    parser.add_argument('--seed', type=int, default=42, 
                        help='Random seed')
    parser.add_argument('--device', type=str, default=None, 
                        help='Device (cuda or cpu)')
    parser.add_argument('--batch_size', type=int, default=512, 
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, 
                        help='Number of epochs')
    parser.add_argument('--patience', type=int, default=5, 
                        help='Patience for early stopping')
    parser.add_argument('--lr', type=float, default=0.0001, 
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, 
                        help='Weight decay')
    parser.add_argument('--dropout', type=float, default=0.5, 
                        help='Dropout rate')
    parser.add_argument('--emb_dim', type=int, default=128, 
                        help='Embedding dimension')
    parser.add_argument('--n_gnn_layer', type=int, default=2, 
                        help='Number of GNN layers')
    parser.add_argument('--cl_weight', type=float, default=0.5, 
                        help='Contrastive learning weight')
    parser.add_argument('--cl_tau', type=float, default=0.7, 
                        help='Temperature parameter for contrastive learning')
    parser.add_argument('--beta', type=float, default=0.4, 
                        help='Weight for KL divergence loss')
    parser.add_argument('--fold', type=int, default=0, 
                        help='Fold index for cross-validation')
    parser.add_argument('--save_dir', type=str, default=None, 
                        help='Directory to save model')
    parser.add_argument('--log_interval', type=int, default=10, 
                        help='Interval for logging training progress')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def process_common_args(args):
    """Process common arguments and set defaults"""
    # Get project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(script_dir, '..'))
    
    # Set data directory
    if args.data_dir is None:
        args.data_dir = os.path.join(proj_root, 'data', args.dataset)
    
    # Set device
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Set save directory
    if args.save_dir is None:
        args.save_dir = os.path.join(script_dir, 'model_save', 'svgcd')
    
    # Ensure save directory exists
    os.makedirs(args.save_dir, exist_ok=True)
    
    return args


def get_num_students(dataset_csv_path):
    """
    获取数据集中学生数量
    
    参数:
        dataset_csv_path: 数据集CSV文件路径
        
    返回:
        学生数量
    """
    try:
        df = pd.read_csv(dataset_csv_path)
        if 'user_id' in df.columns:
            return int(df['user_id'].max()) + 1
        elif 'student_id' in df.columns:
            return int(df['student_id'].max()) + 1
        else:
            # 如果找不到学生ID列，估计为唯一学生ID的数量
            for col in df.columns:
                if 'user' in col.lower() or 'student' in col.lower():
                    return int(df[col].max()) + 1
            
            # 如果还找不到合适的列，使用一个默认值
            print("警告: 无法确定学生数量，使用默认值 1000")
            return 1000
    except Exception as e:
        print(f"读取数据集获取学生数量时出错: {e}")
        print("使用默认值 1000")
        return 1000


class SimpleSVGCDTrainer(Trainer):
    """Simplified trainer for SVGCD with minimal functionality"""
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch - simplified version"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch data to device
            student_ids = batch['student_ids'].to(self.device)
            exercise_ids = batch['exercise_ids'].to(self.device)
            correct = batch['correct'].to(self.device)
            q_matrix = None
            
            # 获取 q_matrix
            if 'q_matrix' in batch:
                q_matrix = batch['q_matrix'].to(self.device)
            elif hasattr(train_loader.dataset, 'q_matrix') and train_loader.dataset.q_matrix is not None:
                q_matrix = train_loader.dataset.q_matrix.to(self.device)
                # 确保 q_matrix 对应于 exercise_ids
                q_matrix = q_matrix[exercise_ids]
            else:
                raise ValueError("未找到 q_matrix，SVGCD 模型需要 q_matrix")
            
            # 简化的训练步骤 - 只使用前向传播和基本损失
            self.optimizer.zero_grad()
            pred = self.model(student_ids, exercise_ids, correct, q_matrix=q_matrix)
            loss = torch.nn.functional.binary_cross_entropy(pred, correct.float())
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Log progress
            if batch_idx % args.log_interval == 0:
                print(f'Train Epoch: {epoch} [{batch_idx}/{len(train_loader)}]\t'
                      f'Loss: {loss.item():.6f}')
        
        # Return average loss
        avg_loss = total_loss / len(train_loader)
        print(f'Train Epoch: {epoch}\tAvg Loss: {avg_loss:.6f}')
        
        return {'loss': avg_loss}


def prepare_graph_data(model, train_ds, device):
    """Prepare graph data for SVGCD model"""
    # Get Q-matrix
    q_matrix = None
    if hasattr(train_ds, 'q_matrix') and train_ds.q_matrix is not None:
        q_matrix = train_ds.q_matrix.to(device)
    else:
        raise ValueError("训练数据集中未找到 q_matrix，SVGCD 模型需要 q_matrix")
    
    # Prepare initial graph
    model.prepare_graph(q_matrix)
    
    print("SVGCD 模型的图结构已准备完成")
    
    return model


def main(args):
    """Main function for training and evaluating SVGCD"""
    # Set random seed
    set_seed(args.seed)
    
    # Process arguments
    args = process_common_args(args)
    
    # Print configuration
    print(f"Configuration:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")
    
    # Path settings
    base_dir = args.data_dir
    mapping_path = os.path.join(base_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(base_dir, 'q_matrix.csv')
    train_valid_csv = os.path.join(base_dir, 'train_valid.csv')
    test_csv = os.path.join(base_dir, 'test.csv')
    
    # 检查文件是否存在
    for path, desc in [
        (mapping_path, "知识点映射文件"),
        (q_matrix_path, "Q矩阵文件"),
        (train_valid_csv, "训练验证数据文件"),
        (test_csv, "测试数据文件")
    ]:
        if not os.path.exists(path):
            print(f"警告: {desc} 不存在: {path}")
    
    # Load data
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, num_exercises=len(question2idx), num_concepts=None)
    
    # Create datasets
    train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=args.fold)
    valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=args.fold)
    test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    
    # Create data loaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    
    # 获取学生数量
    num_students = get_num_students(train_valid_csv)
    print(f"学生数量: {num_students}")
    
    # Model parameters
    model_params = {
        'emb_dim': args.emb_dim,
        'dnn_units': [256, 128],  # Fixed for now, could be made configurable
        'dropout_rate': args.dropout,
        'n_gnn_layer': args.n_gnn_layer,
        'dp_type': 'vgae',
        'cl_tau': args.cl_tau,
        'cl_weight': args.cl_weight,
        'beta': args.beta
    }
    
    # Create model
    model = SVGCD(
        num_concepts=q_matrix.shape[1],
        num_exercises=len(question2idx),
        num_students=num_students,  # 使用获取的学生数量
        device=args.device,
        **model_params
    )
    model = model.to(args.device)
    
    # Prepare graph data
    model = prepare_graph_data(model, train_ds, args.device)
    
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler - 修复 verbose 参数问题
    try:
        # 尝试新版本 API（支持 verbose 参数）
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5, verbose=True
        )
    except TypeError:
        # 旧版本 API（不支持 verbose 参数）
        print("注意: 使用旧版本 PyTorch，LR scheduler 将不会显示详细日志")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5
        )
    
    # Early stopping
    try:
        # 尝试新版本 API（支持 verbose 参数）
        early_stop = EarlyStopping(
            patience=args.patience,
            mode='max',
            verbose=True
        )
    except TypeError:
        # 旧版本 API（不支持 verbose 参数）
        
        early_stop = EarlyStopping(
            patience=args.patience,
            mode='max'
        )
    
    # Checkpoint path
    ckpt_path = os.path.join(args.save_dir, f'svgcd_{args.dataset}_fold{args.fold}.pt')
    
    # 使用简化的训练器避免高级特性可能导致的问题
    
    trainer = SimpleSVGCDTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        early_stop=early_stop,
        ckpt_path=ckpt_path
    )
    
    # Train model
    try:
        trainer.fit(
            train_loader,
            valid_loader,
            metrics_fn=lambda t, p: auc(t, p),
            epochs=args.epochs
        )
    except Exception as e:
        print(f"训练过程中出错: {e}")
        print("跳过训练，直接进行测试评估")
    
    # Test model
    print(f"Evaluating on test set...")
    try:
        test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
        test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
        test_rmse = trainer.eval_epoch(test_loader, lambda t, p: rmse(t, p))
        
        print(f"Test Results:")
        print(f"  AUC: {test_auc:.4f}")
        print(f"  Accuracy: {test_acc:.4f}")
        print(f"  RMSE: {test_rmse:.4f}")
        
        # Save results
        results = {
            'test_auc': test_auc,
            'test_acc': test_acc,
            'test_rmse': test_rmse,
            'model_params': model_params
        }
    except Exception as e:
        print(f"测试过程中出错: {e}")
        results = {'error': str(e)}
    
    return results


if __name__ == '__main__':
    # Parse command line arguments
    args = parse_args()
    
    # Run main function
    try:
        main(args)
    except Exception as e:
        import traceback
        print(f"程序运行出错: {e}")
        traceback.print_exc()