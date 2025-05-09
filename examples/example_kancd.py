# examples/example_kancd.py
import json
import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, proj_root)
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader
from pycd.models.kancd import KaNCD
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from data.dataset import CDMDataset, load_question_mapping, load_q_matrix, get_datasets
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc

# examples/example_kancd.py
import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, proj_root)
import argparse
import torch
import pandas as pd
import json
from torch.utils.data import DataLoader
from pycd.models.kancd import KaNCD
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from data.dataset import load_question_mapping, load_q_matrix
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练KaNCD模型')
    
    # 数据集相关参数
    parser.add_argument('--dataset', type=str, default='math1')
    
    # 交叉验证参数
    parser.add_argument('--fold', type=int, default=0, 
                       help='指定使用哪个fold作为验证集(0-4)')
    
    # 模型超参数
    parser.add_argument('--hidden_dims1', type=int, default=512)
    parser.add_argument('--hidden_dims2', type=int, default=256)
    parser.add_argument('--dropout1', type=float, default=0.5)
    parser.add_argument('--dropout2', type=float, default=0.5)
    parser.add_argument('--emb_dim', type=int, default=20)
    parser.add_argument('--mf_type', type=str, default='ncf2')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    
    # 保存路径
    parser.add_argument('--save_dir', type=str, default=None,
                        help='保存目录，如果为None则使用 examples/model_save/kancd')
    
    # 解析参数
    args = parser.parse_args()

    if not hasattr(args, 'data_dir'):
        args.data_dir = None
        
    if not hasattr(args, 'device'):
        args.device = None

    if args.data_dir is None:
        args.data_dir = os.path.join(proj_root, 'data', args.dataset)
    
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    if args.save_dir is None:
        args.save_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'model_save', 'kancd')
    
    return args

def main():
    # 解析命令行参数
    args = parse_args()
    set_seed(args.seed)
    
    # ----------------------
    # 1. 路径配置
    # ----------------------
    base_dir = args.data_dir
    mapping_path = os.path.join(base_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(base_dir, 'q_matrix.csv')
    train_valid_csv = os.path.join(base_dir, 'train_valid.csv')
    test_csv = os.path.join(base_dir, 'test.csv')
    fold = args.fold  # 当前使用的fold

    # ----------------------
    # 2. 加载映射 & Q 矩阵
    # ----------------------
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None,
                           num_exercises=len(question2idx),
                           num_concepts=None)
    concept_count = q_matrix.shape[1]

    # ----------------------
    # 3. 用户数统计
    # ----------------------
    df_train_valid = pd.read_csv(train_valid_csv)
    user_count = int(df_train_valid['user_id'].max()) + 1

    # ----------------------
    # 4. 超参数配置（使用命令行参数）
    # ----------------------
    hidden_dims = (args.hidden_dims1, args.hidden_dims2)
    dropout = (args.dropout1, args.dropout2)
    emb_dim = args.emb_dim
    mf_type = args.mf_type
    lr = args.lr
    batch_size = args.batch_size
    epochs = args.epochs
    device = args.device
    
    print(f"Training config: dataset={args.dataset}, data_dir={base_dir}, device={device}, fold={fold}, learning_rate={lr}, batch_size={batch_size}, epochs={epochs}, save_dir={args.save_dir}")

    # ----------------------
    # 5. 日志初始化
    # ----------------------
    init_logger()

    # ----------------------
    # 6. 数据加载
    # ----------------------
    # 创建训练集和验证集
    train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, 
                         fold_mode='train', fold=fold)
    valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, 
                         fold_mode='valid', fold=fold)
    
    # 创建测试集
    test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # ----------------------
    # 7. 模型、优化器、调度器、早停配置
    # ----------------------
    model = KaNCD(
        n_concepts=concept_count,
        n_exercises=len(question2idx),
        n_students=user_count,
        emb_dim=emb_dim,
        mf_type=mf_type,
        hidden_dims=hidden_dims,
        dropout=dropout
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )
    early_stop = EarlyStopping(patience=5, mode='max')

    # 自动生成模型保存目录
    model_params = {
        'hidden_dims': hidden_dims,
        'dropout': dropout,
        'emb_dim': emb_dim,
        'mf_type': mf_type,
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,
        'fold': fold  # 添加当前fold信息
    }
    model_name = model.__class__.__name__.lower()
    dataset_name = args.dataset
    save_dir = args.save_dir
    
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    exp_dir = get_experiment_dir(
        save_dir,
        model_name,
        dataset_name,
        params=model_params,
        seed=None
    )
    ckpt_path = os.path.join(exp_dir, f'best_model.pth')
    print(f"model save to: {ckpt_path}")

    # ----------------------
    # 8. 训练 & 验证
    # ----------------------
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        early_stop=early_stop,
        ckpt_path=ckpt_path
    )
    
    trainer.fit(
        train_loader,
        valid_loader,
        metrics_fn=lambda t, p: auc(t, p),
        epochs=epochs
    )

    # ----------------------
    # 9. 测试集评估
    # ----------------------
    print(f"Evaluating fold {fold} on test set...")
    test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
    test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
    test_rmse = trainer.eval_epoch(test_loader, lambda t, p: rmse(t, p))
    
    print(f"Fold {fold} Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}, Test RMSE: {test_rmse:.4f}")
    
    # 保存实验配置和结果
    results = {
        'fold': fold,
        'test_auc': test_auc,
        'test_acc': test_acc,
        'test_rmse': test_rmse,
        'model_params': model_params
    }
    
    # 保存实验配置
    save_experiment_config(exp_dir, model_name, dataset_name, model_params)
    
    # 保存结果
    results_path = os.path.join(exp_dir, f'results_fold{fold}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"实验结果已保存到: {results_path}")

if __name__ == '__main__':
    main()