# examples/example_kancd.py
import sys, os
proj_root = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, proj_root)

import torch
import pandas as pd
from torch.utils.data import DataLoader
from pycd.models.kancd import KaNCD
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from pycd.data.dataset import load_question_mapping, load_q_matrix, get_datasets
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc

def main():
    # ----------------------
    # 1. 路径配置
    # ----------------------
    base_dir = os.path.join(proj_root, 'data', 'assist2009')
    mapping_path = os.path.join(base_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(base_dir, 'q_matrix.txt')
    train_csv = os.path.join(base_dir, 'train.csv')
    valid_csv = os.path.join(base_dir, 'valid.csv')
    test_csv = os.path.join(base_dir, 'test.csv')

    # ----------------------
    # 2. 加载映射 & Q 矩阵
    # ----------------------
    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, question2idx,
                           num_exercises=len(question2idx),
                           num_concepts=None)
    concept_count = q_matrix.shape[1]

    # ----------------------
    # 3. 用户数统计
    # ----------------------
    df_train = pd.read_csv(train_csv)
    user_count = int(df_train['user_id'].max()) + 1

    # ----------------------
    # 4. 超参数配置
    # ----------------------
    hidden_dims = (256, 128)  # KaNCD使用的隐层维度
    dropout = (0.5, 0.5)
    emb_dim = 20  # KaNCD特有的嵌入维度
    mf_type = 'gmf'  # KaNCD特有的矩阵分解类型
    lr = 2e-3
    batch_size = 256
    epochs = 30
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ----------------------
    # 5. 日志初始化
    # ----------------------
    init_logger()

    # ----------------------
    # 6. 数据加载
    # ----------------------
    train_ds, valid_ds, test_ds = get_datasets(
        mapping_path, q_matrix_path,
        item_count=len(question2idx),
        concept_count=concept_count,
        train_csv=train_csv,
        valid_csv=valid_csv,
        test_csv=test_csv
    )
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
        'epochs': epochs
    }
    model_name = model.__class__.__name__.lower()
    dataset_name = os.path.basename(os.path.dirname(base_dir))
    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'pycd', 'model_save', model_name))
    exp_dir = get_experiment_dir(
        save_dir,
        model_name,
        dataset_name,
        params=model_params,
        seed=None
    )
    ckpt_path = os.path.join(exp_dir, 'best_model.pth')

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
    print("Evaluating on test set...")
    test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
    test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
    print(f"Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}")

    # 保存实验配置
    save_experiment_config(exp_dir, model_name, dataset_name, model_params)

if __name__ == '__main__':
    main()