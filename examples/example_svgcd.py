import argparse
from wandb_train_test import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='训练SVGCD模型')
    parser.add_argument('--model_name', type=str, default='svgcd')
    # 数据集相关参数
    parser.add_argument('--dataset', type=str, default='assist2009')
    
    # 模型超参数
    parser.add_argument('--emb_dim', type=int, default=128, help='嵌入维度')
    parser.add_argument('--hidden_dims1', type=int, default=256, help='隐藏层1维度')
    parser.add_argument('--hidden_dims2', type=int, default=128, help='隐藏层2维度')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout率')
    parser.add_argument('--n_gnn_layer', type=int, default=2, help='GNN层数')
    parser.add_argument('--cl_tau', type=float, default=0.7, help='对比学习温度参数')
    parser.add_argument('--cl_weight', type=float, default=0.5, help='对比学习权重')
    parser.add_argument('--beta', type=float, default=0.4, help='KL损失权重')
    parser.add_argument('--loss_mode', type=str, default='standard', choices=['standard', 'cl', 'kl'], 
                        help='损失模式: standard, cl (对比学习), kl (KL散度)')
    
    # 训练参数
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--use_wandb', type=int, default=1, help='是否使用wandb')
    
    # 保存路径
    parser.add_argument('--save_dir', type=str, default=None, help='保存目录，如果为None则使用 examples/model_save/svgcd')
    
    args = parser.parse_args()
    
    params = vars(args)
    main(params)