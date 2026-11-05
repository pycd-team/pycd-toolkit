import argparse
from wandb_train_test import main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RMCD model (requires torch_geometric)')
    parser.add_argument('--model_name', type=str, default='rmcd')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # Model hyperparameters
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--num_experts', type=int, default=2)
    parser.add_argument('--moe_loss_weight', type=float, default=0.3)
    parser.add_argument('--edge_init_noise', type=float, default=0.05)

    # Training parameters
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--use_wandb', type=int, default=1, help='Use wandb for tracking')
    parser.add_argument('--log_test', type=int, default=0,
                        help='1: also send test metrics to W&B. Keep 0 while tuning; test metrics are always saved to test_metrics.json')
    # Save path
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Save directory, if None, use default path')

    args = parser.parse_args()

    params = vars(args)
    main(params)
