import argparse
from wandb_train_test import main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MIRT model')
    parser.add_argument('--model_name', type=str, default='mirt')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # Model hyperparameters
    parser.add_argument('--latent_dim', type=int, default=10)
    parser.add_argument('--a_range', type=int, default=None, help='discrimination parameter range constraint, default None')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--use_wandb', type=int, default=1, help='use wandb for training')
    parser.add_argument('--eval_ckpt', type=str, default=None,
                        help='Path to a model.pth: skip training and evaluate these weights on the test set (use the same hyper-parameters as the run that produced it)')
    parser.add_argument('--log_test', type=int, default=0,
                        help='1: also send test metrics to W&B. Keep 0 while tuning; test metrics are always saved to test_metrics.json')
    # Save path
    parser.add_argument('--save_dir', type=str, default=None, help='save directory; defaults to default path')

    args = parser.parse_args()
    
    params=vars(args)
    main(params)
