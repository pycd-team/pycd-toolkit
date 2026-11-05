import argparse
from wandb_train_test import main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train KAN2CD model')
    parser.add_argument('--model_name', type=str, default='kan2cd')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # Training parameters. The KAN layers use the fixed defaults of
    # pycd.models.kan2cd.QKAN (grid_size=5, spline_order=3, ...).
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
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
