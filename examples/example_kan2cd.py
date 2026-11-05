import argparse
from wandb_train_test import main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train KAN2CD model')
    parser.add_argument('--model_name', type=str, default='kan2cd')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # KAN layer hyperparameters
    parser.add_argument('--grid_size', type=int, default=5, help='Grid size for KAN layers')
    parser.add_argument('--spline_order', type=int, default=3, help='Spline order for KAN layers')
    parser.add_argument('--scale_noise', type=float, default=0.1, help='Noise scale in KAN initialization')
    parser.add_argument('--scale_base', type=float, default=1.0, help='Scale of the base weights')
    parser.add_argument('--scale_spline', type=float, default=1.0, help='Scale of the spline weights')
    parser.add_argument('--grid_eps', type=float, default=0.02, help='Grid epsilon for KAN layers')

    # Training parameters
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
