import argparse
from wandb_train_test import main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train KaNCD model')
    parser.add_argument('--model_name', type=str, default='kancd')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # Model hyperparameters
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
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--use_wandb', type=int, default=1, help='use wandb for training')
    parser.add_argument('--eval_ckpt', type=str, default=None,
                        help='Path to a model.pth: skip training and evaluate these weights on the test set (use the same hyper-parameters as the run that produced it)')
    parser.add_argument('--log_test', type=int, default=0,
                        help='1: also send test metrics to W&B. Keep 0 while tuning; test metrics are always saved to test_metrics.json')
    # Save path
    parser.add_argument('--save_dir', type=str, default=None, help='save directory; defaults to examples/model_save/kancd')
    
    args = parser.parse_args()
    
    params=vars(args)
    main(params)
