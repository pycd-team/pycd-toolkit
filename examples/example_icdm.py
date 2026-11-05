import torch
import argparse
from wandb_train_test import main


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train ICDM model')
    parser.add_argument('--model_name', type=str, default='icdm')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # Model hyperparameters
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=1)
    parser.add_argument('--method', default='icdm-glif', type=str, help='method type')
    parser.add_argument('--dtype', default=torch.float64, help='dtype of tensor')
    parser.add_argument('--gcnlayers', type=int, default=3, help='number of GCN layers')
    parser.add_argument('--dim', type=int, default=16,help='dimension of hidden layer')
    parser.add_argument('--exp_type', type=str, default='cdm', help='model type')
    parser.add_argument('--agg_type', type=str, default='mean', help='the type of aggregator')
    parser.add_argument('--cdm_type', type=str, default='glif', help='the inherent CDM')
    parser.add_argument('--khop', default=3, type=int)
    parser.add_argument('--weight_reg', type=float, default=0.001, help='the inherent CDM')
    
    # wandb logging
    parser.add_argument('--use_wandb', type=int, default=1, help='Use wandb for tracking')
    parser.add_argument('--eval_ckpt', type=str, default=None,
                        help='Path to a model.pth: skip training and evaluate these weights on the test set (use the same hyper-parameters as the run that produced it)')
    parser.add_argument('--log_test', type=int, default=0,
                        help='1: also send test metrics to W&B. Keep 0 while tuning; test metrics are always saved to test_metrics.json')
    # Save path
    parser.add_argument('--save_dir', type=str, default=None, help='save directory; defaults to examples/model_save/neuralcdm')

    args = parser.parse_args()
    # Convert dtype string to torch.dtype if passed from command line
    if isinstance(args.dtype, str):
        dtype_map = {
            'torch.float32': torch.float32, 'torch.float': torch.float32,
            'torch.float64': torch.float64, 'torch.double': torch.float64,
        }
        args.dtype = dtype_map.get(args.dtype, torch.float64)
    params=vars(args)
    #print(parmas)
    main(params)
