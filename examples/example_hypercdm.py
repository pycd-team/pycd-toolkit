import argparse
from wandb_train_test import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train HyperCDM model')
    parser.add_argument('--model_name', type=str, default='hypercdm')
    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='assist2009')

    # HyperCDM-specific hyperparameters
    parser.add_argument('--feature_dim', type=int, default=512,
                        help='feature dimension for hypergraph propagation')
    parser.add_argument('--emb_dim', type=int, default=16,
                        help='initial embedding dimension for students/exercises/concepts')
    parser.add_argument('--layers', type=int, default=5,
                        help='number of hypergraph convolution layers')

    # General training hyperparameters
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda',
                        help='device: cpu or cuda')

    parser.add_argument('--use_wandb', type=int, default=1,
                        help='whether to use wandb logging')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='save directory; defaults to examples/model_save/hypercdm')

    args = parser.parse_args()
    params = vars(args)
    main(params)