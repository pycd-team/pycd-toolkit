"""Train SACD with the fixed question and concept embeddings."""

import argparse

from math_config import MATH_MODELS
from wandb_train_test import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=["sacd"], default="sacd")
    parser.add_argument("--dataset", default="Grade3")
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument("--hidden_dims1", type=int, default=512)
    parser.add_argument("--hidden_dims2", type=int, default=128)
    parser.add_argument("--dropout1", type=float, default=0.2)
    parser.add_argument("--dropout2", type=float, default=0.5)
    parser.add_argument("--gamma_concept", type=float, default=0.1)
    parser.add_argument("--gamma_question", type=float, default=0.01)
    parser.add_argument("--lambda_align", type=float, default=0.05)
    parser.add_argument("--regularization_weight", type=float, default=0.05)
    parser.add_argument("--lr_schedule", choices=MATH_MODELS["sacd"].schedules, default="val_auc")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--tf32", type=int, choices=[0, 1], default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--log_test", type=int, default=0)
    parser.add_argument("--save_dir", default=None)
    main(vars(parser.parse_args()))
