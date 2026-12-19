"""Train H2CD with question, concept and step embeddings."""

import argparse

from math_config import MATH_MODELS
from wandb_train_test import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=["h2cd"], default="h2cd")
    parser.add_argument("--dataset", default="Grade3")
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--feature_dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3, help="Question graph layers")
    parser.add_argument("--sq_layers", type=int, default=1, help="Student-question layers")
    parser.add_argument("--graph_dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr_schedule", choices=MATH_MODELS["h2cd"].schedules, default="val_auc")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--tf32", type=int, choices=[0, 1], default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--log_test", type=int, default=0)
    parser.add_argument("--save_dir", default=None)
    main(vars(parser.parse_args()))
