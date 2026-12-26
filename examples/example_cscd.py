"""Train CSCD with a fixed matrix of exercise-level cognitive skills."""

import argparse

from math_config import MATH_MODELS
from wandb_train_test import main
from wandb_utils import add_tracking_args

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=["cscd"], default="cscd")
    parser.add_argument("--dataset", default="Grade3")
    parser.add_argument("--emb_dim", type=int, default=64)
    parser.add_argument("--lr_schedule", choices=MATH_MODELS["cscd"].schedules, default="val_auc")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--tf32", type=int, choices=[0, 1], default=0)
    parser.add_argument("--device", default=None)
    add_tracking_args(parser)
    parser.add_argument("--save_dir", default=None)
    main(vars(parser.parse_args()))
