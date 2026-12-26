r"""Train CSCD with a fixed matrix of exercise-level cognitive skills.

Run these commands from the repository root after installing pyCD.

1. Download Grade3.zip, MidMath.zip or Math50k.zip and extract it at the
   repository root. The examples below use Grade3.
   https://drive.google.com/drive/folders/1yx3BLDg3Fu8QhKaLLwA0VBVRcsTrWJT4?usp=sharing

2. Download CSCD_matrices.zip and install all three skill matrices.
   https://drive.google.com/file/d/1yDTTKswG3QzcWqbotP9r3z0K8NcQ8xoG/view?usp=sharing

   python examples/install_cscd_matrices.py CSCD_matrices.zip

   Keep data/<dataset>/cscd_embeddings.npz in place for training and prediction.

3. Train one fold offline with this script's default settings.

   python examples/example_cscd.py --dataset Grade3 --fold 0

To reproduce all five folds with their individual hyperparameters, download
cscd.csv from Best Hyper Results and save it as params/cscd.csv.
https://drive.google.com/drive/folders/105MG59zkEiRyiidJQiAfnj8CqKEi_75M?usp=sharing

   python examples/reproduce_math.py --model cscd --dataset Grade3 \
       --params_csv params/cscd.csv --out_dir examples/model_save/reproduction

Append --fold 0 to the last command to reproduce only the first fold.
See docs/reproduction.md#cscd for the dataset names used in the paper.
"""

import argparse

from math_config import MATH_MODELS
from wandb_train_test import main
from wandb_utils import add_tracking_args

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
