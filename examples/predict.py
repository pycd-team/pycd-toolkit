#!/usr/bin/env python
"""Evaluate a saved checkpoint on the test set without training.

The model is rebuilt from the arguments of the run that produced the
checkpoint, so no hyper-parameters have to be retyped:

* ``--exp_dir``: a run directory under ``model_save/`` containing ``params.json``
  and ``model.pth`` (runs trained with this version of pyCD).
* ``--wandb_run``: a W&B run path ``entity/project/run_id``; its config gives the
  arguments and its ``ckpt_path`` summary gives the checkpoint (older runs).

The weights are loaded strictly, the validation AUC and test metrics are
printed, and the results are written to a new run directory
(``test_metrics.json`` records the source checkpoint). Nothing is sent to W&B.

Usage:
    python predict.py --exp_dir model_save/neuralcdm/<run>
    python predict.py --wandb_run <entity>/<project>/<run_id> [--ckpt path/to/model.pth]
"""
import argparse
import json
import os

# Arguments that describe where/how the original run executed, not the model.
_RUNTIME_KEYS = {'device', 'save_dir', 'use_wandb', 'log_test', 'eval_ckpt',
                 'data_dir', 'base_dir'}


def _map_path(path, path_map):
    for old, new in path_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def load_run_args(exp_dir=None, wandb_run=None):
    """Return (run arguments, checkpoint path) of the original run."""
    if exp_dir:
        params_path = os.path.join(exp_dir, 'params.json')
        if not os.path.isfile(params_path):
            raise FileNotFoundError(
                f"{params_path} not found. Runs trained before params.json was saved can be "
                f"evaluated with --wandb_run <entity>/<project>/<run_id> --ckpt {os.path.join(exp_dir, 'model.pth')}")
        with open(params_path) as f:
            return json.load(f), os.path.join(exp_dir, 'model.pth')
    from wandb_utils import require_wandb
    run = require_wandb().Api().run(wandb_run)
    config = {k: v for k, v in run.config.items() if not str(k).startswith('_')}
    return config, run.summary.get('ckpt_path')


def build_params(run_args, ckpt, device=None, save_dir=None):
    params = {k: v for k, v in run_args.items() if k not in _RUNTIME_KEYS}
    for key in ('model_name', 'dataset', 'fold'):
        if key not in params:
            raise ValueError(f"original run arguments have no '{key}'")
    params.update(eval_ckpt=ckpt, use_wandb=0, log_test=0, device=device, save_dir=save_dir)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--exp_dir', help='run directory with params.json and model.pth')
    src.add_argument('--wandb_run', help='W&B run path entity/project/run_id')
    parser.add_argument('--ckpt', default=None, help='checkpoint path (overrides the one of the run)')
    parser.add_argument('--path_map', action='append', default=[],
                        help='OLD=NEW prefix replacement for the checkpoint path; repeatable')
    parser.add_argument('--device', default=None, help='e.g. cpu or cuda (default: auto)')
    parser.add_argument('--save_dir', default=None,
                        help='where to write the evaluation run directory (default: model_save/<model>/)')
    args = parser.parse_args()

    run_args, ckpt = load_run_args(args.exp_dir, args.wandb_run)
    ckpt = args.ckpt or ckpt
    if not ckpt:
        raise ValueError('no checkpoint path; pass --ckpt')
    ckpt = _map_path(ckpt, [tuple(p.split('=', 1)) for p in args.path_map])
    params = build_params(run_args, ckpt, args.device, args.save_dir)

    from wandb_train_test import main as run
    run(params)


if __name__ == '__main__':
    main()
