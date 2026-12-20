#!/usr/bin/env python
"""Prepare one W&B sweep per dataset, model and fold, optionally creating it online."""

import argparse
from copy import deepcopy
from itertools import product
import os
from pathlib import Path
import shlex
import shutil

import yaml

from math_config import MATH_MODELS
from run_sweeps import parse_gpu_ids, write_agent_script


def check_data(dataset, model):
    directory = Path(__file__).resolve().parents[1] / "data" / dataset
    if model in MATH_MODELS:
        from pycd.data.embeddings import check_math_data
        check_math_data(directory, model)
        return

    required = ("id_mapping.json", "q_matrix.csv", "train_valid.csv", "test.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {directory}. Prepare {dataset} first "
            "(see docs/datasets/preprocessing.md) or use the bundled math1 dataset."
        )


def configurations(args):
    folds = [int(fold) for fold in args.folds.split(",")]
    if len(set(folds)) != len(folds) or not set(folds) <= set(range(5)):
        raise ValueError("Choose distinct folds from 0,1,2,3,4")
    for dataset, model in product(args.dataset.split(","), args.model_names.split(",")):
        if any(not name or Path(name).name != name or name == ".." for name in (dataset, model)):
            raise ValueError("Expected dataset and model names without paths")
        template = args.src_dir / f"{model}.yaml"
        config = yaml.safe_load(template.read_text())
        if args.create:
            check_data(dataset, model)
        for fold in folds:
            sweep = deepcopy(config)
            sweep["name"] = f"{dataset}_{model}_{fold}"
            params = sweep["parameters"]
            dataset_key = "dataset_name" if "dataset_name" in params else "dataset"
            params[dataset_key] = {"value": dataset}
            params["fold"] = {"value": fold}
            params["use_wandb"] = {"value": 1}
            params["log_test"] = {"value": 0}
            if args.run_cap is not None:
                sweep["run_cap"] = args.run_cap
            yield sweep


def create_sweeps(args, configs):
    from wandb_utils import require_wandb

    wandb = require_wandb()
    if not shutil.which("wandb"):
        raise SystemExit("W&B CLI not found. Activate the environment with the wandb extra.")
    if os.getenv("WANDB_MODE") in ("offline", "dryrun", "disabled"):
        raise SystemExit("Sweeps require an online W&B connection. Unset WANDB_MODE first.")
    try:
        logged_in = wandb.login(verify=True)
    except wandb.errors.Error as exc:
        raise SystemExit(f"W&B login failed. {exc}") from None
    if not logged_in:
        raise SystemExit("Run wandb login --verify before creating sweeps.")

    entity = args.entity or wandb.Api().default_entity
    if not entity:
        raise SystemExit("Set WANDB_ENTITY to your W&B username or team.")
    project = args.project_name
    paths = []
    for config in configs:
        sweep_id = wandb.sweep(config, entity=entity, project=project)
        if not sweep_id:
            raise SystemExit(f"Failed to create {config['name']}")
        paths.append(f"{entity}/{project}/{sweep_id}")
        print(f"{config['name']}: {paths[-1]}")

    Path("sweep_ids.txt").write_text("\n".join(paths) + "\n")
    write_agent_script("run_agents.sh", paths, args.gpu_ids, args.run_cap)
    print(f"Run bash run_agents.sh, then select runs from {entity}/{project}.")


def main(args):
    if args.create:
        # A failed attempt must never launch agents for a previous project.
        Path("run_agents.sh").unlink(missing_ok=True)
        Path("sweep_ids.txt").unlink(missing_ok=True)
    if args.run_cap is not None and args.run_cap < 1:
        raise ValueError("run_cap must be positive")

    parse_gpu_ids(args.gpu_ids)
    configs = list(configurations(args))
    args.all_dir.mkdir(parents=True, exist_ok=True)
    commands = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for config in configs:
        target = args.all_dir / f"{config['name']}.yaml"
        target.write_text(yaml.safe_dump(config, sort_keys=False))
        command = ["wandb", "sweep", "--project", args.project_name]
        if args.entity:
            command.extend(["--entity", args.entity])
        commands.append(shlex.join(command + [str(target)]))

    args.launch_file.write_text("\n".join(commands) + "\n")
    args.launch_file.chmod(0o755)
    print(f"Prepared {len(configs)} sweep(s) in {args.all_dir}/")
    if args.create:
        create_sweeps(args, configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src_dir", type=Path, default=Path("seedwandb"))
    parser.add_argument("--project_name", default=os.getenv("WANDB_PROJECT", "pycd-experiments"))
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY"))
    parser.add_argument("--dataset", default="math1")
    parser.add_argument("--model_names", default="neuralcdm")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--all_dir", type=Path, default=Path("all_sweeps"))
    parser.add_argument("--launch_file", type=Path, default=Path("all_start.sh"))
    parser.add_argument("--run_cap", type=int, help="Maximum runs per sweep")
    parser.add_argument("--create", action="store_true", help="Create sweeps and write run_agents.sh")
    parser.add_argument("--gpu_ids", default="", help="Comma-separated devices for run_agents.sh")
    try:
        main(parser.parse_args())
    except (FileNotFoundError, ImportError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
