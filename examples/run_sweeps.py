#!/usr/bin/env python
"""Write W&B agent commands from sweep paths or a saved W&B CLI log."""

import argparse
from pathlib import Path
import re
import shlex


def parse_gpu_ids(gpu_ids):
    devices = gpu_ids.split(",") if gpu_ids else []
    if any(not gpu.isdigit() for gpu in devices) or len(set(devices)) != len(devices):
        raise ValueError("GPU IDs must be distinct, comma-separated device numbers")
    return devices


def write_agent_script(output, sweeps, gpu_ids="", count=None):
    """Inherit the current device by default, or run one queue per requested GPU."""
    if not sweeps:
        raise ValueError("No matching sweeps to run")
    devices = parse_gpu_ids(gpu_ids)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if devices:
        lines.append("pids=()")
    for i, device in enumerate(devices or [None]):
        queue = sweeps[i::len(devices) or 1]
        if not queue:
            break
        if device is not None:
            lines.extend(["(", f"  export CUDA_VISIBLE_DEVICES={device}"])
        for sweep in queue:
            args = ["wandb", "agent"]
            if count is not None:
                args.extend(["--count", str(count)])
            lines.append(("  " if devices else "") + shlex.join(args + [sweep]))
        if devices:
            lines.extend([") &", 'pids+=("$!")'])
    if devices:
        lines.extend(["status=0", 'for pid in "${pids[@]}"', "do",
                      '  wait "$pid" || status=1', "done", 'exit "$status"'])

    path = Path(output)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    print(f"Generated {path} for {len(sweeps)} sweep(s)")


def paths_from_log(log_file, dataset, model):
    """Read the sweep path only, never a command from the log."""
    prefix = f"{dataset}_{model}_"
    matching = False
    with open(log_file) as stream:
        for line in stream:
            if "Creating sweep from:" in line:
                filename = Path(line.split("Creating sweep from:", 1)[1].strip()).stem
                matching = filename.startswith(prefix)
            elif matching and "Run sweep agent with:" in line:
                match = re.search(r"\bwandb agent ([\w.-]+/[\w.-]+/[\w-]+)\s*$", line)
                if match:
                    yield match.group(1)
                matching = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_file")
    parser.add_argument("output_script")
    parser.add_argument("start_sweep", type=int, help="First matching sweep index")
    parser.add_argument("end_sweep", type=int, help="Exclusive end index")
    parser.add_argument("dataset")
    parser.add_argument("model_name")
    parser.add_argument("gpu_ids", nargs="?", default="", help="Comma-separated GPU IDs")
    parser.add_argument("--project_name", help="Only include sweeps from this project")
    args = parser.parse_args()

    paths = [path for path in paths_from_log(args.log_file, args.dataset, args.model_name)
             if not args.project_name or path.split("/")[1] == args.project_name]
    write_agent_script(args.output_script, paths[args.start_sweep:args.end_sweep], args.gpu_ids)
