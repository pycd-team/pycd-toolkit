#!/usr/bin/env bash
# Create one bounded sweep per fold. Run the agents separately after creation.
set -euo pipefail
cd "$(dirname "$0")"

python generate_sweeps.py --create \
    --model_names "${MODEL_NAME:-neuralcdm}" \
    --dataset "${DATASET:-math1}" \
    --folds "${FOLDS:-0,1,2,3,4}" \
    --run_cap "${RUN_CAP:-1}" \
    --gpu_ids "${GPU_IDS:-}"
