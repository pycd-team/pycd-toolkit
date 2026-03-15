#!/bin/bash
# Run all training commands for 3 models × 3 datasets (fold 0, best hyperparams)
#
# Usage:
#   cd examples
#   bash run_all_training.sh                  # auto-detect GPU
#   bash run_all_training.sh --gpu 5          # use GPU 5
#
# Output: results/{dataset}/{model}/fold_0/{test_predictions.csv, mastery_matrix.npy, ...}

set -o pipefail
cd "$(dirname "$0")"

# ── Parse arguments ───────────────────────────────────────────────────────────

GPU=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; echo "Usage: $0 [--gpu 5]"; exit 1 ;;
    esac
done

if [ -n "$GPU" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
    echo "Using GPU: $GPU"
else
    echo "Using GPU: auto"
fi

# ── Run jobs ──────────────────────────────────────────────────────────────────

SUCCEEDED=0
FAILED=0
TOTAL=9

run_cmd() {
    local desc="$1"
    shift
    echo ""
    echo "================================================================"
    echo "[$((SUCCEEDED + FAILED + 1))/$TOTAL] $desc"
    echo "================================================================"
    local start=$(date +%s)

    "$@"
    local status=$?

    local elapsed=$(( $(date +%s) - start ))
    if [ $status -eq 0 ]; then
        echo "[OK] $desc (${elapsed}s)"
        SUCCEEDED=$((SUCCEEDED + 1))
    else
        echo "[FAIL] $desc (exit $status, ${elapsed}s)"
        FAILED=$((FAILED + 1))
    fi
    return $status
}

# ── MIRT ──────────────────────────────────────────────────────────────────────

run_cmd "MIRT / math1" \
    python example_mirt.py --model_name=mirt --lr=0.001 --seed=42 \
    --latent_dim=5 --a_range=1 --batch_size=64 --epochs=30 \
    --dataset=math1 --fold=0 --use_wandb=0

run_cmd "IRT / math2" \
    python example_irt.py --value_range=10 --model_name=irt --lr=0.001 \
    --seed=42 --a_range=2 --batch_size=32 --epochs=200 \
    --dataset=math2 --fold=0 --use_wandb=0

run_cmd "MIRT / assist2009" \
    python example_mirt.py --model_name=mirt --lr=0.001 --seed=3407 \
    --latent_dim=5 --a_range=1 --batch_size=64 --epochs=30 \
    --dataset=assist2009 --fold=0 --use_wandb=0

# ── NeuralCDM ─────────────────────────────────────────────────────────────────

run_cmd "NeuralCDM / math1" \
    python example_neuralcdm.py --hidden_dims2=256 --model_name=neuralcdm \
    --lr=0.001 --hidden_dims1=128 --dataset=math1 --dropout2=0.05 \
    --epochs=30 --dropout1=0.5 --batch_size=64 --seed=3407 \
    --fold=0 --use_wandb=0

run_cmd "NeuralCDM / math2" \
    python example_neuralcdm.py --hidden_dims2=256 --model_name=neuralcdm \
    --lr=0.001 --hidden_dims1=256 --dataset=math2 --dropout2=0.05 \
    --epochs=30 --dropout1=0.05 --batch_size=32 --seed=42 \
    --fold=0 --use_wandb=0

run_cmd "NeuralCDM / assist2009" \
    python example_neuralcdm.py --hidden_dims2=128 --model_name=neuralcdm \
    --lr=0.001 --hidden_dims1=512 --dataset=assist2009 --dropout2=0.1 \
    --epochs=30 --dropout1=0.1 --batch_size=128 --seed=42 \
    --fold=0 --use_wandb=0

# ── ICDM ──────────────────────────────────────────────────────────────────────

run_cmd "ICDM / math1" \
    python example_icdm.py --exp_type=cdm --dataset=math1 --weight_reg=0.01 \
    --fold=0 --agg_type=mean --seed=42 --method=icdm-glif --cdm_type=glif \
    --lr=0.0005 --dtype=torch.float64 --dim=32 --model_name=icdm \
    --gcnlayers=3 --epochs=30 --khop=2 --batch_size=1024 --use_wandb=0

run_cmd "ICDM / math2" \
    python example_icdm.py --cdm_type=glif --dtype=torch.float64 \
    --weight_reg=0.001 --model_name=icdm --gcnlayers=4 --fold=0 \
    --lr=5e-05 --epochs=30 --dataset=math2 --exp_type=cdm --seed=3407 \
    --dim=32 --agg_type=mean --method=icdm-glif --khop=2 \
    --batch_size=1024 --use_wandb=0

run_cmd "ICDM / assist2009" \
    python example_icdm.py --dataset=assist2009 --dtype=torch.float64 \
    --epochs=30 --exp_type=cdm --khop=4 --fold=0 --model_name=icdm \
    --agg_type=mean --weight_reg=0.0001 --seed=42 --gcnlayers=4 \
    --cdm_type=glif --dim=32 --method=icdm-glif --lr=0.002 \
    --batch_size=512 --use_wandb=0

# ── Summary ───────────────────────────────────────────────────────────────────

echo ""
echo "================================================================"
echo "DONE: $SUCCEEDED succeeded, $FAILED failed (out of $TOTAL)"
echo "================================================================"
echo "Results: examples/results/{dataset}/{model}/fold_0/"

exit $FAILED
