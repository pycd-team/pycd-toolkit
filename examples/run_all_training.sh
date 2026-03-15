#!/bin/bash
# Run all training commands for 3 models × 3 datasets (fold 0, best hyperparams)
#
# Usage:
#   cd examples
#   bash run_all_training.sh                  # single GPU (auto-detect)
#   bash run_all_training.sh --gpus 5         # use GPU 5
#   bash run_all_training.sh --gpus 5,6       # parallel on GPU 5 and 6
#   bash run_all_training.sh --gpus 4,5,6     # parallel on 3 GPUs
#
# Output: results/{dataset}/{model}/fold_0/{test_predictions.csv, mastery_matrix.npy, ...}

set -o pipefail
cd "$(dirname "$0")"

# ── Parse arguments ───────────────────────────────────────────────────────────

GPUS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) GPUS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; echo "Usage: $0 [--gpus 5,6]"; exit 1 ;;
    esac
done

# Split GPU list
if [ -n "$GPUS" ]; then
    IFS=',' read -ra GPU_LIST <<< "$GPUS"
else
    GPU_LIST=("")  # empty = no CUDA_VISIBLE_DEVICES override
fi

N_GPUS=${#GPU_LIST[@]}
echo "GPUs: ${GPUS:-auto} (${N_GPUS} worker(s))"

# ── Define all 9 training jobs ────────────────────────────────────────────────

JOBS=(
    "MIRT/math1|python example_mirt.py --model_name=mirt --lr=0.001 --seed=42 --latent_dim=5 --a_range=1 --batch_size=64 --epochs=30 --dataset=math1 --fold=0 --use_wandb=0"
    "IRT/math2|python example_irt.py --value_range=10 --model_name=irt --lr=0.001 --seed=42 --a_range=2 --batch_size=32 --epochs=200 --dataset=math2 --fold=0 --use_wandb=0"
    "MIRT/assist2009|python example_mirt.py --model_name=mirt --lr=0.001 --seed=3407 --latent_dim=5 --a_range=1 --batch_size=64 --epochs=30 --dataset=assist2009 --fold=0 --use_wandb=0"
    "NeuralCDM/math1|python example_neuralcdm.py --hidden_dims2=256 --model_name=neuralcdm --lr=0.001 --hidden_dims1=128 --dataset=math1 --dropout2=0.05 --epochs=30 --dropout1=0.5 --batch_size=64 --seed=3407 --fold=0 --use_wandb=0"
    "NeuralCDM/math2|python example_neuralcdm.py --hidden_dims2=256 --model_name=neuralcdm --lr=0.001 --hidden_dims1=256 --dataset=math2 --dropout2=0.05 --epochs=30 --dropout1=0.05 --batch_size=32 --seed=42 --fold=0 --use_wandb=0"
    "NeuralCDM/assist2009|python example_neuralcdm.py --hidden_dims2=128 --model_name=neuralcdm --lr=0.001 --hidden_dims1=512 --dataset=assist2009 --dropout2=0.1 --epochs=30 --dropout1=0.1 --batch_size=128 --seed=42 --fold=0 --use_wandb=0"
    "ICDM/math1|python example_icdm.py --exp_type=cdm --dataset=math1 --weight_reg=0.01 --fold=0 --agg_type=mean --seed=42 --method=icdm-glif --cdm_type=glif --lr=0.0005 --dtype=torch.float64 --dim=32 --model_name=icdm --gcnlayers=3 --epochs=30 --khop=2 --batch_size=1024 --use_wandb=0"
    "ICDM/math2|python example_icdm.py --cdm_type=glif --dtype=torch.float64 --weight_reg=0.001 --model_name=icdm --gcnlayers=4 --fold=0 --lr=5e-05 --epochs=30 --dataset=math2 --exp_type=cdm --seed=3407 --dim=32 --agg_type=mean --method=icdm-glif --khop=2 --batch_size=1024 --use_wandb=0"
    "ICDM/assist2009|python example_icdm.py --dataset=assist2009 --dtype=torch.float64 --epochs=30 --exp_type=cdm --khop=4 --fold=0 --model_name=icdm --agg_type=mean --weight_reg=0.0001 --seed=42 --gcnlayers=4 --cdm_type=glif --dim=32 --method=icdm-glif --lr=0.002 --batch_size=512 --use_wandb=0"
)

TOTAL=${#JOBS[@]}
LOG_DIR="logs/training_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

# ── Single GPU mode ───────────────────────────────────────────────────────────

if [ "$N_GPUS" -le 1 ]; then
    GPU="${GPU_LIST[0]}"
    SUCCEEDED=0
    FAILED=0

    for i in "${!JOBS[@]}"; do
        IFS='|' read -r desc cmd <<< "${JOBS[$i]}"
        echo ""
        echo "================================================================"
        echo "[$((i+1))/$TOTAL] $desc"
        echo "================================================================"

        log_file="$LOG_DIR/${desc//\//_}.log"
        start=$(date +%s)

        if [ -n "$GPU" ]; then
            CUDA_VISIBLE_DEVICES="$GPU" bash -c "$cmd" 2>&1 | tee "$log_file"
        else
            bash -c "$cmd" 2>&1 | tee "$log_file"
        fi
        status=${PIPESTATUS[0]}

        elapsed=$(( $(date +%s) - start ))
        if [ $status -eq 0 ]; then
            echo "[OK] $desc (${elapsed}s)"
            SUCCEEDED=$((SUCCEEDED + 1))
        else
            echo "[FAIL] $desc (exit $status, ${elapsed}s)"
            FAILED=$((FAILED + 1))
        fi
    done

    echo ""
    echo "================================================================"
    echo "DONE: $SUCCEEDED succeeded, $FAILED failed (out of $TOTAL)"
    echo "================================================================"
    echo "Logs: $LOG_DIR/"
    exit $FAILED
fi

# ── Multi-GPU parallel mode ───────────────────────────────────────────────────

echo "Distributing $TOTAL jobs across $N_GPUS GPUs: ${GPU_LIST[*]}"
echo "Logs: $LOG_DIR/"

# Assign jobs to GPUs round-robin, then run each GPU's queue in a subshell
PIDS=()
RESULT_FILES=()

for g in $(seq 0 $((N_GPUS - 1))); do
    gpu_id="${GPU_LIST[$g]}"
    result_file="$LOG_DIR/gpu_${gpu_id}.result"
    RESULT_FILES+=("$result_file")

    # Collect jobs for this GPU
    gpu_jobs=()
    for i in "${!JOBS[@]}"; do
        if [ $(( i % N_GPUS )) -eq $g ]; then
            gpu_jobs+=("${JOBS[$i]}")
        fi
    done

    # Launch subshell for this GPU
    (
        succeeded=0
        failed=0
        for job in "${gpu_jobs[@]}"; do
            IFS='|' read -r desc cmd <<< "$job"
            log_file="$LOG_DIR/${desc//\//_}.log"

            echo "[GPU $gpu_id] Starting: $desc"
            start=$(date +%s)

            CUDA_VISIBLE_DEVICES="$gpu_id" bash -c "$cmd" > "$log_file" 2>&1
            status=$?

            elapsed=$(( $(date +%s) - start ))
            if [ $status -eq 0 ]; then
                echo "[GPU $gpu_id] [OK] $desc (${elapsed}s)"
                succeeded=$((succeeded + 1))
            else
                echo "[GPU $gpu_id] [FAIL] $desc (exit $status, ${elapsed}s)"
                failed=$((failed + 1))
            fi
        done
        echo "$succeeded $failed" > "$result_file"
    ) &
    PIDS+=($!)
    echo "  GPU $gpu_id: ${#gpu_jobs[@]} jobs (PID $!)"
done

# Wait for all GPUs to finish
echo ""
echo "All workers launched. Waiting for completion..."
TOTAL_FAILED=0
for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}"
done

# Collect results
TOTAL_SUCCEEDED=0
TOTAL_FAILED=0
for rf in "${RESULT_FILES[@]}"; do
    if [ -f "$rf" ]; then
        read s f < "$rf"
        TOTAL_SUCCEEDED=$((TOTAL_SUCCEEDED + s))
        TOTAL_FAILED=$((TOTAL_FAILED + f))
    fi
done

echo ""
echo "================================================================"
echo "DONE: $TOTAL_SUCCEEDED succeeded, $TOTAL_FAILED failed (out of $TOTAL)"
echo "================================================================"
echo "Logs: $LOG_DIR/"
echo "Results: examples/results/{dataset}/{model}/fold_0/"

exit $TOTAL_FAILED
