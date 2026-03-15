#!/bin/bash
# Run data-level analyses that require retraining (compute-intensive)
#
# Usage:
#   cd examples
#   bash run_retraining_analysis.sh              # auto-detect GPU
#   bash run_retraining_analysis.sh --gpu 6      # use GPU 6
#
# This runs:
#   1. Data Scaling — train at 20/40/60/80/100% data ratios
#   2. Q-Matrix Robustness — train with noisy Q-matrices at 5/10/20/30% flip rates
#
# Recommended on small datasets (math1, math2) first due to high compute cost.

set -o pipefail

# ── Parse arguments ───────────────────────────────────────────────────────────

GPU=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; echo "Usage: $0 [--gpu 6]"; exit 1 ;;
    esac
done

if [ -n "$GPU" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
    echo "Using GPU: $GPU"
else
    echo "Using GPU: auto"
fi

cd "$(dirname "$0")/analysis"

DATASETS="math1 math2"
MODELS="mirt,neuralcdm"

SUCCEEDED=0
FAILED=0
TOTAL=0

run_cmd() {
    local desc="$1"
    shift
    TOTAL=$((TOTAL + 1))
    echo ""
    echo "================================================================"
    echo "[$TOTAL] $desc"
    echo "================================================================"
    local start=$(date +%s)

    "$@"
    local status=$?

    local elapsed=$(( $(date +%s) - start ))
    if [ $status -eq 0 ]; then
        echo "[OK] $desc (${elapsed}s)"
        SUCCEEDED=$((SUCCEEDED + 1))
    else
        echo "[FAIL] $desc (exit code $status, ${elapsed}s)"
        FAILED=$((FAILED + 1))
    fi
    return $status
}

# ── Data Scaling (5 ratios × N models per dataset) ────────────────────────────

for ds in $DATASETS; do
    run_cmd "Data Scaling / $ds" \
        python data_scaling.py --dataset "$ds" --models "$MODELS" \
        --ratios 0.2,0.4,0.6,0.8,1.0
done

# ── Q-Matrix Robustness (baseline + 4 noise rates × N models per dataset) ────

for ds in $DATASETS; do
    run_cmd "Q-Matrix Robustness / $ds" \
        python qmatrix_robustness.py --dataset "$ds" --models "$MODELS" \
        --noise_rates 0.05,0.1,0.2,0.3
done

# ── Summary ───────────────────────────────────────────────────────────────────

echo ""
echo "================================================================"
echo "DONE: $SUCCEEDED succeeded, $FAILED failed (out of $TOTAL)"
echo "================================================================"
echo ""
echo "Output saved to:"
for name in data_scaling qmatrix_robustness; do
    dir="outputs/$name"
    if [ -d "$dir" ]; then
        count=$(ls "$dir"/*.pdf 2>/dev/null | wc -l)
        echo "  $dir — ${count} PDF(s)"
    fi
done

exit $FAILED
