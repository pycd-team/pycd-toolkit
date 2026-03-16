#!/bin/bash
# Run post-hoc analysis scripts on trained model results
# Usage: cd examples && bash run_all_analysis.sh
#
# Prerequisites: run run_all_training.sh first to generate artifacts in results/
#
# Analyses:
#   1. Data Sparsity / Cold-Start — AUC by user/question interaction count
#   2. Diagnostic Feedback Validity — Kendall τ between predicted mastery and actual correctness
#
# Each script produces consolidated figures with one subplot per dataset.
# Output: examples/analysis/outputs/{analysis_name}/*.{pdf,png,csv}

set -o pipefail
cd "$(dirname "$0")/analysis"

DATASETS="math1,math2,assist2009"
# Default models + math2-specific override (IRT instead of MIRT)
MODELS="mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm"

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

# ── 1. Data Sparsity / Cold-Start Analysis ────────────────────────────────────

run_cmd "Sparsity (all datasets)" \
    python sparsity_analysis.py --datasets "$DATASETS" --models "$MODELS"

# ── 2. Diagnostic Feedback Validity ───────────────────────────────────────────

run_cmd "Diagnostic Validity (all datasets)" \
    python diagnostic_validity.py --datasets "$DATASETS" --models "$MODELS"

# ── Summary ───────────────────────────────────────────────────────────────────

echo ""
echo "================================================================"
echo "DONE: $SUCCEEDED succeeded, $FAILED failed (out of $TOTAL)"
echo "================================================================"
echo ""
echo "Output saved to: examples/analysis/outputs/"
ls -d outputs/*/ 2>/dev/null | while read dir; do
    count=$(ls "$dir"/*.pdf 2>/dev/null | wc -l)
    echo "  $dir — ${count} PDF(s)"
done
echo ""
echo "NOTE: Q-Matrix Robustness requires retraining."
echo "Run separately: bash run_retraining_analysis.sh [--gpu N]"

exit $FAILED
