#!/bin/bash
# Run all analysis scripts on trained model results
# Usage: cd examples && bash run_all_analysis.sh
#
# Prerequisites: run run_all_training.sh first to generate artifacts in results/
#
# Output: examples/analysis/outputs/{analysis_name}/*.{pdf,png,csv}

set -o pipefail
cd "$(dirname "$0")/analysis"

DATASETS="math1 math2 assist2009"
MODELS="mirt,neuralcdm,icdm"
# math2 uses IRT instead of MIRT
MODELS_MATH2="irt,neuralcdm,icdm"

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

get_models() {
    local ds="$1"
    if [ "$ds" = "math2" ]; then
        echo "$MODELS_MATH2"
    else
        echo "$MODELS"
    fi
}

# ── 1. Sparsity Analysis (事后, 无需重训练) ────────────────────────────────────

for ds in $DATASETS; do
    run_cmd "Sparsity / $ds" \
        python sparsity_analysis.py --dataset "$ds" --models "$(get_models $ds)"
done

# ── 3. Model Agreement (事后, 需要 mastery_matrix) ─────────────────────────────

for ds in $DATASETS; do
    run_cmd "Model Agreement / $ds" \
        python model_agreement.py --dataset "$ds" --models "$(get_models $ds)"
done

# ── 5. Diagnostic Validity (事后, 需要 mastery_matrix) ─────────────────────────

for ds in $DATASETS; do
    run_cmd "Diagnostic Validity / $ds" \
        python diagnostic_validity.py --dataset "$ds" --models "$(get_models $ds)"
done

# ── 6. Concept Discrimination (事后, 需要 mastery_matrix) ──────────────────────

for ds in $DATASETS; do
    run_cmd "Concept Discrimination / $ds" \
        python concept_discrimination.py --dataset "$ds" --models "$(get_models $ds)"
done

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
echo "NOTE: data_scaling and qmatrix_robustness require retraining."
echo "Run them separately if needed:"
echo "  python data_scaling.py --dataset math1 --models mirt,neuralcdm"
echo "  python qmatrix_robustness.py --dataset math1 --models mirt,neuralcdm"

exit $FAILED
