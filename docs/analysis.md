# Analysis scripts

`examples/analysis/` contains post-hoc analyses used in the benchmark study. They need the
`analysis` extra (`matplotlib`).

| Script | Analysis |
|---|---|
| `sparsity_analysis.py` | Data sparsity / cold start: metrics grouped by the number of training interactions of each test user and question |
| `diagnostic_validity.py` | Diagnostic feedback validity: per-student Kendall's τ between predicted concept mastery and observed concept-level correctness, stratified by ability |
| `qmatrix_robustness.py` | Q-matrix robustness: retrains models with 5/10/20/30% of Q-matrix entries flipped |

Common options:

```text
--datasets   comma-separated datasets, e.g. math1,math2,assist2009 (or --dataset all)
--models     default models plus per-dataset overrides,
             e.g. "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm"
--folds      comma-separated folds (default 0)
--results_dir  directory with {dataset}/{model}/fold_{k}/ run outputs
               (default examples/results/)
```

Example:

```bash
cd examples/analysis
python sparsity_analysis.py --datasets math1,math2,assist2009 \
    --models "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm"
```

Figures and tables are written to `examples/analysis/outputs/<analysis>/`.

`examples/run_all_training.sh` trains the models used in the analyses (fold 0, best
hyper-parameters), `examples/run_all_analysis.sh` runs the sparsity and validity
analyses, and `examples/run_retraining_analysis.sh` runs the Q-matrix robustness analysis.
