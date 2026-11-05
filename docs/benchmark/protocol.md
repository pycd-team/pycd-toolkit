# Evaluation protocol

pyCD fixes the evaluation protocol so that numbers are comparable across models and
cannot be tuned on the test set.

## Splits

Each dataset has one held-out **test set** and **5 cross-validation folds** over the
remaining interactions (see {doc}`../datasets/preprocessing`). A run trains on four folds
and uses the fifth (`--fold k`) for validation.

## Training and checkpoint selection

During training, the validation AUC is computed after every epoch. The checkpoint with the
best validation AUC is restored and evaluated once on the test set. Each run logs:

- `valid_auc`: validation AUC of the current epoch;
- `best_valid_auc`: best validation AUC so far, i.e. the score of the checkpoint that is
  tested;
- `exp_dir`: the run's local output directory.

The test metrics of that checkpoint (`test_auc`, `test_acc`, `test_rmse`, `test_doa`,
computed from a single inference pass) are written to `<exp_dir>/test_metrics.json`. They
are **not** sent to W&B unless the run is started with `--log_test 1`, and all sweep
configurations set `log_test: 0`. Runs therefore cannot be compared by test score in the
W&B UI while tuning. The test metrics are still printed in the terminal, after the W&B
run has finished so that they are not captured in its logs.

## Metrics

| Metric | Description |
|---|---|
| AUC | Area under the ROC curve of the predicted correctness probability |
| ACC | Accuracy with a 0.5 threshold |
| RMSE | Root mean squared error of the predicted probability |
| DOA | Degree of agreement between predicted concept mastery and observed responses; `NaN` for models without concept-level mastery (e.g. IRT) |

## Model selection

Hyper-parameters, including the random seed, are searched with W&B sweeps whose objective
is `best_valid_auc` ({doc}`sweeps`). The reported run is chosen **by validation AUC only**
with `examples/select_and_report.py` ({doc}`reporting`); test metrics never influence the
choice. The default protocol is `per_fold`:

- for every (dataset, model, fold), select the finished run with the highest
  `best_valid_auc`;
- ties are broken by the earlier creation time, then by run id;
- report the mean and standard deviation of the test metrics of the selected runs over
  the 5 folds.

The standard deviation is the spread across folds, not across seeds. The seed is a search
parameter (values `42` and `3407`) and is selected by validation like any other
hyper-parameter.

The alternative `mean_over_folds` protocol selects one configuration per (dataset, model)
by its mean validation score over all folds.
