# Selecting and reporting results

`examples/select_and_report.py` reads the runs of a W&B project, selects runs by
validation AUC according to the {doc}`protocol`, and writes the report.

```bash
cd examples
python select_and_report.py --project <entity>/<project> \
    --datasets assist2009,math1 --models irt,mirt,neuralcdm \
    --protocol per_fold --out_dir selection
```

| Option | Description |
|---|---|
| `--project` | W&B path, e.g. `entity/pycd-experiments` (required) |
| `--datasets` | Comma-separated dataset filter |
| `--models` | Comma-separated model filter |
| `--protocol` | `per_fold` (default) or `mean_over_folds` |
| `--out_dir` | Output directory (default `selection`) |

## Eligible runs

Only runs in state `finished` that have both a validation score and `test_auc` are
considered. Runs created before `best_valid_auc` was logged are scored by the maximum of
their per-epoch `val_metric` / `valid_auc` / `val_auc` history; the summary value of those
keys is the last epoch, not the tested checkpoint, and is never used.

## Outputs

| File | Content |
|---|---|
| `selected_runs.csv` | The selected run for every (dataset, model, fold) |
| `summary.csv` | Mean and standard deviation of the test metrics over folds |
| `excluded_runs.csv` | Runs that were not eligible, with the reason |
| `selection_meta.json` | Protocol, filters and time of the selection |
