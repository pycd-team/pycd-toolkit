# Selecting and reporting results

`examples/select_and_report.py` reads the runs of a W&B project, selects runs by
validation AUC according to the {doc}`protocol`, and writes the report.

```bash
cd examples
python select_and_report.py --project <entity>/<project> \
    --datasets math1 --models neuralcdm \
    --protocol per_fold --require_complete --out_dir selection
```

| Option | Description |
|---|---|
| `--project` | W&B path, e.g. `entity/pycd-experiments` (required) |
| `--datasets` | Comma-separated dataset filter |
| `--models` | Comma-separated model filter |
| `--protocol` | `per_fold` (default) or `mean_over_folds` |
| `--require_complete` | Stop before writing reports if selection is empty, a fold (0–4) is missing or a test metric is unavailable |
| `--out_dir` | Output directory (default `selection`) |
| `--path_map` | `OLD=NEW` prefix replacement for the runs' `exp_dir` if `model_save/` was moved; repeatable |

Run it on the machine that holds `examples/model_save/` (or pass `--path_map`).

## Notebook

`examples/selection_report.ipynb` runs the same selection (it calls `run_selection` and
`write_outputs` from the script) and shows the results interactively: one mean ± std table
per metric, the selected runs with their hyper-parameters, the spread across folds, and
checks for excluded runs, missing test metrics and incomplete folds. Set `FROM_CSV = True`
to view an existing output directory without W&B access. It needs `jupyter`, `pandas` and
`matplotlib`. The selection rule itself is maintained only in the script.

## Eligible runs

Only runs in state `finished` that have a validation score are considered. Runs created before `best_valid_auc` was logged are scored by the maximum of
their per-epoch `val_metric` / `valid_auc` / `val_auc` history; the summary value of those
keys is the last epoch, not the tested checkpoint, and is never used.

## Test metrics

Test metrics are attached only **after** selection, so they cannot influence it. For each
selected run the script reads `<exp_dir>/test_metrics.json`, written by the training script.
Older runs that sent `test_auc` to W&B fall back to the W&B summary. The `test_source`
column of `selected_runs.csv` says which was used (`local`, `wandb` or `missing`); runs with
missing test metrics produce a warning by default. Use `--require_complete` for a full five-fold report.

## Outputs

| File | Content |
|---|---|
| `selected_runs.csv` | The selected run for every (dataset, model, fold) |
| `summary.csv` | Mean and standard deviation of the test metrics over folds |
| `excluded_runs.csv` | Runs that were not eligible, with the reason |
| `selection_meta.json` | Project, protocol, run counts and any path mappings |
