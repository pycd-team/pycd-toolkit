# Selecting and reporting results

By default `examples/select_and_report.py` scans local runs under
`examples/model_save/` and applies the {doc}`protocol`. This works without
a tracking SDK, including when training with `--use_wandb 0`. To query
W&B instead, supply `--project`.

## Local experiments

From the repository root, build a report for existing training runs with
`python examples/select_and_report.py --out_dir examples/selection`.
Open `examples/selection/report.html` directly in a browser. Choose a
model and dataset if there are several, then select a fold to inspect
validation AUC, training loss, learning rate and the parameters of both
the selected run and a comparison run. The report embeds these data
and contains no individual predictions or checkpoints.

Use a fresh output directory for each grid.
The default model is NeuralCDM and the default dataset is Math1. The first
command runs all combinations across five folds, then writes the report.
The second rebuilds it from those runs without training.

```bash
python examples/local_benchmark.py --grid '{"lr":[0.001,0.005]}' --out_dir examples/results/math1
python examples/select_and_report.py --runs_dir examples/results/math1/runs \
    --out_dir examples/results/math1 --require_complete
```

The grid runs sequentially and uses no external service. It enumerates the
given candidates, so the budget is five times the product of the list lengths.
Pick a different model or dataset with `--model` and `--dataset`. Use its
`example_<model>.py --help` to find valid grid keys. Pass numeric flags as
`0` or `1`. Omit `--grid` to run one default configuration across five folds.
W&B sweeps remain available for hosted Bayesian search.

Each training run saves its arguments in `params.json`, one row per epoch
in `history.jsonl` and its validation result in `validation.json`. The last
file is written only after successful completion. Local selection ignores
unfinished runs and evaluation-only directories. Keep different experiments
in separate directories and point `--runs_dir` at the desired one.

Use `--include_legacy` for older training runs with `params.json`, `model.pth`
and `test_metrics.json`. The legacy reader extracts only the best validation
AUC and epoch from the combined metrics file for ranking. A missing history
produces an empty chart. Original experiment files are left untouched.

## W&B experiments

Install the optional SDK and log in as described in {doc}`sweeps`.
Use a separate output directory for the W&B tables.

```bash
cd examples
python select_and_report.py --project "$WANDB_ENTITY/$WANDB_PROJECT" \
    --datasets math1 --models neuralcdm \
    --protocol per_fold --require_complete --out_dir results/online
```

## Selection options

| Option | Description |
|---|---|
| `--runs_dir` | Read a tree of local training runs |
| `--include_legacy` | Also consider historical local runs without a validation file |
| `--project` | Query a W&B project such as `entity/pycd-experiments` |
| `--datasets` | Comma-separated dataset filter |
| `--models` | Comma-separated model filter |
| `--protocol` | `per_fold` (default) or `mean_over_folds` |
| `--require_complete` | Stop before writing reports if selection is empty, a fold (0–4) is missing or a test metric is unavailable |
| `--out_dir` | Output directory (default `selection`) |
| `--path_map` | `OLD=NEW` prefix replacement for the runs' `exp_dir` if `model_save/` was moved; repeatable |

For W&B, run selection on the machine that holds the local test files or
use `--path_map` to locate moved files. For local runs, pass the new folder
directly to `--runs_dir`.

## Notebook

`examples/selection_report.ipynb` runs the same selection (it calls `run_selection` and
`write_outputs` from the script) and shows the results interactively: one mean ± std table
per metric, the selected runs with their hyper-parameters, the spread across folds, and
checks for excluded runs, missing test metrics and incomplete folds. Set `FROM_CSV = True`
to view an existing output directory without W&B access. It needs `jupyter`, `pandas` and
`matplotlib`. From the repository root, run

```bash
python -m pip install -e ".[analysis]" jupyter
cd examples
jupyter notebook selection_report.ipynb
```

For the grid above, set `FROM_CSV = True` and `OUT_DIR = "results/math1"`.
To repeat selection from the original runs, use `FROM_CSV = False`,
`RUNS_DIR = "results/math1/runs"` and the same output directory.

## Eligible runs

For W&B, only runs in state `finished` that have a validation score are considered. Runs created before `best_valid_auc` was logged are scored by the maximum of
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
| `report.html` | Standalone interactive report with embedded data and no network dependencies (local selection) |
| `selected_runs.csv` | The selected run for every (dataset, model, fold) |
| `summary.csv` | Mean and standard deviation of the test metrics over folds |
| `excluded_runs.csv` | Runs that were not eligible, with the reason |
| `selection_meta.json` | Project, protocol, run counts and any path mappings |
