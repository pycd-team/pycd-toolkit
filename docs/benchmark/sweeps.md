# Hyper-parameter sweeps

pyCD uses [Weights & Biases sweeps](https://docs.wandb.ai/guides/sweeps) for
hyper-parameter search. Install the `wandb` extra first (`pip install -e ".[wandb]"`).

## Credentials

Either export `WANDB_API_KEY`, or create `configs/wandb.json` (ignored by git):

```json
{
  "uid": "<wandb user or entity>",
  "api_key": "<wandb API key>"
}
```

## Sweep configurations

`examples/seedwandb/<model>.yaml` defines the search space of each model. All
configurations maximise `best_valid_auc` and search over `fold` (0-4) and `seed`
(42, 3407). For example, `neuralcdm.yaml`:

```yaml
program: example_neuralcdm.py
method: bayes
metric:
  goal: maximize
  name: best_valid_auc
parameters:
  hidden_dims1: {values: [128, 256, 512]}
  hidden_dims2: {values: [64, 128, 256]}
  dropout1: {values: [0.0, 0.05, 0.1, 0.2, 0.3]}
  lr: {values: [5e-3, 3e-3, 1e-3, 5e-4, 3e-4, 1e-4, 5e-5, 1e-5]}
  batch_size: {values: [32, 64, 128, 256]}
  fold: {values: [0, 1, 2, 3, 4]}
  seed: {values: [42, 3407]}
  log_test: {value: 0}
```

`log_test: 0` keeps test metrics out of W&B during tuning; they are saved to
`examples/model_save/<model>/<run>/test_metrics.json` and read later by
`select_and_report.py` ({doc}`reporting`).

## Creating and running sweeps

`examples/start_sweep.sh` automates the workflow. Edit the variables at its top
(`PROJECT_NAME`, `MODEL_NAME`, `DATASET`, `FOLDS`, `GPU_IDS`) and run it from
`examples/`:

```bash
cd examples
bash start_sweep.sh
```

The script:

1. runs `generate_sweeps.py` to write one sweep configuration per fold into
   `all_sweeps/` and the corresponding `wandb sweep` commands into `all_start.sh`;
2. creates the sweeps and collects their ids in `sweep_ids.txt`;
3. writes `run_agents.sh`, which starts one `wandb agent` per sweep on the given GPUs.

Start the agents with:

```bash
bash run_agents.sh
```

Agent output goes to `wandb_agents.log`.

Use `generate_sweeps.py --run_cap N` to give every model the same search budget.
