# Optional W&B sweeps

For a local five-fold grid and an offline HTML report, see {doc}`reporting`.

The default experiment runs NeuralCDM on the bundled Math1 data. It creates
one [W&B sweep](https://docs.wandb.ai/models/sweeps) per fold, with a budget
of one trial each. Use a larger budget for hyper-parameter selection.

## Installation and login

In your activated environment, start at the repository root.

```bash
python -m pip install -e ".[wandb]"
wandb login --verify
read -r -p 'W&B username or team: ' WANDB_ENTITY
export WANDB_ENTITY
export WANDB_PROJECT="pycd-math1-$(date +%Y%m%d-%H%M%S)"
cd examples
```

Enter your API key at the W&B prompt. On a headless worker, inject
`WANDB_API_KEY` through your secret manager into both the creation and agent
processes. Keep credentials out of project files, command arguments and logs.
Remove any credentials saved in older launch scripts and rotate exposed keys.

Use an entity that can create projects and a fresh project name for each
experiment. The report considers all matching runs in the project.

## Create and run sweeps

Run the remaining commands from `examples/` in the same terminal.

```bash
bash start_sweep.sh && bash run_agents.sh
```

`start_sweep.sh` checks the template, dataset files and W&B login before
creating sweeps. It saves the generated configurations in `all_sweeps/`,
the W&B sweep paths in `sweep_ids.txt` and the agent commands in
`run_agents.sh`. Each agent uses the current device settings and finishes
before the next starts. The terminal shows the training logs.

| Variable | Default | Effect |
|---|---|---|
| `MODEL_NAME` | `neuralcdm` | Selects `seedwandb/<model>.yaml` |
| `DATASET` | `math1` | Reads prepared files from `../data/<dataset>/` |
| `FOLDS` | `0,1,2,3,4` | Chooses a separate sweep for each listed fold |
| `RUN_CAP` | `1` | Limits the number of trials per sweep |
| `GPU_IDS` | unset | Optional comma-separated GPU numbers, one agent at a time per GPU |
| `WANDB_ENTITY` | W&B default entity | Selects a username or team |
| `WANDB_PROJECT` | `pycd-experiments` | Selects the sweep project |

For example, the following commands create a new experiment with up to ten
trials per fold and distribute the five folds across two GPUs.

```bash
export WANDB_PROJECT="pycd-math1-search-$(date +%Y%m%d-%H%M%S)"
RUN_CAP=10 GPU_IDS=0,1 bash start_sweep.sh && bash run_agents.sh
```

Use the same search budget for each model in a comparison. For other datasets,
see {doc}`../datasets/preprocessing` and {doc}`../datasets/overview`.
SACD and H2CD require the corresponding embedding file. CSCD requires the
[exercise-level skill matrix](../datasets/overview.md#cscd-matrices) for the selected dataset.

## Select runs and check the report

Each sweep maximizes `best_valid_auc`. The generated configurations set
`use_wandb=1` and `log_test=0`. Test metrics stay in the local
`model_save/<model>/<run>/test_metrics.json` file. Run selection on the machine
with these files after all agents finish.

```bash
python select_and_report.py --project "$WANDB_ENTITY/$WANDB_PROJECT" \
    --protocol per_fold --require_complete --out_dir selection
```

Check `selection/summary.csv` for five folds. An agent can finish even if a
training process failed. If a fold is missing, check the agent output and the
run state in W&B. If a run directory moved, use `--path_map` as described in
{doc}`reporting`. For an intentional subset of folds, omit `--require_complete`.

## Working offline

To check tracking locally, run a single experiment with
`WANDB_MODE=offline python example_neuralcdm.py --use_wandb 1 --log_test 0`.
The SDK stores the run under `wandb/offline-run-*/`. Sweep coordination and
`select_and_report.py --project` require a connection to the W&B service.
Omit `--project` to use the local training files and generate `selection/report.html`.

To inspect configurations before creating anything online, run
`python generate_sweeps.py --run_cap 1`. This writes the YAML files and an
`all_start.sh` script for manual creation with the W&B CLI. Use either manual
creation or `start_sweep.sh` for a given experiment. Running both creates
duplicate sweeps.
