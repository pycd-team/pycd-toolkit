# pyCD

[![Documentation](https://img.shields.io/badge/docs-pycd.io-blue.svg)](https://pycd.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

pyCD is a benchmark and PyTorch library for **cognitive diagnosis (CD)** models in
intelligent education. It provides unified data preprocessing, a common model interface,
a shared training and evaluation pipeline, and a fixed reporting protocol so that CD models
can be compared fairly across datasets. Besides response-prediction metrics, it evaluates
the knowledge-concept (KC) level mastery estimates of each model with the Degree of
Agreement (DOA).

<p align="center">
  <img src="docs/_static/pycd_overview.png" alt="pyCD pipeline: data, models, tuning on validation data, selection and reporting" width="100%">
</p>

## Features

- Psychometric, neural and graph-based [cognitive diagnosis models](#models).
- **10 datasets** including 7 with preprocessing scripts (FrcSub, Math1, Math2,
  ASSISTments 2009, ASSISTments 2012, Junyi and XES3G5M) and 3 with fixed splits
  and embeddings (Grade3, MidMath and Math50k).
- **Metrics**: AUC, accuracy, RMSE and degree of agreement (DOA).
- **Reproducible protocol**: 5-fold cross-validation with a shared test set,
  hyper-parameter search with W&B sweeps, and run selection by validation AUC only.

## Quickstart

Follow the three steps in the same Bash session. **Step 1 is a complete local
train–test run.** Steps 2 and 3 are optional. The examples use NeuralCDM and the
Math1 data included in the repository.

### 1. Train and test locally

Start with Python 3.12 on Linux. The commands below install a CPU build of
PyTorch. For GPU training, install a [compatible PyTorch build](https://pytorch.org/get-started/locally/)
in place of the CPU command.

```bash
git clone https://github.com/pycd-team/pycd-toolkit.git
cd pycd-toolkit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip check
python examples/example_neuralcdm.py --dataset math1 --fold 0 --use_wandb 0
```

Look for `Fold 0 Test AUC`. The script restores the checkpoint with the best
validation AUC before testing. The run directory printed by `Model save to`
contains `params.json`, `model.pth`, `test_metrics.json` and `test_predictions.txt`.

To repeat just the test on a fresh checkout, run the following commands.
If you have trained more than once, set `RUN_DIR` to the desired run directory.

```bash
RUN_DIR=$(dirname "$(find examples/model_save/neuralcdm -name model.pth -print -quit)")
python examples/predict.py --exp_dir "$RUN_DIR"
```

### 2. Track one run with W&B

From the repository root, install the optional [Weights & Biases](https://wandb.ai)
integration and try local logging without an account. The offline setting applies
only to this command.

```bash
python -m pip install -e ".[wandb]"
WANDB_MODE=offline WANDB_PROJECT=pycd-quickstart python examples/example_neuralcdm.py \
    --dataset math1 --fold 0 --use_wandb 1 --log_test 0
```

Check `wandb/offline-run-*/` and the `wandb_run_id` in the new `test_metrics.json`.
W&B records `best_valid_auc`, `best_epoch` and the checkpoint path. Test scores
stay local. To track a standalone run online, log in as in step 3 and omit
`WANDB_MODE=offline`.

### 3. Run a five-fold W&B sweep and report the results

This step requires an online W&B account. Log in at the prompt and enter your
username or a team where you can create projects. Use a fresh project to keep
earlier runs out of the report. The scripts use W&B's saved login.

```bash
wandb login --verify
read -r -p 'W&B username or team: ' WANDB_ENTITY
export WANDB_ENTITY
export WANDB_PROJECT="pycd-math1-$(date +%Y%m%d-%H%M%S)"
cd examples
bash start_sweep.sh && bash run_agents.sh
python select_and_report.py --project "$WANDB_ENTITY/$WANDB_PROJECT" \
    --protocol per_fold --require_complete --out_dir selection
```

The launcher creates one sweep for each fold (0–4). By default, the agents run
in sequence with **one trial per fold**. This checks the workflow. For a larger
search, set `RUN_CAP` before creating the sweeps. Wait for the agents to finish
and run selection on the machine that holds `model_save/`.

Selection ranks runs by validation AUC, then reads the selected runs' local test
metrics. `selection/selected_runs.csv` lists the five runs and their parameters.
`selection/summary.csv` gives the mean and standard deviation across folds.
`--require_complete` stops the report if any fold or test metric is missing.

See the [sweep settings](docs/benchmark/sweeps.md), [evaluation protocol](docs/benchmark/protocol.md)
and [reporting guide](docs/benchmark/reporting.md) for larger experiments.
The remaining commands in this README start at the repository root.

## Other datasets and dependencies

For datasets that need preprocessing, download the raw data from
[Google Drive](https://drive.google.com/drive/folders/1XM5M2XhZ3mXNH89RRqY0TfkoRufQEdOy?usp=sharing)
and place it under `data/<dataset>/`. For example, to prepare ASSISTments 2009, run

```bash
cd examples
python data_preprocess.py --dataset_name assist2009 --min_seq_len 15
python example_neuralcdm.py --dataset assist2009 --use_wandb 0
```

The package requires Python ≥ 3.8 and PyTorch ≥ 1.7. See [Installation](docs/getting_started/installation.md)
for the optional `graph`, `pyg`, `wandb` and `analysis` extras.

## Models

| Model | Reference |
|---|---|
| IRT | Lord, 1980 |
| MIRT | Reckase, 2009 |
| DINA | de la Torre, JEBS 2009 |
| NeuralCDM | Wang et al., AAAI 2020 |
| KaNCD | Wang et al., IEEE TKDE 2022 |
| KSCD | Ma et al., CIKM 2022 |
| SACD | [Question and concept alignment](docs/models/overview.md#sacd) |
| RCD | Gao et al., SIGIR 2021 |
| ICDM | Liu et al., WWW 2024 |
| ORCDF | Qian et al., KDD 2024 |
| DisenGCD | Yang et al., NeurIPS 2024 |
| KAN2CD | Yang et al., IJCAI 2025 |
| RMCD | Qu et al., IJCAI 2026 |
| H2CD | [Question and student–question hypergraphs](docs/models/overview.md#h2cd) |

Full references and model options: [Models](https://pycd.io/en/latest/models/overview.html).

## Benchmark results

Results are reported as the mean and standard deviation over 5 folds of the test metrics of
the runs with the best validation AUC (see the
[evaluation protocol](https://pycd.io/en/latest/benchmark/protocol.html)).

Download [**Best Hyper Results** from Google Drive](https://drive.google.com/drive/folders/105MG59zkEiRyiidJQiAfnj8CqKEi_75M?usp=sharing).

## Math datasets with fixed splits

Download one [math dataset bundle on Google Drive](https://drive.google.com/drive/folders/1yx3BLDg3Fu8QhKaLLwA0VBVRcsTrWJT4?usp=sharing)
per dataset. Pick `Grade3.zip` (G3), `MidMath.zip` (G4–5) or `Math50k.zip` (G7).
Extract it at the repository root.
Each [data bundle](docs/datasets/overview.md#math-datasets-with-fixed-splits) includes
the fixed folds and the embeddings. Skip preprocessing.

Save the model CSV from **Best Hyper Results** in `params/`. Run from the
repository root to train offline from scratch, with no pretrained weights.

```bash
unzip Grade3.zip
python examples/reproduce_math.py --model sacd --dataset Grade3 \
    --params_csv params/sacd.csv --out_dir examples/model_save/reproduction

python examples/reproduce_math.py --model h2cd --dataset Grade3 \
    --params_csv params/h2cd.csv --out_dir examples/model_save/reproduction
```

Append `--fold 0` for a single fold. The [reproduction guide](docs/reproduction.md)
describes the CSV columns, training settings and outputs. The historical tables
use parameters selected by per-fold test AUC. Use validation AUC for new benchmarks.

## Project structure

```text
pycd-toolkit/
├── pycd/                 # Core package
│   ├── models/           # Model implementations and create_model factory
│   ├── data/             # Datasets, data loaders and graph construction
│   ├── train/            # Trainer
│   ├── evaluate/         # Metrics (AUC, ACC, RMSE, DOA)
│   ├── preprocess/       # Dataset-specific preprocessing and fold splitting
│   └── utils/
├── examples/             # Training scripts, sweeps, result selection, analyses
├── configs/              # Dataset statistics (data_config.json)
├── data/math1/           # Sample dataset; other datasets go under data/<name>/
├── reproduction/legacy/  # Optional tools for reproducing historical checkpoints
├── docs/                 # Documentation (Read the Docs)
└── tests/
```

## Citation

If you use pyCD in your research, please cite:

```bibtex
@inproceedings{bai2026pycd,
  title     = {{pyCD}: A Unified Benchmark for Reliable Evaluation of Cognitive Diagnosis Models},
  author    = {Bai, Youheng and Li, Xueyi and Cheng, Tengteng and Hou, Mingliang and
               Guo, Teng and Zheng, Jiaqi and Liu, Zitao},
  booktitle = {Proceedings of the 40th Annual Conference on Neural Information Processing Systems},
  address   = {Sydney, Australia},
  year      = {2026},
  month     = {December}
}
```

## License

pyCD is released under the [MIT License](LICENSE).
