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
- **Local experiments** save per-epoch metrics, checkpoints and test predictions.
  Compare runs in a standalone HTML report or use the CSV files in a notebook.
- **Five-fold evaluation** uses a shared test set and selects checkpoints by
  validation AUC. Run a local grid or opt into [W&B sweeps](docs/benchmark/sweeps.md).

## Quickstart

**pyCD runs locally by default.** NeuralCDM and the Math1 sample are ready to
use after installation. Training, parameter selection and the HTML report work
offline without an account. Run the commands below in one Bash session.

### 1. Install pyCD

Start with Python 3.12 on Linux. The example uses CPU PyTorch. For GPU training,
install a [compatible PyTorch build](https://pytorch.org/get-started/locally/)
in place of the CPU command. To try a development branch, add `--branch <branch>`
to `git clone`.

```bash
git clone https://github.com/pycd-team/pycd-toolkit.git
cd pycd-toolkit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip check
```

### 2. Train, test and open the report

```bash
python examples/example_neuralcdm.py
python examples/select_and_report.py --out_dir examples/selection
```

The first command trains on Math1, restores the checkpoint with the highest
validation AUC on fold 0 and prints `Fold 0 Test AUC` with the test metrics.
The second reads completed runs in `examples/model_save/`.

Open **`examples/selection/report.html`** in a browser. The curves show
validation AUC, training loss and learning rate. The file contains its data
and works without a web server. A single fold shows one test score per metric.

To repeat the test without retraining, use the checkpoint from the first run.
If you have multiple runs, set `RUN_DIR` to the directory you want to evaluate.

```bash
RUN_DIR=$(dirname "$(find examples/model_save/neuralcdm -name model.pth -print -quit)")
python examples/predict.py --exp_dir "$RUN_DIR"
```

### 3. Compare two learning rates across five folds

This optional grid runs ten training jobs in sequence and builds a separate
report. Use a new output directory for each grid.

```bash
python examples/local_benchmark.py --model neuralcdm --dataset math1 \
    --grid '{"lr":[0.001,0.005],"seed":[42],"hidden_dims1":[128],"hidden_dims2":[64],"dropout1":[0.0],"dropout2":[0.0]}' \
    --out_dir examples/results/math1
```

Open **`examples/results/math1/report.html`**. Select a fold to compare the
two learning rates and inspect the selected epoch. By default, the highest
validation AUC wins in each fold. Only the selected runs contribute test scores.

| File in `examples/results/math1/` | Contents |
|---|---|
| `summary.csv` | Mean and sample standard deviation across folds |
| `selected_runs.csv` | Selected parameters, epoch and scores per fold |
| `runs/` | Each run's parameters, epoch history, validation result, checkpoint, test metrics and predictions |

To rebuild the report from these runs, run

```bash
python examples/select_and_report.py --runs_dir examples/results/math1/runs \
    --out_dir examples/results/math1 --require_complete
```

For further analysis, open [selection_report.ipynb](examples/selection_report.ipynb)
in `examples/`, set `FROM_CSV = True` and `OUT_DIR = "results/math1"`, and run all
cells. See the [reporting guide](docs/benchmark/reporting.md) for dependencies,
older run directories and alternative selection protocols.

## Optional W&B tracking and sweeps

Every model example uses local logging unless you pass `--use_wandb 1`.
To try [Weights & Biases](https://wandb.ai) locally, run

```bash
python -m pip install -e ".[wandb]"
WANDB_MODE=offline WANDB_PROJECT=pycd-quickstart python examples/example_neuralcdm.py \
    --use_wandb 1 --log_test 0
```

The SDK writes to `wandb/offline-run-*/`. pyCD still saves the same local files.
Test results stay local by default. For online logging, log in with
`wandb login --verify` and omit `WANDB_MODE=offline`.

The [W&B sweep guide](docs/benchmark/sweeps.md) covers hosted Bayesian search,
login, budgets and agents. To select runs from W&B, pass
`--project entity/project` to `examples/select_and_report.py` on the machine
that holds the local test files. See the [evaluation protocol](docs/benchmark/protocol.md)
for the selection rules.

## Other datasets and dependencies

For datasets that need preprocessing, download the raw data from
[Google Drive](https://drive.google.com/drive/folders/1XM5M2XhZ3mXNH89RRqY0TfkoRufQEdOy?usp=sharing)
and place it under `data/<dataset>/`. For example, to prepare ASSISTments 2009, run

```bash
cd examples
python data_preprocess.py --dataset_name assist2009 --min_seq_len 15
python example_neuralcdm.py --dataset assist2009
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
| CSCD | [Model and training](docs/models/overview.md#cscd) · [A matrices](docs/datasets/overview.md#cscd-matrices) |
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
the fixed folds and the SACD and H2CD embeddings. Skip preprocessing.

For CSCD, download [CSCD_matrices.zip from Google Drive](https://drive.google.com/drive/folders/1xv4UtvIujhW3eU4yiHv_3SFtPWQMQ0_J?usp=sharing)
and extract it at the repository root after the dataset bundle. Check that
`data/<dataset>/cscd_embeddings.npz` exists before training. See the
[CSCD guide](docs/reproduction.md#cscd) for the dataset names used in the paper.

Save the model CSV from **Best Hyper Results** in `params/`. Run the command
for your model from the repository root to train offline from scratch.

For CSCD on Grade3, after extracting `Grade3.zip` and `CSCD_matrices.zip`, run

```bash
python examples/reproduce_math.py --model cscd --dataset Grade3 \
    --params_csv params/cscd.csv --out_dir examples/model_save/reproduction
```

For SACD or H2CD, extract `Grade3.zip` and choose one of the following commands.

```bash
python examples/reproduce_math.py --model sacd --dataset Grade3 \
    --params_csv params/sacd.csv --out_dir examples/model_save/reproduction

python examples/reproduce_math.py --model h2cd --dataset Grade3 \
    --params_csv params/h2cd.csv --out_dir examples/model_save/reproduction
```

Append `--fold 0` for a single fold. The [reproduction guide](docs/reproduction.md)
describes the CSV columns, training settings and outputs. The historical SACD
and H2CD tables use parameters selected by per-fold test AUC. Use validation AUC
for new benchmarks.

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
