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

## Installation

Requires Python ≥ 3.8 and PyTorch ≥ 1.7.

```bash
git clone https://github.com/pycd-team/pycd-toolkit.git
cd pycd-toolkit
pip install -e .
```

Optional extras: `graph` (DGL, for ICDM, RCD and DisenGCD), `pyg` (PyTorch Geometric, for
RMCD), `wandb` (sweeps) and `analysis` (plots), e.g. `pip install -e ".[wandb]"`.
See [Installation](https://pycd.io/en/latest/getting_started/installation.html).

## Quickstart

The repository ships with the small Math1 dataset, so you can train a model right away:

```bash
cd examples
python example_neuralcdm.py --dataset math1 --fold 0 --use_wandb 0
```

For datasets that require preprocessing, download the raw data from
[Google Drive](https://drive.google.com/drive/folders/1XM5M2XhZ3mXNH89RRqY0TfkoRufQEdOy?usp=sharing),
place it under `data/<dataset>/`, and preprocess it:

```bash
cd examples
python data_preprocess.py --dataset_name assist2009 --min_seq_len 15
python example_neuralcdm.py --dataset assist2009 --use_wandb 0
```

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

## Benchmark workflow

The benchmark selects models using validation AUC only.

1. **Tune on validation data.** Every model has a W&B sweep in `examples/seedwandb/`
   whose objective is `best_valid_auc`. Test metrics are written to
   `examples/model_save/<model>/<run>/test_metrics.json` and printed in the terminal,
   but not sent to W&B, so runs cannot be sorted by test score.

   ```bash
   cd examples
   bash start_sweep.sh      # creates the sweeps and run_agents.sh
   bash run_agents.sh       # runs the agents
   ```

2. **Select by validation AUC.** On the machine that holds `examples/model_save/`, pick
   the run with the highest `best_valid_auc` for every (dataset, model, fold); only then
   are the selected runs' test metrics read:

   ```bash
   python select_and_report.py --project <entity>/<project> --protocol per_fold --out_dir selection
   ```

3. **Report.** `selection/summary.csv` holds the mean and standard deviation over the 5
   folds; `selection/selected_runs.csv` lists the runs and hyper-parameters behind every
   number. For tables and plots, open `selection_report.ipynb`, which runs the same selection.

To re-evaluate a saved checkpoint without training, run
`python predict.py --exp_dir model_save/<model>/<run>`. Details:
[protocol](https://pycd.io/en/latest/benchmark/protocol.html),
[sweeps](https://pycd.io/en/latest/benchmark/sweeps.html) and
[quickstart](https://pycd.io/en/latest/getting_started/quickstart.html).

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
