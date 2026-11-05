# pyCD: A Unified Benchmark for Reliable Evaluation of Cognitive Diagnosis Models

[![Documentation](https://readthedocs.org/projects/pycd/badge/?version=latest)](https://pycd.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

pyCD is a benchmark and PyTorch library for **cognitive diagnosis (CD)** models in
intelligent education. It provides unified data preprocessing, a common model interface,
a shared training and evaluation pipeline, and a fixed reporting protocol so that CD models
can be compared fairly across datasets. Besides response-prediction metrics, it evaluates
the knowledge-concept (KC) level mastery estimates of each model with the Degree of
Agreement (DOA).

**Documentation:** <https://pycd.io> · **Paper:** *pyCD: A Unified Benchmark for Reliable
Evaluation of Cognitive Diagnosis Models*, NeurIPS 2026 Evaluations & Datasets Track

<p align="center">
  <img src="docs/_static/pycd_overview.png" alt="pyCD pipeline: data, models, tuning on validation data, selection and reporting" width="100%">
</p>

## Features

- **12 models**: DINA, IRT and MIRT (psychometric); NeuralCDM, KaNCD, KSCD and KAN2CD
  (neural); RCD, ORCDF, ICDM, DisenGCD and RMCD (graph-based).
- **7 datasets** with preprocessing scripts and a unified format: FrcSub, Math1, Math2,
  ASSISTments 2009, ASSISTments 2012, Junyi and XES3G5M.
- **Metrics**: AUC, accuracy, RMSE and degree of agreement (DOA).
- **Reproducible protocol**: 5-fold cross-validation with a shared test set,
  hyper-parameter search with W&B sweeps, and run selection by validation AUC only.

## Installation

Requires Python ≥ 3.8 and PyTorch ≥ 1.7.

```bash
git clone https://github.com/lycyhrc/PYCD.git
cd PYCD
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

For other datasets, download the raw data from
[Google Drive](https://drive.google.com/drive/folders/1DvJBvYTXmnjl6IeavQ0at1S5FSmTXfDL?usp=sharing),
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
| RCD | Gao et al., SIGIR 2021 |
| ICDM | Liu et al., WWW 2024 |
| ORCDF | Qian et al., KDD 2024 |
| DisenGCD | Yang et al., NeurIPS 2024 |
| KAN2CD | Yang et al., IJCAI 2025 |
| RMCD | Qu et al., IJCAI 2026 |

Full references and model options: [Models](https://pycd.io/en/latest/models/overview.html).

## Benchmark results

Results are reported as the mean and standard deviation over 5 folds of the test metrics of
the runs with the best validation AUC (see the
[evaluation protocol](https://pycd.io/en/latest/benchmark/protocol.html)).

<!-- TODO(release): replace with the Google Drive link of the uploaded results. -->
**Results download: link will be added with the release.**

## Benchmark workflow

Test results are never used to choose a model:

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
PYCD/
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
