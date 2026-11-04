# Models

All models are created by name with `pycd.models.init_model.create_model` and trained
by `examples/wandb_train_test.py`. Each has an `examples/example_<name>.py` script with
default hyper-parameters and an `examples/seedwandb/<name>.yaml` sweep configuration.

| Name (`--model_name`) | Class | Family | Extra dependency |
|---|---|---|---|
| `irt` | {class}`~pycd.models.irt.IRT` | Psychometric | |
| `mirt` | {class}`~pycd.models.mirt.MIRT` | Psychometric | |
| `dina` | {class}`~pycd.models.dina.DINA` | Psychometric | |
| `neuralcdm` | {class}`~pycd.models.neuralcdm.NeuralCDM` | Neural | |
| `kancd` | {class}`~pycd.models.kancd.KaNCD` | Neural | |
| `kscd` | {class}`~pycd.models.kscd.KSCD` | Neural | |
| `kan2cd` | {class}`~pycd.models.kan2cd.KAN2CD` | Neural | |
| `hypercdm` | {class}`~pycd.models.hypercdm.HyperCDM` | Graph | |
| `orcdf` | {class}`~pycd.models.orcdf.ORCDF` | Graph | |
| `rcd` | {class}`~pycd.models.rcd.RCD` | Graph | `graph` |
| `disengcd` | {class}`~pycd.models.disengcd.DisenGCD` | Graph | `graph` |
| `icdm` | {class}`~pycd.models.icdm.ICDM` | Graph | `graph` |
| `rmcd` | {class}`~pycd.models.rmcd.RMCD` | Graph | `pyg` |

KAN2CD and RMCD are available through `create_model` but have no example script or
sweep configuration yet. RMCD callers must provide the training graph as
`args.rmcd_graph`.

## References

- **IRT**: F. M. Lord. *Applications of Item Response Theory to Practical Testing Problems.* 1980.
- **MIRT**: M. D. Reckase. *Multidimensional Item Response Theory.* Springer, 2009.
- **DINA**: J. de la Torre. DINA model and parameter estimation: a didactic. *JEBS*, 2009.
- **NeuralCDM**: F. Wang et al. Neural cognitive diagnosis for intelligent education systems. *AAAI*, 2020.
- **KaNCD**: F. Wang et al. NeuralCD: a general framework for cognitive diagnosis. *IEEE TKDE*, 2022.
- **KSCD**: H. Ma et al. Knowledge-sensed cognitive diagnosis for intelligent education platforms. *CIKM*, 2022.
- **RCD**: W. Gao et al. RCD: relation map driven cognitive diagnosis for intelligent education systems. *SIGIR*, 2021.
- **ICDM**: S. Liu et al. Inductive cognitive diagnosis for fast student learning in web-based intelligent education systems. *WWW*, 2024.
- **HyperCDM**: J. Shen et al. Capturing homogeneous influence among students: hypergraph cognitive diagnosis for intelligent education systems. *KDD*, 2024.
- **ORCDF**: H. Qian et al. ORCDF: an oversmoothing-resistant cognitive diagnosis framework for student learning in online education systems. *KDD*, 2024.
- **DisenGCD**: S. Yang et al. DisenGCD: a meta multigraph-assisted disentangled graph learning framework for cognitive diagnosis. *NeurIPS*, 2024.
- **RMCD**: IJCAI, 2026. Adapted from the authors' implementation at <https://github.com/swu-qjw-lab/code/tree/main/RMCD>.
- **KAN2CD**: Kolmogorov-Arnold network based cognitive diagnosis; see {mod}`pycd.models.kan2cd`.

## Default hyper-parameters

Run `python examples/example_<name>.py --help` for the full list. Common arguments:

| Argument | Meaning |
|---|---|
| `--dataset` | Dataset name, as in `configs/data_config.json` |
| `--fold` | Cross-validation fold used for validation (0-4) |
| `--lr`, `--batch_size`, `--epochs` | Optimiser settings |
| `--seed` | Random seed |
| `--use_wandb` | `1` to log to Weights & Biases |
| `--save_dir` | Output directory (default `examples/model_save/<model>/`) |
