# Installation

pyCD requires Python 3.8 or later and PyTorch 1.7 or later.

## From source

```bash
git clone https://github.com/pycd-team/pycd-toolkit.git
cd pycd-toolkit
pip install -e .
```

`pip install -e .` installs the core package (`pycd`) and its required dependencies:
PyTorch, NumPy, pandas, scikit-learn, SciPy, tqdm, PyYAML and joblib.

The example scripts, local grid search and HTML reports run without W&B.
Install PyTorch first if you need a specific CUDA build. See
[pytorch.org](https://pytorch.org/get-started/locally/).

The {doc}`math datasets with fixed splits <../datasets/overview>` require a
separate download. Their embedding files are outside the package.

H2CD requires a PyTorch release with `Tensor.scatter_reduce`.

## Optional dependencies

Some models and scripts need extra packages. Install them as extras:

| Extra | Packages | Needed for |
|---|---|---|
| `graph` | `dgl`, `networkx` | ICDM, RCD, DisenGCD |
| `pyg` | `torch_geometric` | RMCD |
| `wandb` | `wandb` | Opt-in W&B tracking and hosted sweeps |
| `analysis` | `matplotlib` | Scripts under `examples/analysis` |
| `test` | `pytest` | Running the test suite |

```bash
pip install -e ".[wandb,analysis]"
```

DGL and PyTorch Geometric publish wheels per PyTorch/CUDA version. If the `graph` or
`pyg` extra fails to resolve, install them following
[the DGL guide](https://www.dgl.ai/pages/start.html) and
[the PyG guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

All other models (IRT, MIRT, DINA, NeuralCDM, KaNCD, KSCD, KAN2CD, ORCDF)
run with the core dependencies only.

## Check the installation

```bash
python -c "import pycd; print(pycd.__version__)"
pytest
```

`tests/test_checkpoint_compat.py` requires DGL; skip it with
`pytest --ignore=tests/test_checkpoint_compat.py` if DGL is not installed.
