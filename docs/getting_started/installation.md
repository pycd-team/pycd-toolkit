# Installation

pyCD requires Python 3.8 or later and PyTorch 1.7 or later.

## From source

```bash
git clone https://github.com/lycyhrc/PYCD.git
cd PYCD
pip install -e .
```

`pip install -e .` installs the core package (`pycd`) and its required dependencies:
PyTorch, NumPy, pandas, scikit-learn, SciPy, tqdm, PyYAML and joblib.

Install PyTorch first if you need a specific CUDA build; see
[pytorch.org](https://pytorch.org/get-started/locally/).

## Optional dependencies

Some models and scripts need extra packages. Install them as extras:

| Extra | Packages | Needed for |
|---|---|---|
| `graph` | `dgl`, `networkx` | ICDM, RCD, DisenGCD |
| `pyg` | `torch_geometric` | RMCD |
| `wandb` | `wandb` | Hyper-parameter sweeps and experiment tracking |
| `analysis` | `matplotlib` | Scripts under `examples/analysis` |
| `test` | `pytest` | Running the test suite |

```bash
pip install -e ".[wandb,analysis]"
```

DGL and PyTorch Geometric publish wheels per PyTorch/CUDA version. If the `graph` or
`pyg` extra fails to resolve, install them following
[the DGL guide](https://www.dgl.ai/pages/start.html) and
[the PyG guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

All other models (IRT, MIRT, DINA, NeuralCDM, KaNCD, KSCD, HyperCDM, ORCDF, KAN2CD)
run with the core dependencies only.

## Check the installation

```bash
python -c "import pycd; print(pycd.__version__)"
pytest
```

`tests/test_checkpoint_compat.py` requires DGL; skip it with
`pytest --ignore=tests/test_checkpoint_compat.py` if DGL is not installed.
