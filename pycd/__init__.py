from importlib import import_module

from .models import (
    BaseCDModel,
    NeuralCDM,
    IRT,
    MIRT,
    DINA,
    KaNCD,
    KSCD,
    RCD,
    DisenGCD,
    HyperCDM,
    ORCDF,
)
from .train import Trainer, Trainer4DisenGCD
from .evaluate import accuracy, auc, rmse, doa

_OPTIONAL_EXPORTS = {
    "ICDM": ("pycd.models", "ICDM"),
    "SymbolicCDM": ("pycd.models", "SymbolicCDM"),
}

__all__ = [
    "BaseCDModel",
    "NeuralCDM", "IRT", "MIRT", "DINA", "KaNCD", "KSCD",
    "RCD", "ICDM", "SymbolicCDM", "DisenGCD", "HyperCDM", "ORCDF",
    "Trainer", "Trainer4DisenGCD",
    "accuracy", "auc", "rmse", "doa",
]


def __getattr__(name):
    if name in _OPTIONAL_EXPORTS:
        module_name, attr_name = _OPTIONAL_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'pycd' has no attribute '{name}'")
