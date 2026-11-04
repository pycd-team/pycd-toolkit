from importlib import import_module

__version__ = "0.1.0"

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
    KAN2CD,
)
from .train import Trainer, Trainer4DisenGCD
from .evaluate import accuracy, auc, rmse, doa

_OPTIONAL_EXPORTS = {
    "ICDM": ("pycd.models", "ICDM"),
    "RMCD": ("pycd.models", "RMCD"),
}

__all__ = [
    "BaseCDModel",
    "NeuralCDM", "IRT", "MIRT", "DINA", "KaNCD", "KSCD",
    "RCD", "ICDM", "DisenGCD", "HyperCDM", "ORCDF", "KAN2CD", "RMCD",
    "Trainer", "Trainer4DisenGCD",
    "accuracy", "auc", "rmse", "doa",
]


def __getattr__(name):
    if name in _OPTIONAL_EXPORTS:
        module_name, attr_name = _OPTIONAL_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'pycd' has no attribute '{name}'")
