"""Model exports for pycd.

Some models (e.g. ICDM, RMCD) rely on optional third-party dependencies.
To keep `import pycd` usable in minimal environments, those models are loaded lazily.
"""

from importlib import import_module

from .base import BaseCDModel
from .neuralcdm import NeuralCDM
from .irt import IRT
from .mirt import MIRT
from .dina import DINA
from .kancd import KaNCD
from .kscd import KSCD
from .cscd import CSCD
from .sacd import SACD
from .rcd import RCD
from .disengcd import DisenGCD
from .orcdf import ORCDF
from .h2cd import H2CD
from .kan2cd import KAN2CD

_LAZY_MODELS = {
    "ICDM": ("pycd.models.icdm", "ICDM"),
    "RMCD": ("pycd.models.rmcd", "RMCD"),
}


__all__ = [
    "BaseCDModel",
    "NeuralCDM",
    "IRT",
    "MIRT",
    "DINA",
    "KaNCD",
    "KSCD",
    "CSCD",
    "SACD",
    "RCD",
    "ICDM",
    "DisenGCD",
    "ORCDF",
    "KAN2CD",
    "H2CD",
    "RMCD",
]


def __getattr__(name):
    if name in _LAZY_MODELS:
        module_name, attr_name = _LAZY_MODELS[name]
        try:
            module = import_module(module_name)
            return getattr(module, attr_name)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"{name} requires optional dependencies that are not installed ({exc})."
            ) from exc
    raise AttributeError(f"module 'pycd.models' has no attribute '{name}'")
