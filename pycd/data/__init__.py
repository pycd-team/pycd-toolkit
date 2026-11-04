from importlib import import_module

from .dataset import (
    CDMDataset, RCDDataset,
    load_question_mapping, load_q_matrix, get_datasets,
)
from .utils import batch_convert_to_rcd_json

_OPTIONAL_EXPORTS = {
    "construct_local_map": ("pycd.data.graph_utils", "construct_local_map"),
    "ensure_rcd_graph_files": ("pycd.data.graph_utils", "ensure_rcd_graph_files"),
}

__all__ = [
    "CDMDataset", "RCDDataset",
    "load_question_mapping", "load_q_matrix", "get_datasets",
    "batch_convert_to_rcd_json",
    "construct_local_map", "ensure_rcd_graph_files",
]


def __getattr__(name):
    if name in _OPTIONAL_EXPORTS:
        module_name, attr_name = _OPTIONAL_EXPORTS[name]
        try:
            module = import_module(module_name)
            return getattr(module, attr_name)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"{name} requires optional dependencies that are not installed ({exc})."
            ) from exc
    raise AttributeError(f"module 'pycd.data' has no attribute '{name}'")
