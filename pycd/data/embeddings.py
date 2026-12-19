"""Load frozen features in the same index space as the published splits."""

from pathlib import Path

import numpy as np
import torch


MATH_DATASETS = ("Grade3", "MidMath", "Math50k")
MATH_DATA_URL = (
    "https://drive.google.com/drive/folders/1yx3BLDg3Fu8QhKaLLwA0VBVRcsTrWJT4?usp=sharing"
)


def embedding_path(data_dir, model_name):
    """Fail before starting a run if the external model inputs are missing."""
    path = Path(data_dir) / f"{model_name}_embeddings.npz"
    if not path.is_file():
        if path.parent.name not in MATH_DATASETS:
            raise FileNotFoundError(
                f"{model_name.upper()} requires {path}. The available Google Drive bundles "
                f"are {', '.join(MATH_DATASETS)} at {MATH_DATA_URL}. "
                "Use the exact dataset name or supply custom embeddings."
            )
        raise FileNotFoundError(
            f"{model_name.upper()} requires {path}. Download {path.parent.name}.zip "
            f"from Google Drive at {MATH_DATA_URL} and extract the entire archive "
            f"at the repository root. Place {path.name} alongside train_valid.csv, "
            f"test.csv, id_mapping.json and q_matrix.csv in {path.parent}/. "
            "See docs/datasets/overview.md."
        )
    return path


def check_math_data(data_dir, model_name):
    """Check the selected model's data files before starting a tracking run."""
    path = embedding_path(data_dir, model_name)
    required = ("train_valid.csv", "test.csv", "id_mapping.json", "q_matrix.csv")
    missing = [name for name in required if not (path.parent / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {path.parent}. Extract the entire "
            f"{path.parent.name}.zip from Google Drive at {MATH_DATA_URL}. "
            "See docs/datasets/overview.md."
        )


def load_embeddings(data_dir, model_name, n_exercises, n_concepts):
    """Load numeric arrays in the concept order of the selected dataset."""
    path = embedding_path(data_dir, model_name)
    rows = {"question": n_exercises, "concept": n_concepts}

    def array(name):
        if name not in archive:
            raise ValueError(f"{path} is missing the array {name!r}")
        return archive[name]

    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for name, count in rows.items():
            values = array(name)
            if (
                values.ndim != 2
                or not values.size
                or (count is not None and values.shape[0] != count)
                or values.dtype != np.float32
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    f"{path}: expected finite float32 {name} features with "
                    f"{count if count is not None else 'variable'} rows, got "
                    f"{values.shape}, {values.dtype}"
                )
            result[name] = torch.from_numpy(values)
    return result
