"""Validate downloads and inputs without requiring the external bundles."""

import numpy as np
import pytest

from pycd.data.embeddings import check_math_data, load_embeddings
from pycd.preprocess.data_preprocess import process_raw_data


def test_missing_bundle(tmp_path):
    with pytest.raises(
        FileNotFoundError, match=r"MidMath.*demo_embeddings.npz.*Google Drive.*drive.google.com"
    ):
        check_math_data(tmp_path / "MidMath", "demo")
    with pytest.raises(ValueError, match="Math50k.zip"):
        process_raw_data("Math50k", {})


def test_incomplete_or_misaligned_bundle(math_bundle):
    directory, features = math_bundle
    np.savez(directory / "demo_embeddings.npz", **features)
    (directory / "test.csv").unlink()
    with pytest.raises(FileNotFoundError, match=r"test.csv.*Grade3.zip"):
        check_math_data(directory, "demo")
    with pytest.raises(ValueError, match="question"):
        load_embeddings(directory, "demo", 3, 2)
    features["question"][0, 0] = np.nan
    np.savez(directory / "demo_embeddings.npz", **features)
    with pytest.raises(ValueError, match="finite"):
        load_embeddings(directory, "demo", 2, 2)
