"""Synthetic fixed splits for math model tests."""

import json
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def math_bundle(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    directory = tmp_path / "Grade3"
    directory.mkdir()
    (directory / "id_mapping.json").write_text(json.dumps({"questions": {"0": 0, "1": 1}}))
    (directory / "q_matrix.csv").write_text("question_id,concept_ids\n0,[0]\n1,[1]\n")
    header = "user_id,question_id,correct,fold\n"
    rows = "0,0,1,{0}\n1,0,0,{0}\n0,1,0,{0}\n1,1,1,{0}\n"
    (directory / "train_valid.csv").write_text(header + "".join(rows.format(i) for i in range(5)))
    (directory / "test.csv").write_text(header + rows.format(-1))
    features = dict(question=np.eye(2, dtype=np.float32), concept=np.eye(2, dtype=np.float32))
    return directory, features
