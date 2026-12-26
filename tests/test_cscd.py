"""CSCD model, frozen features, offline training and checkpoint replay."""

import tempfile
import unittest
from argparse import Namespace
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from math_checks import MathModelChecks
from pycd import CSCD
from pycd.data.embeddings import CSCD_DATA_URL, check_math_data, load_embeddings
from pycd.models.init_model import create_model


class TestCSCD(unittest.TestCase):
    def test_shape_and_finite_values(self):
        for bad in (torch.zeros(2, 9), torch.zeros(3, 0), torch.full((3, 9), float("nan"))):
            with self.assertRaises(ValueError):
                CSCD(2, 3, 4, bad)

    def test_inputs(self):
        model = CSCD(2, 3, 4, torch.zeros(3, 9), emb_dim=8)
        ids = torch.tensor([0, 1])
        q = torch.eye(4)[:2]
        with self.assertRaises(ValueError):
            model(ids, ids[:1], q)
        with self.assertRaises(ValueError):
            model(ids, ids, q[:1])
        with self.assertRaises(ValueError):
            model(ids, ids, q[:, :3])
        self.assertTrue(torch.equal(model.predict(ids, ids, q), model.predict(ids, ids, q.long())))

    def test_factory(self):
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(model_name="cscd", device="cpu", data_dir=directory,
                             emb_dim=8, lr=0.001, batch_size=2, epochs=1, fold=0)
            with self.assertRaises(FileNotFoundError):
                create_model(args, 4, 3, 2)
            for width in (9, 11):
                a = np.linspace(0, 1, 3 * width, dtype=np.float32).reshape(3, width)
                np.savez_compressed(directory + "/cscd_embeddings.npz", a_matrix=a)
                model, _, optimizer = create_model(args, 4, 3, 2)
                self.assertIsInstance(model, CSCD)
                self.assertNotIn("a_matrix", model.state_dict())
                student, exercise = torch.tensor([1, 0]), torch.tensor([2, 0])
                q = torch.eye(4)[:2]
                pred = model(student, exercise, q)
                loss = model.loss(pred, torch.tensor([0., 1.]))
                loss.backward()
                self.assertIsNotNone(model.kc_adaptation.context_projector.base_linear.weight.grad)
                optimizer.step()
                np.testing.assert_array_equal(model.a_matrix.numpy(), a)
                single = model.predict(student[:1], exercise[:1], q[:1])
                self.assertEqual(single.shape, (1,))
                self.assertTrue(torch.isfinite(single).all())


@pytest.fixture
def inputs(math_bundle):
    directory, _ = math_bundle
    a = np.array([[0.0, 0.0], [1.6, 0.25]], dtype=np.float32)
    np.savez_compressed(directory / "cscd_embeddings.npz", a_matrix=a)
    return directory


def test_matrix_download_and_validation(inputs):
    path = inputs / "cscd_embeddings.npz"
    a = load_embeddings(inputs, "cscd", 2, 2)["a_matrix"]
    torch.testing.assert_close(a, torch.tensor([[0.0, 0.0], [1.6, 0.25]]))
    with pytest.raises(ValueError, match="3 rows"):
        load_embeddings(inputs, "cscd", 3, 2)
    np.savez(path, question=a.numpy())
    with pytest.raises(ValueError, match="a_matrix"):
        load_embeddings(inputs, "cscd", 2, 2)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="CSCD_matrices.zip") as error:
        check_math_data(inputs, "cscd")
    assert CSCD_DATA_URL in str(error.value)
    assert "install_cscd_matrices.py" in str(error.value)


@pytest.mark.parametrize("prefix", ["data", "data-2"])
def test_install_cscd_bundle(tmp_path, math_bundle, prefix):
    from install_cscd_matrices import FILENAME, SHAPES, install

    archive = tmp_path / "CSCD_matrices.zip"
    data = tmp_path / "data"
    contents = {}
    with ZipFile(archive, "w") as bundle:
        for dataset, shape in SHAPES.items():
            stream = BytesIO()
            np.savez_compressed(stream, a_matrix=np.zeros(shape, dtype=np.float32))
            contents[dataset] = stream.getvalue()
            bundle.writestr(f"{prefix}/{dataset}/{FILENAME}", contents[dataset])
        bundle.writestr(f"__MACOSX/{prefix}/Grade3/._{FILENAME}", b"metadata")
        bundle.writestr("../other.txt", b"ignored")
    install(archive, data)
    install(archive, data)
    assert not (tmp_path / "other.txt").exists()
    for dataset, raw in contents.items():
        assert (data / dataset / FILENAME).read_bytes() == raw
    custom = data / "MidMath" / FILENAME
    custom.write_bytes(b"custom")
    with pytest.raises(FileExistsError):
        install(archive, data)
    assert custom.read_bytes() == b"custom"


def test_install_rejects_incomplete_bundle(tmp_path, math_bundle):
    from install_cscd_matrices import FILENAME, SHAPES, install

    archive = tmp_path / "CSCD_matrices.zip"
    stream = BytesIO()
    np.savez_compressed(stream, a_matrix=np.zeros(SHAPES["Grade3"], dtype=np.float32))
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(f"data/Grade3/{FILENAME}", stream.getvalue())
    with pytest.raises(ValueError, match="MidMath"):
        install(archive, tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_q_mask_and_context_gradients():
    model = CSCD(2, 3, 4, torch.eye(3), emb_dim=8).eval()
    student = torch.tensor([0, 1])
    exercise = torch.tensor([2, 0])
    q = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.]])
    pred = model(student, exercise, q)
    assert pred[1].item() == 0.5
    pred.sum().backward()
    assert model.knowledge_emb.grad[[1, 3]].count_nonzero() == 0
    assert model.exercise_emb.weight.grad[2].count_nonzero() > 0

    context = model.exercise_emb(exercise)
    knowledge = model.knowledge_emb.expand(2, -1, -1)
    delta = model.kc_adaptation(knowledge, context, model.a_matrix[exercise], q)
    grad, = torch.autograd.grad(delta.sum(), context, allow_unused=True)
    assert grad is None


class TestCSCDTraining(MathModelChecks):
    model_name = "cscd"
    csv_schedule = "val_auc"
    invalid_schedule = "constant"
    options = {}

    @pytest.fixture
    def plateau_test(self):
        return "val_auc", 0.0005
