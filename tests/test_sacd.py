"""Model and training checks with synthetic data."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from math_checks import MathModelChecks

import pycd
from pycd.data.embeddings import load_embeddings


@pytest.fixture
def inputs(math_bundle):
    directory, common = math_bundle
    np.savez(directory / "sacd_embeddings.npz", **common)
    return directory


def test_train_predict_and_mastery(inputs):
    features = load_embeddings(inputs, "sacd", 2, 2)
    net = pycd.SACD(
        2,
        features,
        emb_dim=4,
        hidden_dims=(4, 2),
        dropout=(0, 0),
        gamma_question=1.0,
        gamma_concept=1.0,
    )
    with torch.no_grad():
        net.exercise_emb.weight[0].add_(0.5)
    student = torch.tensor([0, 1, 1])
    question = torch.tensor([0, 1, 0])
    mask = torch.eye(2)[question]
    output = net(student, question, mask)
    assert output.shape == (3,)
    target = torch.tensor([1.0, 1.0, 0.0])
    loss = net.loss(output, target)
    assert loss > F.binary_cross_entropy(output, target)
    loss.backward()
    assert torch.isfinite(net.student_emb.weight.grad).all()
    state = net.state_dict()
    assert not any(k in features or k.endswith("_emb_buffer") for k in state)
    net.load_state_dict(state, strict=True)
    pred = net.predict(student[:1], question[:1], mask[:1])
    assert pred.shape == (1,)
    torch.testing.assert_close(net.loss(pred, target[:1]), F.binary_cross_entropy(pred, target[:1]))
    mastery = net.get_all_knowledge_emb()
    assert mastery.shape == (2, 2)
    assert ((mastery >= 0) & (mastery <= 1)).all()


class TestSACDTraining(MathModelChecks):
    model_name = "sacd"
    csv_schedule = "train_loss"
    invalid_schedule = "constant"
    options = dict(
        hidden_dims1=4,
        hidden_dims2=2,
        dropout1=0.1,
        dropout2=0.1,
        gamma_concept=0.5,
        gamma_question=0.5,
        lambda_align=0.1,
        regularization_weight=0.1,
        lr_schedule="train_loss",
    )

    @pytest.fixture(params=[('val_auc', 0.0005)])
    def plateau_test(self, request):
        return request.param


@pytest.mark.parametrize("schedule,expected", [("train_loss", 0.45), ("val_auc", 0.78)])
def test_scheduler_monitor(inputs, schedule, expected, monkeypatch):
    from wandb_utils import WandbTrainer

    layer = torch.nn.Linear(1, 1)
    scheduler = Mock()
    trainer = WandbTrainer(layer, torch.optim.SGD(layer.parameters(), lr=0.1), scheduler)
    monkeypatch.setattr(trainer.trainer, "train_epoch", lambda *args: 0.45)
    monkeypatch.setattr(trainer.trainer, "eval_epoch", lambda *args: 0.78)
    result = trainer.fit(None, None, None, epochs=1, extra_params={"lr_schedule": schedule})
    assert result == (0.78, 1)
    scheduler.step.assert_called_once_with(expected)
