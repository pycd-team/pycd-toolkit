"""Model and training checks with synthetic data."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from math_checks import MathModelChecks

import pycd
from pycd.data.embeddings import load_embeddings
from pycd.models.h2cd import _incidence, _propagate


@pytest.fixture
def inputs(math_bundle):
    directory, common = math_bundle
    # KC order differs from the Q-matrix on purpose.
    np.savez(
        directory / "h2cd_embeddings.npz",
        **common,
        step=np.array([[1, 0]], dtype=np.float32),
        kc_row=np.array([1, 0], dtype=np.int64),
        kc_col=np.array([0, 1], dtype=np.int64),
        step_row=np.array([0, 0], dtype=np.int64),
        step_col=np.array([0, 1], dtype=np.int64),
    )
    return directory


def test_incidence_bounds(inputs):
    path = inputs / "h2cd_embeddings.npz"
    with np.load(path) as data:
        features = dict(data)
    features["kc_row"][0] = 2
    np.savez(path, **features)
    with pytest.raises(ValueError, match="kc_row"):
        load_embeddings(inputs, "h2cd", 2, 2)


def test_train_predict_and_mastery(inputs):
    features = load_embeddings(inputs, "h2cd", 2, 2)
    net = pycd.H2CD(2, features, emb_dim=4, feature_dim=4, graph_dropout=0)
    student = torch.tensor([0, 1, 1])
    question = torch.tensor([0, 1, 0])
    mask = torch.eye(2)[question]
    output = net(student, question, mask)
    assert output.shape == (3,)
    target = torch.tensor([1.0, 1.0, 0.0])
    loss = net.loss(output, target)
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


def test_attention_temperature_and_incidence_order(inputs):
    features = load_embeddings(inputs, "h2cd", 2, 2)
    model = pycd.H2CD(2, features, emb_dim=2, feature_dim=2)
    with torch.no_grad():
        for layer in (model.q_att_q, model.q_att_k, model.q_att_s):
            layer.weight.copy_(torch.eye(2))
    h, _, _ = model._question_graph(model.question, model.concept, model.step)
    dense = h.to_dense()
    # Q0 attends jointly to KC1 (dot product 0) and step 0 (dot product 1).
    tau = F.softplus(torch.tensor(1.0))
    expected = torch.softmax(torch.tensor([0.0, 1.0]) / (2**0.5 * tau), 0)
    torch.testing.assert_close(dense[[5, 6], 0], expected)
    assert dense[4, 0] == 0
    assert dense[2, 0] == 1
    dense[5, 0].backward()
    assert model.attn_tau.grad.abs() > 0


def test_sparse_hypergraph_gradients_match_dense():
    row = torch.tensor([0, 0, 2, 1, 0])
    col = torch.tensor([0, 0, 0, 1, 1])
    values = torch.tensor([0.1, 0.2, 0.7, 0.8, 0.2], dtype=torch.double, requires_grad=True)
    x = torch.arange(12, dtype=torch.double).reshape(4, 3).requires_grad_()
    weights = torch.tensor([1.2, 0.9], dtype=torch.double, requires_grad=True)
    graph = _incidence(row, col, values, 4, 2)
    actual = _propagate(x, graph, weights)
    h = graph[0].to_dense()
    dv = torch.diag((h.sum(1) + 1e-6).rsqrt())
    de = torch.diag(weights * (h.sum(0) + 1e-6).rsqrt())
    expected = dv @ h @ de @ h.T @ dv @ x
    torch.testing.assert_close(actual, expected)
    variables = (values, x, weights)
    gradients = torch.autograd.grad(actual.sum(), variables, retain_graph=True)
    torch.testing.assert_close(gradients, torch.autograd.grad(expected.sum(), variables))
    with torch.no_grad():
        torch.testing.assert_close(
            _propagate(x, _incidence(row, col, values, 4, 2), weights), expected
        )


def test_h2cd_multilayer_propagation(inputs, monkeypatch):
    features = load_embeddings(inputs, "h2cd", 2, 2)
    model = pycd.H2CD(2, features, emb_dim=4, feature_dim=3, layers=2, sq_layers=2, graph_dropout=0)
    students = torch.tensor([0, 1, 0, 1])
    questions = torch.tensor([0, 0, 1, 1])
    mask = torch.eye(2)[questions]
    products = []
    mm = torch.sparse.mm

    def multiply(h, x):
        products.append(tuple(h.shape))
        return mm(h, x)

    monkeypatch.setattr(torch.sparse, "mm", multiply)
    probabilities = model(students, questions, mask)
    model.loss(probabilities, torch.tensor([1.0, 0.0, 0.0, 1.0])).backward()
    assert products == [(2, 7), (7, 2)] * 2 + [(4, 7), (7, 4)] * 2
    for layer in [model.q_att_q, model.edge_weight_sq, *model.layer_norms, *model.sq_layer_norms]:
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(students, questions, mask), probabilities)


class TestH2CDTraining(MathModelChecks):
    model_name = "h2cd"
    csv_schedule = "constant"
    invalid_schedule = "train_loss"
    options = dict(feature_dim=4, layers=1, sq_layers=1, graph_dropout=0.1)

    @pytest.fixture(params=[('val_auc', 0.0005), ('constant', 0.001)])
    def plateau_test(self, request):
        return request.param
