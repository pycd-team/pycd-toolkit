"""
Tests for the train-evaluate-test pipeline.

Covers:
1. Checkpoint save/load: best model is saved during training and loaded after
2. LR scheduler: ReduceLROnPlateau is stepped with val metric, not train loss
3. DOA numerical equivalence: fast O(n log n) vs naive O(n^2) produce same result
4. DOA speed: fast version completes in acceptable time
"""
import os
import sys
import time
import tempfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root is on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

# Import modules directly from file to keep this test isolated from package init side effects.
import importlib.util

def _import_module_from_file(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_trainer_mod = _import_module_from_file(
    'pycd.train.trainer',
    os.path.join(PROJECT_ROOT, 'pycd', 'train', 'trainer.py'))
_metrics_mod = _import_module_from_file(
    'pycd.evaluate.metrics',
    os.path.join(PROJECT_ROOT, 'pycd', 'evaluate', 'metrics.py'))

Trainer = _trainer_mod.Trainer
EarlyStopping = _trainer_mod.EarlyStopping
_count_concordant = _metrics_mod._count_concordant
_doa_for_concept = _metrics_mod._doa_for_concept
_build_response_matrix = _metrics_mod._build_response_matrix
doa = _metrics_mod.doa


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ToyModel(nn.Module):
    """Minimal CDM model for testing the training pipeline."""

    def __init__(self, n_students=10, n_concepts=3):
        super().__init__()
        self.linear = nn.Linear(2, 1)
        self.n_students = n_students
        self.n_concepts = n_concepts
        # Fake mastery matrix
        self._mastery = torch.randn(n_students, n_concepts)

    def forward(self, x1, x2):
        x = torch.stack([x1.float(), x2.float()], dim=-1)
        return torch.sigmoid(self.linear(x)).squeeze(-1)

    def loss(self, pred, label):
        return nn.BCELoss()(pred, label.float())

    def get_all_knowledge_emb(self):
        return self._mastery.detach().cpu().numpy()


def make_toy_data(n=200, seed=42):
    """Create a simple synthetic dataset: (student_id, exercise_id, label)."""
    rng = np.random.RandomState(seed)
    students = torch.from_numpy(rng.randint(0, 10, size=n))
    exercises = torch.from_numpy(rng.randint(0, 5, size=n))
    labels = torch.from_numpy(rng.randint(0, 2, size=n)).float()
    return TensorDataset(students, exercises, labels)


# ===========================================================================
# Test 1: Checkpoint is saved during training and loaded after
# ===========================================================================

def test_checkpoint_save_and_load():
    """Verify that Trainer.fit() saves the best model and loads it after training."""
    model = ToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    ds = make_toy_data(200)
    train_loader = DataLoader(ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(ds, batch_size=64)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, 'best.pth')

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=None,
            device='cpu',
            early_stop=None,
            ckpt_path=ckpt_path,
        )

        best_metric, best_epoch = trainer.fit(
            train_loader, val_loader,
            metrics_fn=lambda m, t, p, pa: float(np.mean([
                1 if (pp >= 0.5) == int(tt) else 0 for tt, pp in zip(t, p)
            ])),
            epochs=5,
        )

        # 1) Checkpoint file must exist
        assert os.path.exists(ckpt_path), "Checkpoint file was not created"

        # 2) After fit(), model weights should match the checkpoint (best epoch)
        saved_state = torch.load(ckpt_path, weights_only=True)
        for key in saved_state:
            assert torch.equal(model.state_dict()[key], saved_state[key]), \
                f"Model weight '{key}' does not match checkpoint after fit()"

        # 3) If we manually corrupt the model and reload, it restores correctly
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(999.0)
        model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        for key in saved_state:
            assert torch.equal(model.state_dict()[key], saved_state[key]), \
                f"Model weight '{key}' failed to reload from checkpoint"

    print("PASS: test_checkpoint_save_and_load")


# ===========================================================================
# Test 2: LR scheduler is driven by validation metric, not training loss
# ===========================================================================

def test_scheduler_uses_val_metric():
    """
    Verify ReduceLROnPlateau(mode='max') is stepped with val metric.

    Strategy: use a model that always produces the same validation metric
    (constant), so the scheduler should see no improvement and reduce LR
    after `patience` epochs.
    """
    model = ToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=2, factor=0.5
    )

    ds = make_toy_data(100)
    train_loader = DataLoader(ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(ds, batch_size=64)

    initial_lr = optimizer.param_groups[0]['lr']

    # Use a constant val metric — scheduler should trigger after patience
    constant_metric = 0.5
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cpu',
        early_stop=None,
        ckpt_path=None,
    )

    trainer.fit(
        train_loader, val_loader,
        metrics_fn=lambda m, t, p, pa: constant_metric,
        epochs=6,
    )

    final_lr = optimizer.param_groups[0]['lr']

    # With patience=2 and 6 epochs of constant metric:
    # epoch 1: best=0.5, no bad
    # epoch 2: no improve, bad=1
    # epoch 3: no improve, bad=2 → LR reduced to 0.05
    # epoch 4: best=0.5 again (resets), bad=1
    # epoch 5: bad=2 → LR reduced to 0.025
    # So final LR should be less than initial
    assert final_lr < initial_lr, \
        f"Scheduler did not reduce LR: initial={initial_lr}, final={final_lr}"

    print(f"PASS: test_scheduler_uses_val_metric (LR {initial_lr} -> {final_lr})")


def test_scheduler_not_in_train_epoch():
    """
    Verify that train_epoch() does NOT step the scheduler.

    We run one train_epoch() and check that the scheduler's internal state
    hasn't been touched (num_bad_epochs stays at 0, last_epoch stays at 0).
    """
    model = ToyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=2, factor=0.5
    )

    ds = make_toy_data(100)
    train_loader = DataLoader(ds, batch_size=32, shuffle=True)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cpu',
    )

    # Run one train epoch
    trainer.train_epoch(train_loader)

    # Scheduler should NOT have been stepped
    assert scheduler.num_bad_epochs == 0, \
        f"Scheduler was stepped inside train_epoch! num_bad_epochs={scheduler.num_bad_epochs}"
    assert scheduler.last_epoch == 0, \
        f"Scheduler was stepped inside train_epoch! last_epoch={scheduler.last_epoch}"

    print("PASS: test_scheduler_not_in_train_epoch")


# ===========================================================================
# Test 3: DOA numerical equivalence — fast vs naive
# ===========================================================================

def _doa_naive_k(mas_level, q_matrix, r_matrix, k):
    """Naive O(n^2) DOA for concept k — reference implementation."""
    n_students = mas_level.shape[0]
    mastery_k = mas_level[:, k]
    question_ids = np.where(q_matrix[:, k] != 0)[0]

    if len(question_ids) == 0:
        return np.nan

    numerator = 0
    denominator = 0

    # Build full N×N delta matrix
    delta = mastery_k.reshape(-1, 1) > mastery_k.reshape(1, -1)

    for j in question_ids:
        attempted = r_matrix[:, j] != -1
        mask_2d = attempted.reshape(-1, 1) & attempted.reshape(1, -1)
        r_j = r_matrix[:, j]
        r_gt = r_j.reshape(-1, 1) > r_j.reshape(1, -1)
        r_ne = r_j.reshape(-1, 1) != r_j.reshape(1, -1)

        numerator += np.sum(delta & mask_2d & r_gt)
        denominator += np.sum(delta & mask_2d & r_ne)

    return (numerator / denominator) if denominator > 0 else np.nan


def test_count_concordant():
    """Test the core _count_concordant helper against brute force."""
    rng = np.random.RandomState(123)

    for _ in range(20):
        a = rng.randn(rng.randint(1, 50))
        b = rng.randn(rng.randint(1, 50))

        # Brute force
        expected = sum(1 for ai in a for bj in b if ai > bj)
        actual = _count_concordant(a, b)

        assert actual == expected, f"_count_concordant mismatch: {actual} != {expected}"

    # Edge cases
    assert _count_concordant(np.array([]), np.array([1, 2, 3])) == 0
    assert _count_concordant(np.array([1, 2, 3]), np.array([])) == 0
    assert _count_concordant(np.array([5.0]), np.array([1.0, 2.0, 3.0])) == 3
    assert _count_concordant(np.array([1.0]), np.array([1.0])) == 0  # not strictly greater

    print("PASS: test_count_concordant")


def test_doa_equivalence():
    """
    Compare the fast _doa_for_concept against the naive O(n^2) reference
    on multiple random instances.
    """
    rng = np.random.RandomState(42)
    n_students = 100
    n_exercises = 20
    n_concepts = 5

    for trial in range(10):
        mas_level = rng.randn(n_students, n_concepts)
        q_matrix = (rng.rand(n_exercises, n_concepts) > 0.7).astype(int)
        r_matrix = np.full((n_students, n_exercises), -1, dtype=np.int8)

        # Randomly fill ~60% of responses
        for s in range(n_students):
            attempted = rng.choice(n_exercises, size=rng.randint(5, 15), replace=False)
            for e in attempted:
                r_matrix[s, e] = rng.randint(0, 2)

        for k in range(n_concepts):
            fast = _doa_for_concept(mas_level, q_matrix, r_matrix, k)
            naive = _doa_naive_k(mas_level, q_matrix, r_matrix, k)

            if np.isnan(fast) and np.isnan(naive):
                continue
            assert not (np.isnan(fast) ^ np.isnan(naive)), \
                f"Trial {trial}, k={k}: one is NaN but not both (fast={fast}, naive={naive})"
            assert abs(fast - naive) < 1e-10, \
                f"Trial {trial}, k={k}: fast={fast} != naive={naive}, diff={abs(fast-naive)}"

    print("PASS: test_doa_equivalence")


# ===========================================================================
# Test 4: DOA speed benchmark
# ===========================================================================

def test_doa_speed():
    """
    Benchmark DOA on a realistic-sized problem.
    The fast version should complete in seconds, not minutes.
    """
    rng = np.random.RandomState(0)
    n_students = 2000
    n_exercises = 500
    n_concepts = 50

    mas_level = rng.randn(n_students, n_concepts).astype(np.float32)
    q_matrix = (rng.rand(n_exercises, n_concepts) > 0.85).astype(int)
    r_matrix = np.full((n_students, n_exercises), -1, dtype=np.int8)

    # Fill ~30% of the response matrix
    for s in range(n_students):
        attempted = rng.choice(n_exercises, size=rng.randint(50, 200), replace=False)
        for e in attempted:
            r_matrix[s, e] = rng.randint(0, 2)

    start = time.time()
    results = []
    for k in range(n_concepts):
        results.append(_doa_for_concept(mas_level, q_matrix, r_matrix, k))
    elapsed = time.time() - start

    valid = [v for v in results if not np.isnan(v)]
    mean_doa = np.mean(valid) if valid else 0.0

    print(f"DOA speed: {n_students} students, {n_exercises} exercises, "
          f"{n_concepts} concepts -> {elapsed:.2f}s (mean DOA={mean_doa:.4f})")

    # Should complete in < 30 seconds (the old O(n^2) would take minutes)
    assert elapsed < 30, f"DOA too slow: {elapsed:.1f}s > 30s threshold"

    print("PASS: test_doa_speed")


# ===========================================================================
# Test 5: DOA with real model object (integration)
# ===========================================================================

def test_doa_with_model():
    """Test the full doa() function with a mock model and CSV data."""
    rng = np.random.RandomState(7)
    n_students = 50
    n_exercises = 10
    n_concepts = 3

    model = ToyModel(n_students=n_students, n_concepts=n_concepts)
    q_matrix = np.zeros((n_exercises, n_concepts), dtype=int)
    for e in range(n_exercises):
        concepts = rng.choice(n_concepts, size=rng.randint(1, 3), replace=False)
        q_matrix[e, concepts] = 1

    # Create CSV data (0-indexed as produced by the preprocessing pipeline)
    import pandas as pd
    rows = []
    for s in range(n_students):
        for e in rng.choice(n_exercises, size=5, replace=False):
            rows.append({
                'user_id': s,           # 0-indexed
                'question_id': e,       # 0-indexed
                'correct': rng.randint(0, 2),
            })
    df = pd.DataFrame(rows)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, 'test.csv')
        df.to_csv(csv_path, index=False)

        # n_jobs=1 avoids pickling issues when module is loaded via importlib
        result = doa(model, q_matrix, csv_path, n_jobs=1)

    assert isinstance(result, float), f"DOA should return float, got {type(result)}"
    assert 0.0 <= result <= 1.0 or result == 0.0, f"DOA out of range: {result}"

    print(f"PASS: test_doa_with_model (DOA={result:.4f})")


def test_doa_all_invalid_pairs_returns_zero():
    """If every concept-level DOA is NaN, aggregate doa() should return 0.0."""
    class StaticModel:
        def get_all_knowledge_emb(self):
            return np.zeros((4, 2), dtype=np.float32)

    model = StaticModel()
    q_matrix = np.ones((3, 2), dtype=int)
    import pandas as pd

    df = pd.DataFrame({
        'user_id': [0, 1, 2, 3],
        'question_id': [0, 1, 2, 0],
        'correct': [1, 1, 1, 1],
    })

    result = doa(model, q_matrix, df, n_jobs=1)
    assert result == 0.0, f"Expected 0.0 when all concept DOA are invalid, got {result}"
    print("PASS: test_doa_all_invalid_pairs_returns_zero")


def test_doa_unsupported_model():
    """Models returning None from get_all_knowledge_emb() should return 0.0."""
    _base_mod = _import_module_from_file(
        'pycd.models.base',
        os.path.join(PROJECT_ROOT, 'pycd', 'models', 'base.py'))
    model = _base_mod.BaseCDModel()
    q_matrix = np.eye(3, dtype=int)

    result = doa(model, q_matrix, "nonexistent.csv")
    assert result == 0.0, f"Expected 0.0 for unsupported model, got {result}"
    print("PASS: test_doa_unsupported_model")


# ===========================================================================
# Main
# ===========================================================================

if __name__ == '__main__':
    tests = [
        test_checkpoint_save_and_load,
        test_scheduler_uses_val_metric,
        test_scheduler_not_in_train_epoch,
        test_count_concordant,
        test_doa_equivalence,
        test_doa_speed,
        test_doa_with_model,
        test_doa_unsupported_model,
    ]

    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"FAIL: {test_fn.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    if failed > 0:
        sys.exit(1)
