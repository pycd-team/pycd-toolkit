"""Tests for validation-based run selection (examples/select_and_report.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples'))

import select_and_report as sr  # noqa: E402


def _run(run_id, fold, valid, test, created='2026-01-01', state='finished', lr=1e-3, seed=42,
         summary_valid=True, history=None, model='irt'):
    config = {'dataset': 'd', 'model_name': model, 'fold': fold, 'seed': seed, 'lr': lr}
    summary = {'test_auc': test, 'test_acc': 0.7, 'test_rmse': 0.4, 'test_doa': 0.6}
    if summary_valid:
        summary['best_valid_auc'] = valid
    hist = (lambda: history) if history is not None else None
    return sr.normalize_run(run_id, run_id, state, created, config, summary, hist)


def _records(runs):
    return [rec for rec, _ in runs if rec is not None]


def test_selection_ignores_test_auc():
    recs = _records([_run('a', 0, valid=0.80, test=0.99), _run('b', 0, valid=0.81, test=0.70)])
    selected = sr.select_per_fold(recs)
    assert [r['run_id'] for r in selected] == ['b']
    assert selected[0]['test_auc'] == 0.70


def test_tie_broken_by_earlier_creation():
    recs = _records([_run('late', 0, 0.8, 0.9, created='2026-02-01'),
                     _run('early', 0, 0.8, 0.7, created='2026-01-01')])
    assert sr.select_per_fold(recs)[0]['run_id'] == 'early'


def test_ineligible_runs_are_excluded():
    rec, exc = _run('x', 0, 0.9, 0.9, state='crashed')
    assert rec is None and 'state=crashed' in exc['reason']
    rec, exc = _run('y', 0, 0.9, 0.9, summary_valid=False, history=[{'train_loss': 1.0}])
    assert rec is None and 'no validation metric' in exc['reason']


def test_legacy_run_uses_max_of_history_not_last_epoch():
    history = [{'val_metric': 0.70}, {'val_metric': 0.82}, {'val_metric': 0.75}]
    rec, _ = _run('old', 0, None, 0.8, summary_valid=False, history=history)
    assert rec['valid_auc'] == 0.82
    assert rec['valid_source'] == 'max(history.val_metric)'


def test_mean_over_folds_picks_one_config_for_all_folds():
    runs = [
        # config A (lr=1e-3): best on fold 0, worse on average
        _run('a0', 0, 0.90, 0.80, lr=1e-3), _run('a1', 1, 0.70, 0.80, lr=1e-3),
        # config B (lr=1e-4): mean 0.85
        _run('b0', 0, 0.85, 0.70, lr=1e-4), _run('b1', 1, 0.85, 0.70, lr=1e-4),
        # config C only on fold 0: not eligible
        _run('c0', 0, 0.99, 0.99, lr=5e-4),
    ]
    selected = sr.select_mean_over_folds(_records(runs))
    assert sorted(r['run_id'] for r in selected) == ['b0', 'b1']
    summary = sr.summarize(selected)
    assert summary[0]['n_folds'] == 2
    assert abs(summary[0]['test_auc_mean'] - 0.70) < 1e-12


def _local_run(run_id, fold, valid, exp_dir):
    config = {'dataset': 'd', 'model_name': 'irt', 'fold': fold, 'seed': 42, 'lr': 1e-3}
    summary = {'best_valid_auc': valid, 'exp_dir': exp_dir}
    return sr.normalize_run(run_id, run_id, 'finished', '2026-01-01', config, summary)


def _write_test_metrics(exp_dir, auc):
    import json
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, 'test_metrics.json'), 'w') as f:
        json.dump({'test_auc': auc, 'test_acc': 0.7, 'test_rmse': 0.4, 'test_doa': 0.6}, f)


def test_runs_without_test_in_wandb_are_eligible_and_read_locally(tmp_path):
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    _write_test_metrics(a, 0.99)
    _write_test_metrics(b, 0.70)
    recs = _records([_local_run('a', 0, 0.80, a), _local_run('b', 0, 0.81, b)])
    assert all(r['test_auc'] is None for r in recs)  # nothing from W&B
    selected = sr.attach_test_metrics(sr.select_per_fold(recs))
    assert [r['run_id'] for r in selected] == ['b']
    assert selected[0]['test_auc'] == 0.70 and selected[0]['test_source'] == 'local'


def test_path_map_and_missing_and_legacy_sources(tmp_path):
    _write_test_metrics(str(tmp_path / 'moved' / 'x'), 0.75)
    moved, _ = _local_run('x', 0, 0.8, '/train/machine/x')
    missing, _ = _local_run('y', 1, 0.8, '/nowhere/y')
    legacy, _ = _run('z', 2, 0.8, 0.77)
    out = sr.attach_test_metrics([moved, missing, legacy],
                                 path_map=[('/train/machine', str(tmp_path / 'moved'))])
    assert [r['test_source'] for r in out] == ['local', 'missing', 'wandb']
    assert out[0]['test_auc'] == 0.75 and out[1]['test_auc'] is None and out[2]['test_auc'] == 0.77


def test_run_selection_and_write_outputs(tmp_path, monkeypatch):
    runs = [_run('a', 0, 0.80, 0.99), _run('b', 0, 0.81, 0.70), _run('c', 1, 0.79, 0.72),
            _run('d', 1, 0.5, 0.9, state='crashed')]
    records = _records(runs)
    excluded = [exc for rec, exc in runs if rec is None]
    monkeypatch.setattr(sr, 'fetch_records', lambda project, datasets=None, models=None: (records, excluded))
    result = sr.run_selection('e/p', protocol='per_fold')
    assert [r['run_id'] for r in result['selected']] == ['b', 'c']
    assert len(result['excluded']) == 1 and result['missing'] == []
    assert abs(result['summary'][0]['test_auc_mean'] - 0.71) < 1e-9
    sr.write_outputs(result, str(tmp_path), 'e/p', 'per_fold')
    for name in ('selected_runs.csv', 'summary.csv', 'excluded_runs.csv', 'selection_meta.json'):
        assert (tmp_path / name).is_file()


def test_complete_report_requires_all_folds_and_test_metrics():
    import pytest

    records = _records([_run(str(i), i, 0.8, 0.75) for i in range(5)])
    sr.check_complete({'selected': records})
    with pytest.raises(ValueError, match='No runs'):
        sr.check_complete({'selected': []})
    with pytest.raises(ValueError, match='expected folds'):
        sr.check_complete({'selected': records[1:]})
    records[0]['test_acc'] = None
    with pytest.raises(ValueError, match='Missing test metrics'):
        sr.check_complete({'selected': records})
