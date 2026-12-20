"""Validation-only selection, portable reports and legacy run compatibility."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import local_benchmark as benchmark
import select_and_report as sr
from local_report import report_data


def training(root, name, valid, fold=0, test=0.72, **kwargs):
    folder = root / name
    folder.mkdir()
    config = dict(dataset="math1", model_name="neuralcdm", fold=fold, seed=42,
                  data_dir="/private/dir", **kwargs)
    (folder / "params.json").write_text(json.dumps(config))
    (folder / "validation.json").write_text(json.dumps(dict(best_valid_auc=valid, best_epoch=2)))
    (folder / "test_metrics.json").write_text(json.dumps(
        dict(fold=fold, best_epoch=2, best_valid_auc=valid, test_auc=test,
             test_acc=0.66, test_rmse=0.43, test_doa=0.58)))
    return folder


def test_default_reader_does_not_open_unselected_test_files(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    a = training(tmp_path, "a", 0.77, test=0.55)
    b = training(tmp_path, "b", 0.73, test=0.99)
    (b / "test_metrics.json").write_text("must not be parsed")
    (a / "history.jsonl").write_text('{"epoch":1,"train_loss":0.9,"valid_auc":0.7,"lr":0.01}\n')
    result = sr.run_selection(runs_dir=tmp_path)
    assert result["selected"][0]["test_auc"] == 0.55
    assert all(r["test_auc"] is None for r in result["records"])
    assert result["selected"][0]["n_candidates"] == 2
    assert report_data(result, "per_fold")["groups"][0]["folds"][0]["trials"][0]["history"] == [
        [1, 0.7, 0.9, 0.01]]


def test_incomplete_and_evaluation_only_runs_are_excluded(tmp_path):
    old = training(tmp_path, "old", 0.8)
    (old / "validation.json").unlink()
    (old / "model.pth").touch()
    incomplete = training(tmp_path, "incomplete", 0.99)
    (incomplete / "validation.json").unlink()
    (incomplete / "history.jsonl").touch()
    (incomplete / "model.pth").touch()
    replay = training(tmp_path, "predict", 0.98)
    (replay / "validation.json").unlink()
    (replay / "test_metrics.json").write_text('{"fold":0,"best_epoch":null}')
    assert not sr.run_selection(runs_dir=tmp_path)["records"]
    result = sr.run_selection(runs_dir=tmp_path, include_legacy=True)
    assert [r["run_id"] for r in result["selected"]] == ["old"]
    assert result["records"][0]["test_auc"] is None
    assert len(result["excluded"]) == 2


def test_shared_configuration_and_moved_directories(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    for i in range(5):
        training(root, str(i), 0.74, i, lr=0.01)
    training(root, "single", 0.80, lr=0.02)
    target = root.rename(tmp_path / "moved")
    result = sr.run_selection(runs_dir=target, protocol="mean_over_folds")
    sr.check_complete(result)
    assert [r["hparams"]["lr"] for r in result["selected"]] == [0.01] * 5
    with pytest.raises(ValueError, match="Choose one source"):
        sr.run_selection(project="entity/project", runs_dir=target)


def test_html_escapes_labels_and_omits_paths(tmp_path):
    folder = training(tmp_path, "private-run", 0.7)
    cfg = folder / "params.json"
    args = json.loads(cfg.read_text())
    args["dataset"] = "</script><script>unsafe()</script>"
    cfg.write_text(json.dumps(args))
    out = tmp_path / "reports"
    result = sr.run_selection(runs_dir=tmp_path)
    sr.write_outputs(result, out, None, "per_fold")
    html = (out / "report.html").read_text()
    assert "private-run" not in html and "/private/dir" not in html
    assert str(tmp_path) not in html and "</script><script>unsafe()" not in html
    assert "__REPORT_JSON__" not in html and "default-src 'none'" in html


def test_report_language_is_independent_of_browser_locale(tmp_path):
    training(tmp_path, "run", 0.75)
    result = sr.run_selection(runs_dir=tmp_path)
    sr.write_outputs(result, tmp_path, None, "per_fold")
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html
    assert "Experiment report" in html and "Validation AUC" in html
    assert "navigator.language" not in html and 'id="language"' not in html
    assert not any("\u4e00" <= char <= "\u9fff" for char in html)


def test_benchmark_grid():
    assert list(benchmark.combinations({})) == [[]]
    assert list(benchmark.combinations({"lr": [0.1, 0.01], "seed": [42]})) == [
        ["--lr=0.1", "--seed=42"], ["--lr=0.01", "--seed=42"]]
    for grid in ({"lr": []}, {"lr": [None]}, {"use_wandb": [1]}, {"use_w": [1]},
                 {"log": [1]}, {"fold": [4]}, {"save_dir": ["tmp"]}):
        with pytest.raises(ValueError):
            list(benchmark.combinations(grid))


def test_grid_runs_all_folds_and_keeps_results_separate(tmp_path, monkeypatch):
    calls = []
    target = tmp_path / "grid"
    monkeypatch.setattr(sys, "argv", [
        "local_benchmark.py", "--grid", '{"lr":[0.001,0.005]}', "--out_dir", str(target)])
    monkeypatch.setattr(benchmark.subprocess, "run", lambda cmd, check: calls.append(cmd))
    benchmark.main()
    assert len(calls) == 11
    for i, cmd in enumerate(calls[:-1]):
        assert cmd[1].endswith("example_neuralcdm.py")
        assert f"--lr={0.001 if i < 5 else 0.005}" in cmd
        args = dict(zip(cmd[3::2], cmd[4::2]))
        assert args == {"--dataset": "math1", "--fold": str(i % 5), "--use_wandb": "0",
                        "--log_test": "0", "--save_dir": str(target / "runs")}
    assert "--require_complete" in calls[-1]
    assert calls[-1][1].endswith("select_and_report.py")
    with pytest.raises(SystemExit):
        benchmark.main()
    assert len(calls) == 11


def test_missing_test_does_not_change_the_winner(tmp_path):
    winner = training(tmp_path, "winner", 0.78)
    training(tmp_path, "other", 0.75)
    metrics = winner / "test_metrics.json"
    metrics.unlink()
    result = sr.run_selection(runs_dir=tmp_path)
    assert result["missing"][0]["run_id"] == "winner"
    assert report_data(result, "per_fold")["groups"][0]["folds"][0]["test_auc"] is None
    with pytest.raises(ValueError, match="Missing test metrics"):
        sr.check_complete(result)
    metrics.write_text('{"fold": 1, "test_auc": 0.99}')
    with pytest.raises(ValueError, match="mismatched fold"):
        sr.run_selection(runs_dir=tmp_path)


def test_run_directories_are_unique_when_created_at_the_same_time(tmp_path, monkeypatch):
    from pycd.utils import logging

    from unittest.mock import Mock

    clock = Mock()
    clock.datetime.now.return_value = logging.datetime.datetime(2025, 1, 1)
    monkeypatch.setattr(logging, "datetime", clock)
    paths = [logging.get_experiment_dir(tmp_path, "irt", "math1") for _ in range(2)]
    assert paths[0] != paths[1]
    assert all(Path(p).is_dir() for p in paths)
