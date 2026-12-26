"""Exercise the tracking and sweep entry points without an account or SDK."""

from argparse import Namespace
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

import generate_sweeps as sweeps
import run_sweeps
from wandb_utils import init_wandb_run


def test_tracking_is_optional_but_an_explicit_request_cannot_fail_silently(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    assert init_wandb_run({"use_wandb": 0}) is None
    with pytest.raises(ImportError, match="pip install"):
        init_wandb_run({"use_wandb": 1})


@pytest.mark.parametrize("script", sorted(EXAMPLES.glob("example_*.py")), ids=lambda p: p.stem)
def test_examples_default_to_local_logging(script, monkeypatch):
    import wandb_train_test

    train = Mock()
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setattr(wandb_train_test, "main", train)
    monkeypatch.setattr(sys, "argv", [str(script)])
    runpy.run_path(str(script), run_name="__main__")
    params = train.call_args.args[0]
    assert params["use_wandb"] == params["log_test"] == 0


def test_run_project(monkeypatch):
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.delenv("WANDB_SWEEP_ID", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    params = dict(model_name="neuralcdm", use_wandb=1)
    init_wandb_run(params)
    sdk.init.assert_called_with(project="pycd-neuralcdm")
    monkeypatch.setenv("WANDB_PROJECT", "my-project")
    init_wandb_run(params)
    sdk.init.assert_called_with(project="my-project")
    init_wandb_run(dict(params, project_name="explicit"))
    sdk.init.assert_called_with(project="explicit")
    monkeypatch.setenv("WANDB_SWEEP_ID", "abc")
    init_wandb_run(params)
    sdk.init.assert_called_with()


@pytest.mark.parametrize("template", sorted((EXAMPLES / "seedwandb").glob("*.yaml")),
                         ids=lambda p: p.stem)
def test_template_arguments(template, monkeypatch):
    import wandb_train_test

    config = yaml.safe_load(template.read_text())
    script = EXAMPLES / config["program"]
    argv = [str(script)]
    for key, spec in config["parameters"].items():
        if spec.get("distribution") == "log_uniform_values":
            assert 0 < spec["min"] < spec["max"]
            value = spec["min"]
        else:
            value = spec["value"] if "value" in spec else spec["values"][0]
        argv.append(f"--{key}={value}")
    train = Mock()
    monkeypatch.setattr(wandb_train_test, "main", train)
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")
    params = train.call_args.args[0]
    assert params["use_wandb"] == 1
    assert params["log_test"] == 0
    assert config["metric"] == {"goal": "maximize", "name": "best_valid_auc"}


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    cli = tmp_path / "wandb"
    cli.write_text('#!/bin/sh\necho "$@" >> calls\n')
    cli.chmod(0o755)
    sdk = Mock()
    sdk.sweep.side_effect = ["a", "b"]
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    args = Namespace(
        create=True, model_names="neuralcdm", dataset="math1", folds="0,1",
        src_dir=EXAMPLES / "seedwandb", all_dir=Path("all_sweeps"), run_cap=1,
        entity="team", project_name="project", gpu_ids="", launch_file=Path("all_start.sh"),
    )
    return sdk, args


@pytest.mark.parametrize("use_env", [False, True])
def test_create_and_run_agents(launcher, use_env, monkeypatch, capsys):
    sdk, args = launcher
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    if use_env:
        monkeypatch.setenv("WANDB_API_KEY", "private-test-value")
    sweeps.main(args)
    sdk.login.assert_called_once_with(verify=True)
    assert sdk.sweep.call_count == 2
    for fold, call in enumerate(sdk.sweep.call_args_list):
        config = call.args[0]
        assert config["run_cap"] == 1
        assert config["parameters"]["fold"] == {"value": fold}
        assert config["parameters"]["dataset"] == {"value": "math1"}
        assert call.kwargs == {"entity": "team", "project": "project"}
    output = capsys.readouterr().out
    for name in ("all_start.sh", "run_agents.sh", "sweep_ids.txt"):
        output += Path(name).read_text()
    assert "WANDB_API_KEY" not in output and "private-test-value" not in output
    assert "CUDA_VISIBLE_DEVICES" not in output
    subprocess.run(["bash", "run_agents.sh"], check=True)
    assert Path("calls").read_text().splitlines() == [
        "agent --count 1 team/project/a", "agent --count 1 team/project/b"
    ]


def test_missing_login_stops_before_creation(launcher):
    sdk, args = launcher
    sdk.errors.Error = RuntimeError
    sdk.login.side_effect = RuntimeError("Run wandb login")
    with pytest.raises(SystemExit, match="wandb login"):
        sweeps.main(args)
    sdk.sweep.assert_not_called()
    assert not Path("run_agents.sh").exists()


def test_failed_creation_cannot_start_stale_agents(launcher):
    sdk, args = launcher
    Path("run_agents.sh").touch()
    args.dataset = "missing-dataset"
    with pytest.raises(FileNotFoundError, match="train_valid.csv"):
        sweeps.main(args)
    sdk.login.assert_not_called()
    args.dataset = "math1"
    sdk.sweep.side_effect = ["first", RuntimeError("creation failed")]
    with pytest.raises(RuntimeError, match="creation failed"):
        sweeps.main(args)
    assert not Path("run_agents.sh").exists()


def test_log_parser_and_gpu_workers(launcher):
    log = Path("create.log")
    log.write_text(
        "wandb: Creating sweep from: all_sweeps/math1_neuralcdm_0.yaml\n"
        "wandb: Run sweep agent with: wandb agent team/project/id\n"
    )
    paths = list(run_sweeps.paths_from_log(log, "math1", "neuralcdm"))
    assert paths == ["team/project/id"]
    assert not list(run_sweeps.paths_from_log(log, "math1", "irt"))
    Path("wandb").write_text('#!/bin/sh\nexit "$CUDA_VISIBLE_DEVICES"\n')
    run_sweeps.write_agent_script("agents.sh", paths * 2, "0,1")
    assert subprocess.run(["bash", "agents.sh"]).returncode != 0
