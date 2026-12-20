"""Build a portable report from a completed selection. No SDK or plotting packages."""

from collections import defaultdict
import json
import math
from pathlib import Path


def _history(folder):
    path = Path(folder) / "history.jsonl"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict) or type(item.get("epoch")) is not int or item["epoch"] < 1:
                continue
            values = [item.get(k) for k in ("valid_auc", "train_loss", "lr")]
            rows.append([item["epoch"]] + [v if isinstance(v, (float, int)) else None for v in values])
    return rows


def _parameters(params):
    # Keep local paths, run IDs and free-form text out of the portable file.
    choices = {"lr_schedule", "mode", "dtype", "if_type", "method", "exp_type", "cdm_type", "agg_type"}
    return {k: v for k, v in params.items() if isinstance(v, (int, float)) or k in choices}


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def report_data(result, protocol):
    candidates = defaultdict(list)
    for run in result["records"]:
        key = run["dataset"], run["model"], run["fold"]
        candidates[key].append(run)

    groups = {(r["dataset"], r["model"]): dict(summary=r, folds=[]) for r in result["summary"]}
    for selected in result["selected"]:
        pair = selected["dataset"], selected["model"]
        runs = candidates[pair + (selected["fold"],)]
        # Display the chosen run first, even under the shared-configuration protocol.
        runs.sort(key=lambda r: (r["run_id"] != selected["run_id"], -r["valid_auc"], r["run_id"]))
        trials = [dict(params=_parameters(r["hparams"]), epoch=r["best_epoch"],
                       valid=r["valid_auc"], history=_history(r["exp_dir"])) for r in runs]
        scores = {k: selected.get(k) for k in ("test_auc", "test_acc", "test_rmse", "test_doa")}
        groups[pair]["folds"].append(dict(fold=selected["fold"], trials=trials, **scores))
    return _finite(dict(protocol=protocol, groups=list(groups.values()),
                        excluded=len(result["excluded"]), missing=len(result["missing"])))


def write_report(result, protocol, path):
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    payload = json.dumps(report_data(result, protocol), allow_nan=False, separators=(",", ":"))
    # Escape the HTML script terminator even for a custom dataset name.
    Path(path).write_text(template.replace("__REPORT_JSON__", payload.replace("<", "\\u003c")),
                          encoding="utf-8")
