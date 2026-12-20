#!/usr/bin/env python
"""Select runs by validation AUC and report their test metrics.

Read local training runs by default, or use --project to query W&B.
Test metrics are never used for selection. The rule is fixed in code so the
reported numbers do not depend on how runs are sorted in the W&B UI:

1. Only completed training runs with a validation score are eligible.
   Local runs publish validation.json on completion. W&B runs must be finished.
2. The validation score is the best validation AUC over epochs, i.e. the score
   of the checkpoint that was restored and tested. It is read from the
   ``best_valid_auc`` key. For older W&B runs that did not log it, it is
   recovered as the maximum of the per-epoch ``val_metric`` / ``valid_auc`` /
   ``val_auc`` history (the summary value of those keys is the *last* epoch,
   which is not the tested checkpoint, so it is never used).
3. Ties on the validation score are broken by the earlier ``created_at``,
   then by run id.

Two selection protocols are supported; pick one before looking at test results
and state it in the paper:

* ``per_fold`` (default): for every (dataset, model, fold), pick the run with
  the highest validation score. Hyperparameters and seed may differ per fold.
* ``mean_over_folds``: for every (dataset, model), pick one configuration
  (hyperparameters and seed) by its mean validation score over folds; only
  configurations that were run on every fold are eligible.

In both cases the reported std is the spread across folds, not across seeds.

By default, local selection reads only params.json and validation.json.
For runs predating validation.json, --include_legacy extracts best_valid_auc
and best_epoch from a combined file. It ignores all test values during ranking.

Test metrics are attached only after selection. By default training runs do
not send test metrics to W&B (``--log_test 0``); they are written to
``<exp_dir>/test_metrics.json`` on the training machine, and the run's
``exp_dir`` is stored in its W&B summary. For each selected run this script
reads that file (use ``--path_map`` if the files were moved). Older runs that
logged ``test_auc`` to W&B fall back to the W&B summary. The source of each
run's test metrics is written to the ``test_source`` column.

Usage:
    python select_and_report.py [--runs_dir model_save | --project <entity>/<project>] \
        [--datasets assist2009,math1] [--models irt,mirt] \
        [--protocol per_fold|mean_over_folds] [--out_dir selection] \
        [--path_map /old/prefix=/new/prefix]
"""
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

VALID_SUMMARY_KEY = 'best_valid_auc'
VALID_HISTORY_KEYS = ('valid_auc', 'val_metric', 'val_auc')
TEST_KEYS = ('test_auc', 'test_acc', 'test_rmse', 'test_doa')

# Config keys that do not define a configuration (used by mean_over_folds).
NON_HPARAM_KEYS = {
    'fold', 'device', 'save_dir', 'data_dir', 'base_dir', 'use_wandb',
    'project_name', 'run_name', 'ckpt_path', 'log_test',
}


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def valid_score(summary, history=None):
    """Return (score, source) for a run, or (None, reason) if unavailable.

    ``history`` is an optional callable returning an iterable of per-step dicts;
    it is only called when the summary has no ``best_valid_auc``.
    """
    value = summary.get(VALID_SUMMARY_KEY)
    if _is_number(value):
        return float(value), f'summary.{VALID_SUMMARY_KEY}'
    if history is None:
        return None, 'no best_valid_auc and no history'
    best = {}
    for row in history():
        for key in VALID_HISTORY_KEYS:
            v = row.get(key)
            if _is_number(v) and (key not in best or v > best[key]):
                best[key] = float(v)
    for key in VALID_HISTORY_KEYS:
        if key in best:
            return best[key], f'max(history.{key})'
    return None, 'no validation metric in history'


def normalize_run(run_id, name, state, created_at, config, summary, history=None):
    """Build the record used for selection, or (None, reason) if ineligible."""
    base = {
        'run_id': run_id,
        'run_name': name,
        'created_at': created_at or '',
        'dataset': config.get('dataset'),
        'model': config.get('model_name'),
        'fold': config.get('fold'),
        'seed': config.get('seed'),
    }
    if state != 'finished':
        return None, dict(base, reason=f'state={state}')
    for key in ('dataset', 'model', 'fold'):
        if base[key] is None:
            return None, dict(base, reason=f'config has no {key}')
    score, source = valid_score(summary, history)
    if score is None:
        return None, dict(base, reason=source)
    record = dict(base)
    record['valid_auc'] = score
    record['valid_source'] = source
    record['best_epoch'] = summary.get('best_epoch')
    for key in TEST_KEYS:
        record[key] = summary.get(key)
    record['ckpt_path'] = summary.get('ckpt_path')
    record['exp_dir'] = summary.get('exp_dir')
    record['hparams'] = {k: v for k, v in sorted(config.items())
                         if k not in NON_HPARAM_KEYS and not str(k).startswith('_')}
    return record, None


def _map_path(path, path_map):
    for old, new in path_map or ():
        if path.startswith(old):
            return new + path[len(old):]
    return path


def attach_test_metrics(selected, path_map=None):
    """Attach test metrics to already selected runs.

    Reads ``<exp_dir>/test_metrics.json`` written by the training script; falls
    back to test metrics stored in the W&B summary for older runs. Selection
    must be finished before this is called, so test metrics cannot affect it.
    """
    out = []
    for rec in selected:
        rec = dict(rec)
        local = None
        if rec.get('exp_dir'):
            path = os.path.join(_map_path(rec['exp_dir'], path_map), 'test_metrics.json')
            if os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        local = json.load(f)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Cannot read {path}: {exc}") from exc
                if not isinstance(local, dict) or local.get('fold', rec['fold']) != rec['fold']:
                    raise ValueError(f"Invalid test record or mismatched fold in {path}")
        if local is not None:
            for key in TEST_KEYS:
                rec[key] = local.get(key)
            rec['test_source'] = 'local'
        elif _is_number(rec.get('test_auc')):
            rec['test_source'] = 'wandb'
        else:
            for key in TEST_KEYS:
                rec[key] = None
            rec['test_source'] = 'missing'
        out.append(rec)
    return out


def _rank_key(rec):
    # Higher validation first, then earlier creation, then run id.
    return (-rec['valid_auc'], rec['created_at'], rec['run_id'])


def select_per_fold(records):
    groups = defaultdict(list)
    for rec in records:
        groups[(rec['dataset'], rec['model'], rec['fold'])].append(rec)
    selected = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        best = sorted(groups[key], key=_rank_key)[0]
        selected.append(dict(best, n_candidates=len(groups[key])))
    return selected


def select_mean_over_folds(records):
    by_model = defaultdict(list)
    for rec in records:
        by_model[(rec['dataset'], rec['model'])].append(rec)

    selected = []
    for (dataset, model) in sorted(by_model, key=lambda k: tuple(str(x) for x in k)):
        recs = by_model[(dataset, model)]
        all_folds = sorted({r['fold'] for r in recs}, key=str)
        configs = defaultdict(dict)  # config_key -> fold -> best run on that fold
        for rec in sorted(recs, key=_rank_key):
            ckey = json.dumps(rec['hparams'], sort_keys=True, default=str)
            configs[ckey].setdefault(rec['fold'], rec)
        complete = {k: v for k, v in configs.items() if set(v) == set(all_folds)}
        if not complete:
            print(f'[warn] {dataset}/{model}: no configuration covers all folds {all_folds}; skipped')
            continue

        def config_rank(item):
            ckey, per_fold = item
            mean_valid = sum(r['valid_auc'] for r in per_fold.values()) / len(per_fold)
            first_created = min(r['created_at'] for r in per_fold.values())
            return (-mean_valid, first_created, ckey)

        ckey, per_fold = sorted(complete.items(), key=config_rank)[0]
        mean_valid = sum(r['valid_auc'] for r in per_fold.values()) / len(per_fold)
        for fold in all_folds:
            selected.append(dict(per_fold[fold], config_mean_valid_auc=mean_valid,
                                 n_candidates=len(complete)))
    return selected


def summarize(selected):
    groups = defaultdict(list)
    for rec in selected:
        groups[(rec['dataset'], rec['model'])].append(rec)
    rows = []
    for (dataset, model) in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        recs = groups[(dataset, model)]
        row = {'dataset': dataset, 'model': model, 'n_folds': len(recs)}
        for key in ('valid_auc',) + TEST_KEYS:
            vals = [float(r[key]) for r in recs if _is_number(r.get(key))]
            if vals:
                mean = sum(vals) / len(vals)
                std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
                row[f'{key}_mean'] = mean
                row[f'{key}_std'] = std
        rows.append(row)
    return rows


def local_records(directory, datasets=None, models=None, include_legacy=False):
    """Scan validation records. The optional legacy reader extracts two validation fields."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError(f"Local run directory does not exist: {root}")
    records, excluded = [], []
    for params in sorted(root.rglob("params.json")):
        folder = params.parent
        run_id = str(folder.relative_to(root)) if folder != root else root.name
        try:
            config = json.loads(params.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("invalid params.json")
            if datasets and config.get("dataset") not in datasets:
                continue
            if models and config.get("model_name") not in models:
                continue
            marker = folder / "validation.json"
            if marker.is_file():
                val = json.loads(marker.read_text(encoding="utf-8"))
            elif include_legacy and (folder / "model.pth").is_file() and not (folder / "history.jsonl").exists():
                # Historical training runs stored validation and test values together.
                # Never pass that combined dictionary to the ranking functions.
                combined = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
                if not isinstance(combined, dict) or combined.get("fold") != config.get("fold"):
                    raise ValueError("invalid historical record")
                val = {key: combined.get(key) for key in ("best_valid_auc", "best_epoch")}
            else:
                raise ValueError("no validation.json (incomplete, replay or older run)")
            if not isinstance(val, dict) or type(val.get("best_epoch")) is not int or val["best_epoch"] < 1:
                raise ValueError("missing best training epoch")
            if type(config.get("fold")) is not int or config["fold"] not in range(5):
                raise ValueError("invalid fold")
            if not isinstance(val.get("created_at", ""), str):
                raise ValueError("invalid creation time")
            if any(not isinstance(config.get(key), str) for key in ("model_name", "dataset")):
                raise ValueError("invalid model or dataset")
            summary = dict(best_valid_auc=val.get("best_valid_auc"), best_epoch=val["best_epoch"],
                           exp_dir=str(folder), ckpt_path=str(folder / "model.pth"))
            rec, exc = normalize_run(run_id, folder.name, "finished", val.get("created_at"),
                                     config, summary)
            if rec is None:
                excluded.append(exc)
            else:
                records.append(rec)
        except (OSError, ValueError) as error:
            excluded.append(dict(run_id=run_id, reason=str(error)))
    return records, excluded


def fetch_records(project, datasets=None, models=None):
    from wandb_utils import require_wandb
    api = require_wandb().Api()
    records, excluded = [], []
    for run in api.runs(project):
        config = {k: v for k, v in run.config.items()}
        if datasets and config.get('dataset') not in datasets:
            continue
        if models and config.get('model_name') not in models:
            continue
        summary = dict(run.summary)
        history = lambda run=run: run.scan_history(keys=None)
        rec, exc = normalize_run(run.id, run.name, run.state, run.created_at,
                                 config, summary, history)
        if rec is not None:
            records.append(rec)
        else:
            excluded.append(exc)
    return records, excluded


def _write_csv(path, rows):
    import csv
    if not rows:
        open(path, 'w').close()
        return
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, sort_keys=True, default=str) if isinstance(v, dict) else v)
                             for k, v in row.items()})


def run_selection(project=None, datasets=None, models=None, protocol='per_fold', path_map=None,
                  runs_dir=None, include_legacy=False):
    """Fetch runs, select by validation AUC, then attach test metrics.

    Returns a dict with ``records`` (eligible runs), ``excluded``, ``selected``
    (with test metrics), ``missing`` (selected runs without test metrics) and
    ``summary`` (mean/std over folds). Used by ``main`` and by
    ``selection_report.ipynb``.
    """
    if project is None:
        runs_dir = runs_dir or Path(__file__).resolve().parent / 'model_save'
        records, excluded = local_records(runs_dir, datasets, models, include_legacy)
    else:
        if runs_dir is not None or include_legacy:
            raise ValueError("Choose one source, --runs_dir or --project")
        records, excluded = fetch_records(project, datasets, models)
    if protocol == 'per_fold':
        selected = select_per_fold(records)
    elif protocol == 'mean_over_folds':
        selected = select_mean_over_folds(records)
    else:
        raise ValueError(f'unknown protocol: {protocol}')
    # Test metrics are read only after selection is final.
    selected = attach_test_metrics(selected, path_map if project else None)
    missing = [r for r in selected if r['test_source'] == 'missing']
    return {'runs_dir': str(Path(runs_dir).resolve()) if runs_dir else None,
            'records': records, 'excluded': excluded, 'selected': selected,
            'missing': missing, 'summary': summarize(selected)}


def write_outputs(result, out_dir, project, protocol, path_map=None):
    """Write the selection tables, metadata and a standalone report for local runs."""
    if not result['selected']:
        raise ValueError("No runs selected. Check the input directory or project and the protocol.")
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, 'selected_runs.csv'), result['selected'])
    _write_csv(os.path.join(out_dir, 'summary.csv'), result['summary'])
    _write_csv(os.path.join(out_dir, 'excluded_runs.csv'), result['excluded'])
    with open(os.path.join(out_dir, 'selection_meta.json'), 'w') as f:
        json.dump({'project': project, 'runs_dir': result.get('runs_dir'), 'protocol': protocol,
                   'n_eligible': len(result['records']), 'n_excluded': len(result['excluded']),
                   'n_selected': len(result['selected']), 'n_missing_test': len(result['missing']),
                   'path_map': ['='.join(p) for p in (path_map or [])]}, f, indent=2)

    if project is None:
        from local_report import write_report
        write_report(result, protocol, Path(out_dir) / "report.html")


def check_complete(result):
    """Require a full five-fold report, even if an agent exited successfully."""
    groups = defaultdict(set)
    for rec in result['selected']:
        groups[(rec['dataset'], rec['model'])].add(rec['fold'])
        if not all(_is_number(rec.get(k)) for k in TEST_KEYS):
            raise ValueError(f"Missing test metrics for {rec['run_id']}. "
                             "Check test_metrics.json or --path_map.")
    if not groups:
        raise ValueError("No runs selected. Check the run directory or project.")
    for (dataset, model), folds in groups.items():
        if folds != set(range(5)):
            raise ValueError(f"{dataset}/{model}: expected folds 0 to 4, got {sorted(folds, key=str)}. "
                             "Check for failed or unfinished runs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--runs_dir', help='Local experiment directory (default: examples/model_save)')
    source.add_argument('--project', help='W&B path, e.g. entity/pycd-experiments')
    parser.add_argument('--include_legacy', action='store_true',
                        help='Extract validation fields from older combined test_metrics.json files')
    parser.add_argument('--datasets', default=None, help='comma-separated filter')
    parser.add_argument('--models', default=None, help='comma-separated filter (model_name)')
    parser.add_argument('--protocol', choices=['per_fold', 'mean_over_folds'], default='per_fold')
    parser.add_argument('--out_dir', default='selection')
    parser.add_argument('--require_complete', action='store_true',
                        help='Require all five folds and their test metrics before writing reports')
    parser.add_argument('--path_map', action='append', default=[],
                        help='OLD=NEW prefix replacement for exp_dir, if model_save/ was moved; repeatable')
    args = parser.parse_args()
    path_map = [tuple(p.split('=', 1)) for p in args.path_map]

    datasets = set(args.datasets.split(',')) if args.datasets else None
    models = set(args.models.split(',')) if args.models else None
    try:
        result = run_selection(args.project, datasets, models, args.protocol, path_map,
                               args.runs_dir, args.include_legacy)
        if args.require_complete:
            check_complete(result)
        if not result['selected']:
            parser.error("No eligible runs. Check --runs_dir or --project. For older local runs try --include_legacy.")
    except ValueError as exc:
        parser.error(str(exc))
    missing = result['missing']
    if missing:
        print(f'[warn] {len(missing)} selected runs have no test metrics '
              f'(test_metrics.json not found; check --path_map): '
              + ', '.join(r['run_id'] for r in missing))
    write_outputs(result, args.out_dir, args.project, args.protocol, path_map)

    print(f"eligible runs: {len(result['records'])}, excluded: {len(result['excluded'])}, "
          f"selected: {len(result['selected'])} (protocol={args.protocol})")
    for row in result['summary']:
        print(f"{row['dataset']:>12} {row['model']:>10}  folds={row['n_folds']}  "
              f"valid={row.get('valid_auc_mean', float('nan')):.4f}  "
              f"test_auc={row.get('test_auc_mean', float('nan')):.4f}±{row.get('test_auc_std', float('nan')):.4f}")
    if args.project is None:
        print(f"Open {(Path(args.out_dir) / 'report.html').resolve()} in a browser.")
    else:
        print(f'written to {args.out_dir}/')


if __name__ == '__main__':
    main()
