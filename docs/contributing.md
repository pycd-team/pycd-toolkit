# Contributing

Issues and pull requests are welcome at <https://github.com/pycd-team/pycd-toolkit>.

## Development setup

```bash
git clone https://github.com/pycd-team/pycd-toolkit.git
cd pycd-toolkit
pip install -e ".[test]"
pytest
```

## Adding a model

1. Implement the model in `pycd/models/<name>.py`, subclassing
   {class}`pycd.models.base.BaseCDModel` (`forward`, `loss`, `predict`, and
   `get_all_knowledge_emb` if the model produces concept-level mastery, which is needed for
   DOA).
2. Register it in `pycd/models/init_model.py` (`create_model`) and export it from
   `pycd/models/__init__.py`. Import optional dependencies lazily so that `import pycd`
   keeps working without them.
3. Add `examples/example_<name>.py` with default hyper-parameters and
   `examples/seedwandb/<name>.yaml` with the search space. The sweep metric must be
   `best_valid_auc`, and `fold` and `seed` must be search parameters. Use
   `add_tracking_args(parser)` from `wandb_utils` for local defaults. Enable
   `use_wandb: {value: 1}` only in the sweep template.
4. Add a test under `tests/` and a row to {doc}`models/overview`.

## Adding a dataset

1. Add `pycd/preprocess/<name>_preprocess.py` that converts the raw file into the
   intermediate `data.txt` format.
2. Register it in `pycd/preprocess/data_preprocess.py` and in `dname2paths` of
   `examples/data_preprocess.py`.
3. Document the raw file name and download source in {doc}`datasets/overview`.

## Documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html
```
