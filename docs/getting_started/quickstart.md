# Quickstart

This page trains NeuralCDM on the **Math1** sample that ships with the repository.
The first run needs no external data or W&B account.

## 1. Train and evaluate a model

The example scripts live in `examples/` and use paths relative to that directory.

```bash
cd examples
python example_neuralcdm.py --dataset math1 --fold 0 --use_wandb 0
```

The script trains on the training part of fold 0, keeps the checkpoint with the best
validation AUC, and evaluates it on the held-out test set:

```text
Fold 0 Test AUC: ..., Test Accuracy: ..., Test RMSE: ..., Test DOA: ...
```

The checkpoint, configuration and test predictions are saved under
`examples/model_save/<model>/<run_name>/`.

Every model has an `example_<model>.py` script with its default hyper-parameters.
Run `python example_<model>.py --help` to list them. NeuralCDM defaults to Math1,
fold 0 and local training. Set `--use_wandb 0` explicitly for local training
with other models. To track experiments, install the `wandb` extra and use
`--use_wandb 1`. See {doc}`../benchmark/sweeps` for login, offline logging
and five-fold sweeps.

### Evaluate a saved checkpoint

`predict.py` evaluates saved weights without training. It rebuilds the model from the
arguments the run saved in `params.json`:

```bash
python predict.py --exp_dir model_save/neuralcdm/<run_name>
```

For runs trained before `params.json` was saved, take the arguments from W&B instead:
`python predict.py --wandb_run <entity>/<project>/<run_id> --ckpt <path/to/model.pth>`.
The weights are loaded strictly; the checkpoint's validation AUC and test metrics are
printed and saved to a new run directory. Nothing is sent to W&B.

## 2. Use another dataset

Download the raw data (see {doc}`../datasets/overview`), place it under
`data/<dataset>/`, then preprocess it:

```bash
cd examples
python data_preprocess.py --dataset_name assist2009 --min_seq_len 15
python example_neuralcdm.py --dataset assist2009 --use_wandb 0
```

See {doc}`../datasets/preprocessing` for the preprocessing options.

## 3. Use the library directly

All models share the {class}`pycd.models.base.BaseCDModel` interface and can be built
by name with `create_model`:

```python
from argparse import Namespace
from pycd.models.init_model import create_model

args = Namespace(model_name="irt", value_range=None, a_range=None,
                 lr=1e-3, batch_size=128, epochs=10, fold=0)
model, model_params, optimizer = create_model(
    args, concept_count=11, exercise_count=15, user_count=4209
)
```

`create_model` returns the model, the hyper-parameters used (for logging) and an
optimizer configured for that model.

The arguments each model expects are the ones defined in its `examples/example_<model>.py`.
`examples/wandb_train_test.py` shows the full pipeline: loading data with
{class}`pycd.data.dataset.CDMDataset`, training with {class}`pycd.train.trainer.Trainer`
and evaluating with the functions in {mod}`pycd.evaluate.metrics`.
