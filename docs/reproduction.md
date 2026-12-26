# Reproduction

## Training from per-fold parameters

Install pyCD from a checkout. Extract a {doc}`math dataset bundle <datasets/overview>`
at the repository root and place the matching CSV from
[Best Hyper Results](https://drive.google.com/drive/folders/105MG59zkEiRyiidJQiAfnj8CqKEi_75M?usp=sharing)
in `params/`. For Math50k, extract `Math50k.zip` before running the commands below.

The commands also accept `--dataset Grade3` and `--dataset MidMath` after extraction.
Use `--fold 0` to run just one fold or `--device cpu` to use the CPU. Reproduction
runs offline and starts each fold from its seed. Each run saves its own checkpoint
and `params.json` locally. Re-evaluate it with `python examples/predict.py --exp_dir <run>`.
The original dataset and its frozen embeddings must remain available.

Under `<out_dir>/<model>/<dataset>/`, `folds.csv` records the best validation epoch
and test metrics for each fold. `summary.csv` reports the five-fold means and sample
standard deviations (divisor 4). A single-fold run writes `fold_<index>.csv`.

### CSV format

Each model has one row per dataset and fold (0–4). Use the exact column names below.
The loader ignores extra columns such as metrics and checkpoint paths.

Every CSV includes `dataset`, `fold`, `seed`, `lr`, `batch_size`, `epochs`, `emb_dim`
and `tf32` along with the model-specific columns listed below.

The historical SACD and H2CD tables contain the runs with the highest test AUC
for each fold. For new benchmarks, select hyperparameters using validation AUC
as described in {doc}`benchmark/protocol`.

### Training settings

The optional `lr_schedule` column sets the learning rate policy for each fold.
When the column is absent, the loader uses the model's CSV default.
The examples and sweeps default to `val_auc`, which monitors validation AUC
with a plateau scheduler in max mode (patience 3, factor 0.5).
Every schedule uses validation AUC to save the best checkpoint and stops
after five epochs without improvement.

### CSCD

Download the [CSCD matrices](datasets/overview.md#cscd-matrices) and install them
after the dataset bundle. Keep the same matrix for training and prediction.
The file `cscd.csv` uses the common columns, `lr_schedule=val_auc` and `tf32=0`.
Each row trains one model with Adam for up to 30 epochs.

```bash
python examples/install_cscd_matrices.py CSCD_matrices.zip
python examples/reproduce_math.py --model cscd --dataset Math50k \
    --params_csv params/cscd.csv --out_dir examples/model_save/reproduction
```

Use the PyCD names in commands and CSV files. Match datasets to the CSCD paper
by their dimensions in Table 1 before comparing the five-fold results in Table 3.

| PyCD dataset | CSCD paper | Students | Exercises | Concepts | Skill columns |
|---|---|---:|---:|---:|---:|
| `Grade3` | Grade3 | 534 | 8,027 | 844 | 11 |
| `MidMath` | Math50K | 962 | 20,460 | 1,483 | 11 |
| `Math50k` | MidMath | 701 | 17,944 | 931 | 9 |

Compare AUC, accuracy and RMSE. CSCD does not produce a global student
mastery matrix, so the shared evaluator's DOA value is a placeholder.

### SACD

Use `sacd.csv` with `hidden_dims1`, `hidden_dims2`, `dropout1`, `dropout2`,
`gamma_concept`, `gamma_question`, `lambda_align` and `regularization_weight`.
The CSV default `train_loss` passes mean training loss to the max-mode
plateau scheduler. The published configurations enable TF32.

```bash
python examples/reproduce_math.py --model sacd --dataset Math50k \
    --params_csv params/sacd.csv --out_dir examples/model_save/reproduction
```

### Numerical precision

The `tf32` column controls CUDA matrix multiplication for the run. Hardware,
PyTorch version and GPU reduction order can affect predictions and the selected
epoch even when the random seed is fixed.

### H2CD

Use `h2cd.csv` with `feature_dim`, `layers`, `sq_layers` and `graph_dropout`.
The CSV default `constant` keeps the fold's learning rate throughout training.
The published configurations disable TF32.

H2CD constructs the student–question graph for each minibatch. Keep the batch
size and evaluation order fixed when comparing results. Sparse matrix products
can require extra memory during backpropagation.

```bash
python examples/reproduce_math.py --model h2cd --dataset Math50k \
    --params_csv params/h2cd.csv --out_dir examples/model_save/reproduction
```

## Historical checkpoint reproduction

The `reproduction/legacy` directory holds optional tools for reproducing existing paper
checkpoints of ICDM and DisenGCD. They are **not** part of the installed `pycd` package and
are not used by default; run them from a repository checkout with the repository root on
the Python path.

```{include} ../reproduction/legacy/README.md
:start-line: 1
```
