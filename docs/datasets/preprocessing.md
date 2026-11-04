# Preprocessing

```bash
cd examples
python data_preprocess.py --dataset_name assist2009 --min_seq_len 15 --split_mode 1 --time_info 0
```

## Options

`--split_mode`
: How to handle a student answering the same exercise more than once. Most CD models keep
  only the first attempt.

  - `1` (default): keep the first interaction.
  - `2`: use the student's average accuracy on the exercise as the label.
  - `3`: use a weighted average of the student's accuracy on the exercise and the
    exercise's global accuracy.

  Math1 and Math2 contain one response per student and exercise, so only `split_mode=1`
  applies.

`--time_info`
: Whether to split a student's sequence by time. Existing CD models ignore time; with
  this option, a gap between two interactions longer than the threshold starts a new
  student.

  - `0` (default): ignore time.
  - `1`, `2`, `4`: split on gaps longer than 1, 2 or 4 weeks.

`--min_seq_len` (default `15`)
: Students (or split sequences) with fewer interactions are removed.

`--test_ratio` (default `0.2`)
: Fraction of each student's interactions held out as the test set.

`--n_folds` (default `5`), `--seed` (default `42`)
: Number of cross-validation folds and the random seed of the split.

## Output format

Preprocessing writes the following files to `data/<dataset_name>/` and adds an entry for
the dataset to `configs/data_config.json`:

| File | Content |
|---|---|
| `data.txt` | Intermediate per-student sequences |
| `train_valid.csv` | `user_id,question_id,correct,fold` |
| `test.csv` | `user_id,question_id,correct,fold` (`fold` is `-1`) |
| `q_matrix.csv` | `question_id,concept_ids`, e.g. `0,"[1, 10, 0, 2]"` |
| `id_mapping.json` | Mapping from original to contiguous ids |
| `que_kc_lookup.txt` | Exercise-to-concept mapping with original ids |

All ids in the CSV files are the mapped, zero-based ids.

## Splits

For each student, `test_ratio` of the interactions form the test set, which is shared by
all folds. The remaining interactions are assigned to `n_folds` folds, stratified by
answer accuracy. For fold `k`, rows with `fold == k` are the validation set and all other
rows are the training set. Models are selected on the validation set and evaluated once on
the test set; see {doc}`../benchmark/protocol`.
