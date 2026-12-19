# Datasets

Only the small **Math1** dataset is included in the repository (under `data/math1/`) so
that the {doc}`../getting_started/quickstart` runs out of the box. The three math datasets with fixed splits are
ready to use after extraction. For the remaining datasets use the raw files below.

## Raw datasets

**Download:** [Google Drive](https://drive.google.com/drive/folders/1DvJBvYTXmnjl6IeavQ0at1S5FSmTXfDL?usp=sharing)

Place each raw dataset under `data/<dataset_name>/` with the file name expected by
`examples/data_preprocess.py`:

| `--dataset_name` | Expected raw file |
|---|---|
| `assist2009` | `data/assist2009/skill_builder_data_corrected_collapsed.csv` |
| `assist2012` | `data/assist2012/2012-2013-data-with-predictions-4-final.csv` |
| `junyi` | `data/junyi/junyi_ProblemLog_original.csv` (and `junyi_Exercise_table.csv`) |
| `math1` | `data/math1/math1.txt` (included) |
| `math2` | `data/math2/math2.txt` |
| `frcsub` | `data/frcsub/frcsub.txt` |
| `peiyou` (XES3G5M) | `data/peiyou/grade3_students_b_200.csv` (and `questions.json`) |

## Math datasets with fixed splits

Download from [Google Drive](https://drive.google.com/drive/folders/1yx3BLDg3Fu8QhKaLLwA0VBVRcsTrWJT4?usp=sharing).
Choose one archive per dataset. Models use the same split files and separate embeddings.

| Dataset (case-sensitive) | Grade | Students | Exercises | Concepts | Train + validation | Test | Archive |
|---|---|---:|---:|---:|---:|---:|---|
| `Grade3` | G3 | 534 | 8,027 | 844 | 19,823 | 5,043 | `Grade3.zip` |
| `MidMath` | G4–5 | 962 | 20,460 | 1,483 | 40,674 | 10,262 | `MidMath.zip` |
| `Math50k` | G7 | 701 | 17,944 | 931 | 24,291 | 6,127 | `Math50k.zip` |

Extract the archive at the repository root, e.g. `unzip MidMath.zip`.
Each archive already contains the `data/<dataset>/` prefix. If you download all
three and `SHA256SUMS`, run `sha256sum -c SHA256SUMS` in the download directory.

```text
data/MidMath/
├── train_valid.csv
├── test.csv
├── id_mapping.json
├── q_matrix.csv
└── <model>_embeddings.npz
```

Keep these files together. The CSV rows and integer IDs define the five folds
and the shared test set. Reprocessing or sorting can change predictions.
The archives contain fixed numeric inputs, with no trained model parameters.

`sacd_embeddings.npz` contains normalized `question` and `concept` matrices.

Each model reads its own `<model>_embeddings.npz` file. Extract the entire
archive so that all inputs remain aligned with the split files.

`h2cd_embeddings.npz` contains `question`, `concept` and `step` matrices.
The integer arrays `kc_row`, `kc_col`, `step_row` and `step_col` give the
concept–question and step–question incidences in the original graph order.
Rebuilding them from the output Q-matrix changes the graph.

## Statistics

Statistics of preprocessed datasets are written to `configs/data_config.json` by the
preprocessing script. With the default options (`min_seq_len=15`, `test_ratio=0.2`):

| Dataset | Students | Exercises | Concepts | Interactions |
|---|---:|---:|---:|---:|
| ASSISTments 2009 | 2,493 | 17,676 | 123 | 267,423 |
| Math1 | 4,209 | 15 | 11 | 63,135 |
| Math2 | 3,911 | 16 | 16 | 62,576 |
