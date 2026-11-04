# Datasets

Only the small **Math1** dataset is included in the repository (under `data/math1/`) so
that the {doc}`../getting_started/quickstart` runs out of the box. All other datasets must
be downloaded and preprocessed.

**Download:** [Google Drive](https://drive.google.com/drive/folders/1DvJBvYTXmnjl6IeavQ0at1S5FSmTXfDL?usp=sharing)

Place each raw dataset under `data/<dataset_name>/` with the file name expected by
`examples/data_preprocess.py`:

| `--dataset_name` | Expected raw file |
|---|---|
| `assist2009` | `data/assist2009/skill_builder_data_corrected_collapsed.csv` |
| `assist2012` | `data/assist2012/2012-2013-data-with-predictions-4-final.csv` |
| `assist2017` | `data/assist2017/anonymized_full_release_competition_dataset.csv` |
| `junyi` | `data/junyi/junyi_ProblemLog_original.csv` (and `junyi_Exercise_table.csv`) |
| `ednet` | `data/ednet/` (directory of per-user files) |
| `nips_task34` | `data/nips_task34/train_task_3_4.csv` (and `metadata/`) |
| `slp_math` | `data/slp_math/term-mat.csv` |
| `math1` | `data/math1/math1.txt` (included) |
| `math2` | `data/math2/math2.txt` |
| `frcsub` | `data/frcsub/frcsub.txt` |
| `peiyou` (XES3G5M) | `data/peiyou/grade3_students_b_200.csv` (and `questions.json`) |
| `jiuzhang_g3` | `data/jiuzhang_g3/grade_3_data_en.csv` |
| `jiuzhang_g4_g5` | `data/jiuzhang_g4_g5/grade_4_5_data.csv` |
| `jiuzhang_g7` | `data/jiuzhang_g7/grade_7_data.csv` |

## Statistics

Statistics of preprocessed datasets are written to `configs/data_config.json` by the
preprocessing script. With the default options (`split_mode=1`, `time_info=0`,
`min_seq_len=15`):

| Dataset | Students | Exercises | Concepts | Interactions |
|---|---:|---:|---:|---:|
| ASSISTments 2009 | 2,493 | 17,676 | 123 | 267,423 |
| ASSISTments 2017 | 1,702 | 3,162 | 102 | 390,281 |
| Math1 | 4,209 | 15 | 11 | 63,135 |
| Math2 | 3,911 | 16 | 16 | 62,576 |
