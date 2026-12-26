# Changelog

## 0.1.0 (unreleased)

- First public release of the pyCD benchmark.
- Preprocessing for 7 datasets and fixed splits for Grade3, MidMath and Math50k.
- Offline SACD training with per-fold CSV configurations.
- Model selection by best validation AUC (`examples/select_and_report.py`).
- Offline H2CD training with per-fold CSV configurations.
- CSCD training and checkpoint evaluation with fixed cognitive skill matrices.
- Data utilities moved from the repository-level `data` package to `pycd.data`.
- Only the Math1 sample dataset is versioned; other datasets are downloaded separately.
