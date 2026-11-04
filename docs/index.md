# pyCD

pyCD is a benchmark and PyTorch library for **cognitive diagnosis (CD)** models in
intelligent education. It provides unified data preprocessing, a common model
interface, a shared training and evaluation pipeline, and a fixed reporting protocol
so that CD models can be compared fairly across datasets. Besides response-prediction
metrics, pyCD evaluates the knowledge-concept (KC) level mastery estimates of each model
with the Degree of Agreement (DOA).

pyCD accompanies the paper *pyCD: A Unified Benchmark for Reliable Evaluation of
Cognitive Diagnosis Models* (NeurIPS 2026, Datasets and Benchmarks Track); see
{doc}`citation`.

**Highlights**

- 13 cognitive diagnosis models, from classical psychometric models (IRT, MIRT, DINA)
  to recent neural and graph-based models.
- Preprocessing scripts for 14 public and proprietary educational datasets, with a
  unified output format and 5-fold cross-validation splits.
- Standard metrics: AUC, accuracy, RMSE and degree of agreement (DOA).
- Hyper-parameter search with Weights & Biases sweeps, and a selection script that
  chooses runs by validation AUC only, never by test metrics.

```{toctree}
:maxdepth: 2
:caption: Getting started

getting_started/installation
getting_started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide

datasets/overview
datasets/preprocessing
models/overview
```

```{toctree}
:maxdepth: 2
:caption: Benchmark

benchmark/protocol
benchmark/sweeps
benchmark/reporting
benchmark/results
analysis
reproduction
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
contributing
changelog
citation
```
