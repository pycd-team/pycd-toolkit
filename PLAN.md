# PYCD Benchmark Refactoring Plan

## Goal
One command runs any (model, dataset, fold) combination; one script produces the full benchmark table.

```bash
# Single run
python benchmark/run.py --model neuralcdm --dataset assist2009 --fold 0

# Full benchmark
python benchmark/run_all.py --models all --datasets all --folds 0,1,2,3,4

# Aggregate results into main table
python benchmark/aggregate.py --results_dir results/
```

---

## Phase 1: Unified Config System

Create `benchmark/configs/` with three layers:

### 1.1 Dataset configs (`benchmark/configs/dataset/`)
One YAML per dataset. Derived from current `configs/data_config.json`:
```yaml
# benchmark/configs/dataset/assist2009.yaml
num_users: 2493
num_questions: 17676
num_concepts: 123
data_dir: data/assist2009
train_valid_file: train_valid.csv
test_file: test.csv
q_matrix_file: q_matrix.csv
id_mapping_file: id_mapping.json
```

### 1.2 Model default configs (`benchmark/configs/model/`)
One YAML per model. Extracted from current `examples/seedwandb/*.yaml` + `init_model.py`:
```yaml
# benchmark/configs/model/neuralcdm.yaml
hidden_dims: [512, 256]
dropout: [0.5, 0.5]
lr: 0.002
batch_size: 256
epochs: 30
```

### 1.3 Best params per (model, dataset) (`benchmark/configs/best_params/`)
```yaml
# benchmark/configs/best_params/neuralcdm_assist2009.yaml
hidden_dims: [512, 256]
dropout: [0.5, 0.5]
lr: 0.001
batch_size: 128
epochs: 30
```

---

## Phase 2: Model Training Groups

The 12 models fall into 4 training patterns. We create a unified `ModelRunner` base class with group-specific subclasses:

### Group A: Standard Trainer
**Models**: IRT, MIRT, DINA, NeuralCDM, KaNCD, KSCD
**Flow**: CDMDataset → create_model() → Trainer.fit() → Trainer.eval_epoch()

### Group B: Graph-enhanced Trainer
**Models**: RCD (RCDDataset + graph), DisenGCD (Trainer4DisenGCD + meta-graph), ORCDF (CDMDataset + response graph)
**Flow**: Build graphs → Dataset → create_model(graph_args) → Trainer.fit(extra_inputs)

### Group C: Self-contained Training
**Models**: ICDM (numpy-based), SCD (genetic algorithm)
**Flow**: Prepare data → model.train() → returns metrics directly

### Group D: Multi-stage Training
**Models**: HyperCDM
**Flow**: CDMDataset → model → hyper_build() → train_model()

### Runner Interface:
```python
class ModelRunner:
    def setup(self, model_cfg, dataset_cfg, fold) -> None
    def train(self) -> dict          # returns {train_loss, val_metric, ...}
    def evaluate(self, split='test') -> dict  # returns {auc, acc, rmse, doa}
    def get_model(self) -> BaseCDModel
```

---

## Phase 3: Unified Entry Point

### `benchmark/run.py`
```python
def run_single(model_name, dataset_name, fold, config_override=None):
    dataset_cfg = load_config(f'benchmark/configs/dataset/{dataset_name}.yaml')
    model_cfg = load_config(f'benchmark/configs/best_params/{model_name}_{dataset_name}.yaml')

    runner = get_runner(model_name)  # returns appropriate ModelRunner subclass
    runner.setup(model_cfg, dataset_cfg, fold)
    train_result = runner.train()
    test_result = runner.evaluate(split='test')

    save_result(results_dir, model_name, dataset_name, fold, test_result)
    return test_result
```

### `benchmark/run_all.py`
Iterates over all (model, dataset, fold) combinations, optionally parallel.

### `benchmark/aggregate.py`
Reads all result JSONs, computes mean±std across folds, generates LaTeX table.

---

## Phase 4: Standardized Result Format

Each run saves:
```json
// results/{model}/{dataset}/fold_{i}.json
{
    "model": "neuralcdm",
    "dataset": "assist2009",
    "fold": 0,
    "seed": 42,
    "config": { ... },
    "metrics": {
        "auc": 0.7823,
        "accuracy": 0.7156,
        "rmse": 0.4312,
        "doa": 0.6845
    },
    "train_time_seconds": 123.4,
    "peak_memory_mb": 1024,
    "timestamp": "2026-03-02T10:00:00"
}
```

---

## Phase 5: Code Cleanup

1. **Remove commented-out code** in `wandb_train_test.py` (currently ~500 lines of comments)
2. **English-only** docstrings and comments for open-source readiness
3. **Remove `model_placeholder3.py`**
4. **Consolidate** `data/` module into `pycd/data/` (currently split across two locations)
5. **Type hints** on public APIs
6. **`pycd/models/__init__.py`** should export all models (currently only exports NeuralCDM)

---

## File Structure After Refactoring

```
PYCD/
├── pycd/                          # Core library (cleaned up)
│   ├── models/                    # 12 models (cleaned, documented)
│   ├── data/                      # Unified data module (merged from data/)
│   ├── train/                     # Trainer classes
│   ├── evaluate/                  # Metrics
│   ├── preprocess/                # Dataset preprocessors
│   └── utils/
├── benchmark/                     # NEW: Benchmark infrastructure
│   ├── configs/
│   │   ├── dataset/               # Per-dataset configs
│   │   ├── model/                 # Per-model default configs
│   │   └── best_params/           # Best (model, dataset) configs
│   ├── runners/                   # Model-group-specific runners
│   │   ├── base.py                # ModelRunner base class
│   │   ├── standard.py            # Group A
│   │   ├── graph.py               # Group B
│   │   ├── selfcontained.py       # Group C
│   │   └── multistage.py          # Group D
│   ├── analysis/                  # Analysis scripts for insights
│   │   ├── cold_start.py
│   │   ├── doa_vs_auc.py
│   │   └── efficiency.py
│   ├── run.py                     # Single experiment runner
│   ├── run_all.py                 # Full benchmark runner
│   └── aggregate.py               # Results aggregation
├── data/                          # Raw data files
├── results/                       # Experiment results
├── examples/                      # Keep for backward compat
└── configs/                       # Keep for backward compat
```

---

## Implementation Order

| Step | Task | Depends On |
|------|------|------------|
| 1 | Create `benchmark/configs/` from existing configs | - |
| 2 | Implement `ModelRunner` base + Group A (standard) runner | Step 1 |
| 3 | Implement `run.py` + `aggregate.py` | Step 2 |
| 4 | Verify Group A models work end-to-end | Step 3 |
| 5 | Implement Group B runner (RCD, DisenGCD, ORCDF) | Step 4 |
| 6 | Implement Group C runner (ICDM, SCD) | Step 4 |
| 7 | Implement Group D runner (HyperCDM) | Step 4 |
| 8 | Implement `run_all.py` with parallel support | Step 5-7 |
| 9 | Code cleanup (comments, exports, merge data/) | Step 8 |
| 10 | Analysis scripts (cold_start, doa_vs_auc, efficiency) | Step 8 |
