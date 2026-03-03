"""Unified config loading for the benchmark system."""
import os
import yaml


_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CFG_DIR = os.path.join(os.path.dirname(__file__), 'configs')


def _load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_dataset_config(dataset_name: str) -> dict:
    """Load a dataset config and resolve data_dir to an absolute path."""
    path = os.path.join(_CFG_DIR, 'dataset', f'{dataset_name}.yaml')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset config not found: {path}")
    cfg = _load_yaml(path)
    cfg['data_dir'] = os.path.join(_PROJ_ROOT, cfg['data_dir'])
    cfg['name'] = dataset_name
    return cfg


def load_model_config(model_name: str) -> dict:
    """Load default hyperparameters for a model."""
    path = os.path.join(_CFG_DIR, 'model', f'{model_name}.yaml')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model config not found: {path}")
    return _load_yaml(path)


def load_best_params(model_name: str, dataset_name: str) -> dict | None:
    """Load best-known hyperparams for a (model, dataset) pair. Returns None if absent."""
    path = os.path.join(_CFG_DIR, 'best_params', f'{model_name}_{dataset_name}.yaml')
    if os.path.exists(path):
        return _load_yaml(path)
    return None


def build_params(model_name: str, dataset_name: str, fold: int = 0,
                 seed: int = 42, overrides: dict | None = None) -> dict:
    """
    Merge dataset config, model config, optional best params, and CLI overrides
    into a single flat parameter dict ready for a runner.
    """
    dataset_cfg = load_dataset_config(dataset_name)
    model_cfg = load_model_config(model_name)
    best = load_best_params(model_name, dataset_name) or {}

    params = {}
    # Dataset fields
    params['dataset'] = dataset_name
    params['data_dir'] = dataset_cfg['data_dir']
    params['base_dir'] = os.path.join(_PROJ_ROOT, 'data')
    params['num_users'] = dataset_cfg.get('num_users')
    params['num_questions'] = dataset_cfg.get('num_questions')
    params['num_concepts'] = dataset_cfg.get('num_concepts')

    # Model defaults (best params override model defaults)
    params.update(model_cfg)
    params.update(best)

    # Standard training params
    params['model_name'] = model_name
    params['fold'] = fold
    params['seed'] = seed
    params['device'] = 'cuda'

    # CLI overrides last
    if overrides:
        params.update(overrides)

    return params


def list_datasets() -> list[str]:
    """Return names of all configured datasets."""
    d = os.path.join(_CFG_DIR, 'dataset')
    return sorted(f.replace('.yaml', '') for f in os.listdir(d) if f.endswith('.yaml'))


def list_models() -> list[str]:
    """Return names of all configured models."""
    d = os.path.join(_CFG_DIR, 'model')
    return sorted(f.replace('.yaml', '') for f in os.listdir(d) if f.endswith('.yaml'))
