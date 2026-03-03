"""Base ModelRunner interface and runner registry."""
import os
import json
import time
import datetime
import torch
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from argparse import Namespace
from torch.utils.data import DataLoader

from pycd.preprocess.utils import set_seed
from pycd.evaluate.metrics import accuracy, auc, rmse, doa
from pycd.train.trainer import Trainer, EarlyStopping
from data.dataset import CDMDataset, load_question_mapping, load_q_matrix


class ModelRunner(ABC):
    """Abstract base class for all model runners."""

    def __init__(self, params: dict):
        self.params = params
        self.model = None
        self.optimizer = None
        self.trainer = None
        self.train_loader = None
        self.valid_loader = None
        self.test_loader = None
        self.q_matrix = None
        self.question2idx = None
        self.concept_count = 0
        self.user_count = 0

    # ---- common data loading ------------------------------------------------

    def _load_data_common(self):
        """Load id mapping, q-matrix, and user count from CSV."""
        p = self.params
        data_dir = p['data_dir']
        mapping_path = os.path.join(data_dir, 'id_mapping.json')
        q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
        train_valid_csv = os.path.join(data_dir, 'train_valid.csv')

        self.question2idx = load_question_mapping(mapping_path)
        self.q_matrix = load_q_matrix(q_matrix_path, None,
                                      num_exercises=len(self.question2idx),
                                      num_concepts=None)
        self.concept_count = self.q_matrix.shape[1]

        df_tv = pd.read_csv(train_valid_csv)
        self.user_count = int(df_tv['user_id'].max()) + 1

        # Store paths for later use
        self._train_valid_csv = train_valid_csv
        self._test_csv = os.path.join(data_dir, 'test.csv')

    def _build_standard_loaders(self):
        """Build train / valid / test DataLoaders using CDMDataset."""
        fold = self.params['fold']
        bs = self.params['batch_size']
        train_ds = CDMDataset(self._train_valid_csv, self.question2idx,
                              self.q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(self._train_valid_csv, self.question2idx,
                              self.q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(self._test_csv, self.question2idx,
                             self.q_matrix, is_test=True)
        self.train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
        self.valid_loader = DataLoader(valid_ds, batch_size=bs)
        self.test_loader = DataLoader(test_ds, batch_size=bs)
        return train_ds, valid_ds, test_ds

    # ---- public interface ---------------------------------------------------

    @abstractmethod
    def setup(self) -> None:
        """Load data, create model, optimizer, and trainer."""

    @abstractmethod
    def train(self) -> dict:
        """Run training. Return dict with at least {best_valid_metric, best_epoch}."""

    def evaluate(self) -> dict:
        """Evaluate on test set. Return {auc, accuracy, rmse, doa}."""
        p = self.params
        p['q_matrix'] = self.q_matrix
        p['eval_logs'] = self._test_csv
        metrics_auc = self.trainer.eval_epoch(
            self.test_loader, lambda m, t, pr, pa: auc(m, t, pr, pa))
        metrics_acc = self.trainer.eval_epoch(
            self.test_loader, lambda m, t, pr, pa: accuracy(m, t, pr, pa))
        metrics_rmse = self.trainer.eval_epoch(
            self.test_loader, lambda m, t, pr, pa: rmse(m, t, pr, pa))
        metrics_doa = self.trainer.eval_epoch(
            self.test_loader, lambda m, t, pr, pa: doa(m, t, pr, pa),
            extra_params=p)
        return {
            'auc': float(metrics_auc),
            'accuracy': float(metrics_acc),
            'rmse': float(metrics_rmse),
            'doa': float(metrics_doa),
        }

    def get_model(self):
        return self.model

    # ---- result persistence -------------------------------------------------

    @staticmethod
    def save_result(results_dir: str, model_name: str, dataset_name: str,
                    fold: int, result: dict, params: dict, train_time: float):
        """Save a single run result as JSON."""
        out_dir = os.path.join(results_dir, model_name, dataset_name)
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            'model': model_name,
            'dataset': dataset_name,
            'fold': fold,
            'seed': params.get('seed', 42),
            'config': {k: v for k, v in params.items()
                       if isinstance(v, (int, float, str, bool, list))},
            'metrics': result,
            'train_time_seconds': round(train_time, 2),
            'timestamp': datetime.datetime.now().isoformat(),
        }
        path = os.path.join(out_dir, f'fold_{fold}.json')
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f"Result saved to {path}")
        return path


# ---- runner registry --------------------------------------------------------

_RUNNER_MAP: dict[str, type] = {}


def _register(name: str, cls: type):
    _RUNNER_MAP[name] = cls


def get_runner(model_name: str) -> type:
    """Return the runner *class* for a given model name."""
    if model_name not in _RUNNER_MAP:
        raise ValueError(
            f"No runner registered for model '{model_name}'. "
            f"Available: {list(_RUNNER_MAP.keys())}")
    return _RUNNER_MAP[model_name]
