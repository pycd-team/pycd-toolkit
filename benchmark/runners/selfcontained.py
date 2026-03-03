"""Group C runners: ICDM, SCD.

These models have their own training loop (model.train() returns metrics directly).
"""
import torch
import numpy as np
import pandas as pd
from argparse import Namespace
from torch.utils.data import DataLoader

from pycd.models.init_model import create_model
from pycd.evaluate.metrics import auc, accuracy, rmse, doa
from data.dataset import CDMDataset, load_question_mapping, load_q_matrix
from .base import ModelRunner, _register


# ---------------------------------------------------------------------------
# ICDM  (numpy-based custom training loop)
# ---------------------------------------------------------------------------
class ICDMRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        data_dir = p['data_dir']
        fold = p['fold']

        from pycd.models.icdm import build_graph4CE, build_graph4SE, build_graph4SC

        np_train = pd.read_csv(self._train_valid_csv)
        np_train = np_train[np_train['fold'] != fold].reset_index(drop=True)
        p['np_train'] = np_train.values.astype(np.float64)

        np_val = pd.read_csv(self._train_valid_csv)
        np_val = np_val[np_val['fold'] == fold].reset_index(drop=True)
        p['np_val'] = np_val.values.astype(np.float64)

        np_test = pd.read_csv(self._test_csv)
        p['np_test'] = np_test.values.astype(np.float64)

        p['q'] = torch.tensor(self.q_matrix).to(p['device'])
        p['stu_num'] = self.user_count
        p['prob_num'] = len(self.question2idx)
        p['know_num'] = self.concept_count
        p['q_matrix'] = self.q_matrix

        if 'dtype' not in p:
            p['dtype'] = torch.float64

        right, wrong = build_graph4SE(p)
        graph_dict = {
            'right': right,
            'wrong': wrong,
            'Q': build_graph4CE(p),
            'I': build_graph4SC(p),
        }
        p['graph_dict'] = graph_dict

        args = Namespace(**p)
        self.model, self.model_params, _ = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

    def train(self) -> dict:
        p = self.params
        test_auc, test_acc, test_rmse, test_f1, test_doa, _, best_metric, best_epoch = \
            self.model.train(
                p['np_train'], p['np_val'], p['np_test'],
                q=p['q'], batch_size=p['batch_size'],
                exp_dir=None, wandb_instance=None,
                epoch=p.get('epochs', 30), lr=p['lr'])
        self._test_results = {
            'auc': float(test_auc),
            'accuracy': float(test_acc),
            'rmse': float(test_rmse),
            'doa': float(test_doa),
        }
        return {'best_valid_metric': float(best_metric), 'best_epoch': int(best_epoch)}

    def evaluate(self) -> dict:
        return self._test_results


# ---------------------------------------------------------------------------
# SCD  (genetic algorithm based)
# ---------------------------------------------------------------------------
class SCDRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        fold = p['fold']
        bs = p['batch_size']

        train_ds = CDMDataset(self._train_valid_csv, self.question2idx,
                              self.q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(self._train_valid_csv, self.question2idx,
                              self.q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(self._test_csv, self.question2idx,
                             self.q_matrix, is_test=True)

        p['train_size'] = len(train_ds)
        p['train_loader'] = DataLoader(train_ds, batch_size=bs, shuffle=True)
        p['valid_loader'] = DataLoader(valid_ds, batch_size=bs)
        p['test_loader'] = DataLoader(test_ds, batch_size=bs)
        p['q_matrix'] = self.q_matrix

        self.train_loader = p['train_loader']
        self.valid_loader = p['valid_loader']
        self.test_loader = p['test_loader']

        args = Namespace(**p)
        self.model, self.model_params, _ = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

    def train(self) -> dict:
        p = self.params
        test_auc, test_acc, test_f1, _, best_metric, best_epoch = \
            self.model.train(
                epochs=p.get('interaction_epochs', 5),
                nn_epochs=p.get('parameter_epochs', 50),
                dir=None, lr=p['lr'],
                population_size=p.get('population_size', 20),
                ngen=p.get('ngen', 5),
                cxpb=p.get('cxpb', 0.5),
                mutpb=p.get('mutpb', 0.1),
                wandb_instance=None)
        self._test_results = {
            'auc': float(test_auc),
            'accuracy': float(test_acc),
            'rmse': 0.0,
            'doa': 0.0,
        }
        return {'best_valid_metric': float(best_metric), 'best_epoch': int(best_epoch)}

    def evaluate(self) -> dict:
        return self._test_results


# Register Group C models
_register('icdm', ICDMRunner)
_register('scd', SCDRunner)
