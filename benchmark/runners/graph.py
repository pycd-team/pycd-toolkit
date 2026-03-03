"""Group B runners: RCD, DisenGCD, ORCDF.

These models require graph construction before training.
"""
import os
import json
import pickle
import torch
import numpy as np
import scipy as sp
from argparse import Namespace
from torch.utils.data import DataLoader

from pycd.models.init_model import create_model
from pycd.train.trainer import Trainer, Trainer4DisenGCD, EarlyStopping
from pycd.evaluate.metrics import auc
from data.dataset import CDMDataset, RCDDataset, load_question_mapping, load_q_matrix
from data.utils import batch_convert_to_rcd_json
from data.graph_utils import (
    construct_local_map, ensure_rcd_graph_files,
    construct_kc_kc_graph, construct_kc_ques_graph,
    construct_stu_ques_graph, process_edge, disengcd_get_file,
)
from .base import ModelRunner, _register


# ---------------------------------------------------------------------------
# RCD
# ---------------------------------------------------------------------------
class RCDRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        data_dir = p['data_dir']
        base_dir = p['base_dir']

        # RCD-specific id counts from mapping
        mapping_path = os.path.join(data_dir, 'id_mapping.json')
        with open(mapping_path, 'r', encoding='utf-8') as f:
            id_mapping = json.load(f)
        p['exer_n'] = len(id_mapping.get('questions', {}))
        p['knowledge_n'] = len(id_mapping.get('concepts', {}))
        p['student_n'] = len(id_mapping.get('uid', {}))
        p['gpu'] = 0

        # Build RCD graph files
        ensure_rcd_graph_files(p['dataset'], base_dir)
        local_map = construct_local_map(p['dataset'], base_dir)
        p['local_map'] = local_map

        # Convert CSV to JSON for RCDDataset
        batch_convert_to_rcd_json(data_dir)
        train_json = os.path.join(data_dir, 'train_valid.json')
        test_json = os.path.join(data_dir, 'test.json')
        self.train_loader = DataLoader(RCDDataset(train_json),
                                       batch_size=p['batch_size'], shuffle=True)
        self.valid_loader = DataLoader(RCDDataset(train_json),
                                       batch_size=p['batch_size'])
        self.test_loader = DataLoader(RCDDataset(test_json),
                                      batch_size=p['batch_size'])

        p['q_matrix'] = self.q_matrix
        args = Namespace(**p)
        self.model, self.model_params, self.optimizer = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5)
        early_stop = EarlyStopping(patience=5, mode='max')

        self.trainer = Trainer(
            model=self.model, optimizer=self.optimizer,
            scheduler=scheduler, device=p['device'],
            early_stop=early_stop, ckpt_path=None)

    def train(self) -> dict:
        best_metric = None
        best_epoch = -1
        epochs = self.params.get('epochs', 20)
        for epoch in range(1, epochs + 1):
            loss = self.trainer.train_epoch(self.train_loader)
            val = self.trainer.eval_epoch(
                self.valid_loader, lambda m, t, pr, pa: auc(m, t, pr, pa))
            print(f"[Epoch {epoch}] loss={loss:.4f}  val_auc={val:.4f}")
            if best_metric is None or val > best_metric:
                best_metric = val
                best_epoch = epoch
                self._best_state = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
            if self.trainer.early_stop and self.trainer.early_stop.step(val):
                print(f"  → Early stopping at epoch {epoch}")
                break
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)
            self.model.to(self.params['device'])
        return {'best_valid_metric': best_metric, 'best_epoch': best_epoch}


# ---------------------------------------------------------------------------
# DisenGCD
# ---------------------------------------------------------------------------
class DisenGCDRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        data_dir = p['data_dir']
        base_dir = p['base_dir']

        p['user_n'] = self.user_count
        p['exer_n'] = len(self.question2idx)
        p['knowledge_n'] = self.concept_count

        # Build CDMDataset
        self._build_standard_loaders()

        # Build graph files
        data_txt_path = os.path.join(data_dir, 'data.txt')
        if os.path.exists(data_txt_path):
            construct_kc_kc_graph(p['dataset'], base_dir)
            process_edge(p['dataset'], base_dir)
            construct_kc_ques_graph(p['dataset'], base_dir)
            construct_stu_ques_graph(p['dataset'], base_dir)
            disengcd_get_file(p['dataset'], base_dir)

        from pycd.models.disengcd import (
            sparse_mx_to_torch_sparse_tensor, normalize_row,
            crop_tensors_to_smallest_square,
        )

        with open(os.path.join(data_dir, 'graph', 'edges.pkl'), 'rb') as f:
            edges = pickle.load(f)

        adjs_pt = []
        for mx in edges:
            mx_tensor = mx.astype(np.float32).toarray()
            id_matrix = sp.eye(mx.shape[0], dtype=np.float32)
            mx_r, id_r = crop_tensors_to_smallest_square(mx_tensor, id_matrix)
            adjs_pt.append(sparse_mx_to_torch_sparse_tensor(
                normalize_row(mx_r + id_r)).to(p['device']))
            total = p['knowledge_n'] + p['exer_n'] + p['user_n']
            adjs_pt.append(sparse_mx_to_torch_sparse_tensor(
                sp.sparse.coo_matrix(
                    sp.eye(total, dtype=np.float32)).tocoo()).to(p['device']))
            adjs_pt.append(torch.sparse.FloatTensor(size=edges[0].shape).to(p['device']))

        node_types = np.zeros((total,), dtype=np.int32)
        a = np.arange(p['knowledge_n'])
        b = np.arange(p['knowledge_n'], p['knowledge_n'] + p['exer_n'])
        node_types[a.shape[0]:a.shape[0] + b.shape[0]] = 1
        node_types[a.shape[0] + b.shape[0]:] = 2

        p['node_types'] = node_types
        p['local_map'] = construct_local_map(p['dataset'], base_dir)
        p['all_map'] = adjs_pt
        p['q_matrix'] = self.q_matrix

        args = Namespace(**p)
        self.model, self.model_params, optimizer_list = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

        early_stop = EarlyStopping(patience=5, mode='max')
        self.trainer = Trainer4DisenGCD(
            model=self.model, optimizer=optimizer_list,
            scheduler=None, device=p['device'],
            early_stop=early_stop, ckpt_path=None)

    def train(self) -> dict:
        best_metric = None
        best_epoch = -1
        epochs = self.params.get('epochs', 30)
        for epoch in range(1, epochs + 1):
            loss = self.trainer.train_epoch(self.train_loader)
            val = self.trainer.eval_epoch(
                self.valid_loader, lambda m, t, pr, pa: auc(m, t, pr, pa))
            print(f"[Epoch {epoch}] loss={loss:.4f}  val_auc={val:.4f}")
            if best_metric is None or val > best_metric:
                best_metric = val
                best_epoch = epoch
                self._best_state = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
            if self.trainer.early_stop and self.trainer.early_stop.step(val):
                print(f"  → Early stopping at epoch {epoch}")
                break
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)
            self.model.to(self.params['device'])
        return {'best_valid_metric': best_metric, 'best_epoch': best_epoch}


# ---------------------------------------------------------------------------
# ORCDF
# ---------------------------------------------------------------------------
class ORCDFRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        p['q_matrix'] = self.q_matrix
        if 'dtype' not in p:
            p['dtype'] = torch.float64
        if 'keep_prob' not in p:
            p['keep_prob'] = 1.0
        if 'if_type' not in p:
            p['if_type'] = 'kancd'

        train_ds, valid_ds, test_ds = self._build_standard_loaders()

        args = Namespace(**p)
        self.model, self.model_params, self.optimizer = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

        # Build response graph
        from pycd.models.orcdf import extract_response_array
        response_array = extract_response_array(train_ds)
        se_right, se_wrong = [
            self.model.extractor._create_adj_se(response_array, is_subgraph=True)[i]
            for i in range(2)]
        se_graph = self.model.extractor._create_adj_se(response_array, is_subgraph=False)
        graph_dict = {
            'right': self.model.extractor._final_graph(se_right, self.q_matrix),
            'wrong': self.model.extractor._final_graph(se_wrong, self.q_matrix),
            'response': response_array,
            'Q_Matrix': self.q_matrix.copy(),
            'flip_ratio': self.model.flip_ratio,
            'all': self.model.extractor._final_graph(se_graph, self.q_matrix),
        }
        self.model.extractor.get_graph_dict(graph_dict)
        self.model.extractor.get_flip_graph()

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5)
        early_stop = EarlyStopping(patience=5, mode='max')

        self.trainer = Trainer(
            model=self.model, optimizer=self.optimizer,
            scheduler=scheduler, device=p['device'],
            early_stop=early_stop, ckpt_path=None)

    def train(self) -> dict:
        best_metric = None
        best_epoch = -1
        epochs = self.params.get('epochs', 12)
        for epoch in range(1, epochs + 1):
            loss = self.trainer.train_epoch(self.train_loader)
            val = self.trainer.eval_epoch(
                self.valid_loader, lambda m, t, pr, pa: auc(m, t, pr, pa))
            print(f"[Epoch {epoch}] loss={loss:.4f}  val_auc={val:.4f}")
            if best_metric is None or val > best_metric:
                best_metric = val
                best_epoch = epoch
                self._best_state = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
            if self.trainer.early_stop and self.trainer.early_stop.step(val):
                print(f"  → Early stopping at epoch {epoch}")
                break
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)
            self.model.to(self.params['device'])
        return {'best_valid_metric': best_metric, 'best_epoch': best_epoch}


# Register Group B models
_register('rcd', RCDRunner)
_register('disengcd', DisenGCDRunner)
_register('orcdf', ORCDFRunner)
