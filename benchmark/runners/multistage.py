"""Group D runner: HyperCDM.

Multi-stage training: CDMDataset → model → hyper_build() → standard Trainer.
"""
import torch
from argparse import Namespace

from pycd.models.init_model import create_model
from pycd.models.hypercdm import extract_response_logs, build_r_matrix
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import auc
from .base import ModelRunner, _register


class HyperCDMRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        p = self.params
        p['q_matrix'] = self.q_matrix

        train_ds, valid_ds, test_ds = self._build_standard_loaders()

        args = Namespace(**p)
        self.model, self.model_params, _ = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

        # Build hypergraph
        response_logs = extract_response_logs(train_ds)
        r_matrix = build_r_matrix(train_ds, self.user_count, len(self.question2idx))
        self.model.hyper_build(response_logs, self.q_matrix, r_matrix)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.lr, weight_decay=0.0005)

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


_register('hypercdm', HyperCDMRunner)
