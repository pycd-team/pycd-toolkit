"""Group A runner: IRT, MIRT, DINA, NeuralCDM, KaNCD, KSCD.

These models use CDMDataset → create_model() → Trainer.fit() → Trainer.eval_epoch().
"""
import torch
from argparse import Namespace

from pycd.models.init_model import create_model
from pycd.train.trainer import Trainer, EarlyStopping
from .base import ModelRunner, _register


class StandardRunner(ModelRunner):

    def setup(self):
        self._load_data_common()
        self._build_standard_loaders()

        p = self.params
        p['q_matrix'] = self.q_matrix
        args = Namespace(**p)

        self.model, self.model_params, self.optimizer = create_model(
            args, self.concept_count, len(self.question2idx), self.user_count)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5)
        early_stop = EarlyStopping(patience=5, mode='max')

        self.trainer = Trainer(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=scheduler,
            device=p['device'],
            early_stop=early_stop,
            ckpt_path=None,  # we manage checkpoints externally
        )

    def train(self) -> dict:
        from pycd.evaluate.metrics import auc
        best_metric = None
        best_epoch = -1
        epochs = self.params.get('epochs', 30)
        for epoch in range(1, epochs + 1):
            loss = self.trainer.train_epoch(self.train_loader)
            val = self.trainer.eval_epoch(
                self.valid_loader,
                lambda m, t, pr, pa: auc(m, t, pr, pa))
            print(f"[Epoch {epoch}] loss={loss:.4f}  val_auc={val:.4f}")
            if best_metric is None or val > best_metric:
                best_metric = val
                best_epoch = epoch
                self._best_state = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
            if self.trainer.early_stop and self.trainer.early_stop.step(val):
                print(f"  → Early stopping at epoch {epoch}")
                break
        # restore best
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)
            self.model.to(self.params['device'])
        return {'best_valid_metric': best_metric, 'best_epoch': best_epoch}


# Register all Group A models
for _name in ('irt', 'mirt', 'dina', 'neuralcdm', 'kancd', 'kscd'):
    _register(_name, StandardRunner)
