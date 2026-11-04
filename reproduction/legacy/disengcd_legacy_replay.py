"""Explicit evaluation-only replay for the audited July XES3G5M checkpoints.

Call in a fresh process BEFORE constructing the model. Seed using FOLDS[fold],
use the recorded configuration, build the saved graphs, and strictly load the
matching checkpoint. This patches the DisenGCD classes for the process lifetime;
do not mix with modern checkpoints, training, or another fold in that process.
The caller supplies checkpoint and dataset paths. No files are changed here.
Missing architecture tensors are seeded initial values, validated by the fivefold
historical prediction audit; this is not a generic missing-state recovery method.
"""
import random
import torch
import pycd.models.disengcd as disengcd_module

FOLDS = {0: {'n_hid': 512,
     'dropout1': 0.5,
     'dropout2': 0.05,
     'lr': 0.0001,
     'batch_size': 256,
     'seed': 3407,
     'ratio': 0.8,
     'k': 2.0,
     'lam_seq': 0.7,
     'lam_res': 0.7,
     'weight_decay': 1e-05,
     'alr': 1e-05,
     'completed_epochs': 17},
 1: {'n_hid': 256,
     'dropout1': 0.3,
     'dropout2': 0.1,
     'lr': 0.0001,
     'batch_size': 64,
     'seed': 3407,
     'ratio': 0.8,
     'k': 2.0,
     'lam_seq': 0.9,
     'lam_res': 0.9,
     'weight_decay': 1e-05,
     'alr': 0.001,
     'completed_epochs': 7},
 2: {'n_hid': 512,
     'dropout1': 0.5,
     'dropout2': 0.5,
     'lr': 0.001,
     'batch_size': 256,
     'seed': 3407,
     'ratio': 0.6,
     'k': 1.0,
     'lam_seq': 0.9,
     'lam_res': 0.7,
     'weight_decay': 1e-05,
     'alr': 0.0001,
     'completed_epochs': 24},
 3: {'n_hid': 512,
     'dropout1': 0.05,
     'dropout2': 0.3,
     'lr': 0.0001,
     'batch_size': 256,
     'seed': 3407,
     'ratio': 0.7,
     'k': 2.0,
     'lam_seq': 0.8,
     'lam_res': 0.9,
     'weight_decay': 0.0001,
     'alr': 0.0001,
     'completed_epochs': 17},
 4: {'n_hid': 512,
     'dropout1': 0.5,
     'dropout2': 0.1,
     'lr': 0.0001,
     'batch_size': 64,
     'seed': 42,
     'ratio': 0.6,
     'k': 1.0,
     'lam_seq': 0.9,
     'lam_res': 0.7,
     'weight_decay': 1e-05,
     'alr': 1e-05,
     'completed_epochs': 6}}

ARCHITECTURE_KEYS = (
    "FusionLayer1._as_seq_0",
    "FusionLayer1._as_last_seq_0",
    "FusionLayer1._as_res_0",
    "FusionLayer1._as_last_res_0",
)

def install_legacy_replay(fold: int, cache_k1: bool = True) -> None:
    """Restore the evaluation state of the July 2026 implementation."""
    source = FOLDS[fold]
    batch_size = int(source["batch_size"])
    train_batches, valid_batches = (
        (13272, 3318) if batch_size == 256 else (53087, 13272)
    )
    completed_epochs = int(source["completed_epochs"])
    k = float(source["k"])
    # Peiyou's six directed graph sources are expanded to 12 sparse ops;
    # sequential links exclude the final zero op, while residual links use all.
    operation_sizes = (11, 11, 12, 11, 12, 12, 2, 3, 3, 3)

    def legacy_op_forward(self, x, adjs, ws):
        num_op = len(ws)
        num = int(num_op // self.k)
        idx = random.sample(range(num_op), num)
        return sum(
            ws[i]
            * torch.spmm(
                disengcd_module.expand_sparse_to_target_dims_torch(
                    adjs[i], (x.shape[0], x.shape[0])
                ),
                x,
            )
            for i in range(num_op)
            if i in idx
        ) / num

    def legacy_compute_fused_embeddings(self):
        all_stu_emb = self.stu_emb(self.index).to(self.device)
        exer_emb = self.exer_emb(self.exer_index).to(self.device)
        kn_emb = self.kn_emb(self.k_index).to(self.device)

        # Exact July-2026 node order used to train these checkpoints.
        all_emb = torch.cat((kn_emb, exer_emb, all_stu_emb), 0)
        all_stu_emb1 = self.FusionLayer1(all_emb, self.node_type, self.map)
        all_stu_emb2 = all_stu_emb1[
            self.knowledge_dim + self.exer_n:
            self.knowledge_dim + self.exer_n + self.stu_n, :
        ]
        _, kn_emb1 = self.FusionLayer3(exer_emb, kn_emb)
        exer_emb2, kn_emb2 = self.FusionLayer4(exer_emb, kn_emb1)
        return all_stu_emb2, exer_emb2, kn_emb2

    def legacy_fused_embeddings(self):
        # With k=1 every sparse operation is selected on every forward, so the
        # fused embeddings are exactly constant in eval mode and can be cached.
        if cache_k1 and k == 1.0:
            if self._eval_fused_cache is None:
                self._eval_fused_cache = self._compute_fused_embeddings()
            return self._eval_fused_cache
        return self._compute_fused_embeddings()

    def legacy_load_state_dict(self, state_dict, strict=True):
        merged = dict(state_dict)
        initialized = self.state_dict()
        restored = []
        for key in ARCHITECTURE_KEYS:
            if key not in merged:
                merged[key] = initialized[key]
                restored.append(key)
        result = torch.nn.Module.load_state_dict(self, merged, strict=True)
        self._eval_fused_cache = None

        if restored and not getattr(self, "_legacy_rng_replayed", False):
            forward_calls = completed_epochs * (train_batches + valid_batches)
            for _ in range(forward_calls):
                for num_op in operation_sizes:
                    random.sample(range(num_op), int(num_op // k))
            self._legacy_rng_replayed = True
            print(
                "Legacy DisenGCD replay: restored seeded architecture tensors "
                f"and advanced RNG through {forward_calls} train/valid forwards",
                flush=True,
            )
        return result

    disengcd_module.Op.forward = legacy_op_forward
    disengcd_module.DisenGCD._compute_fused_embeddings = legacy_compute_fused_embeddings
    disengcd_module.DisenGCD._fused_embeddings = legacy_fused_embeddings
    disengcd_module.DisenGCD.load_state_dict = legacy_load_state_dict
