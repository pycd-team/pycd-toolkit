"""Read-only construction helpers for historical graph-model checkpoints."""
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sparse


def prepare_disengcd_graph(params, data_dir, users, exercises, concepts):
    """Reuse saved graphs with the square/crop semantics of the training code."""
    import torch
    from data.graph_utils import construct_local_map
    from pycd.models.disengcd import normalize_row, sparse_mx_to_torch_sparse_tensor

    data_dir = Path(data_dir)
    with (data_dir / 'graph/edges.pkl').open('rb') as stream:
        edges = pickle.load(stream)
    adjs = []
    nodes = users + exercises + concepts
    for mx in edges:
        square_n = min(mx.shape)
        square = mx.astype(np.float32).tocsr()[:square_n, :square_n]
        identity = sparse.eye(square_n, dtype=np.float32, format='csr')
        adjs.append(sparse_mx_to_torch_sparse_tensor(
            normalize_row(square + identity)).to(params['device']))
        adjs.append(sparse_mx_to_torch_sparse_tensor(
            sparse.eye(nodes, dtype=np.float32, format='coo')).to(params['device']))
        adjs.append(torch.sparse_coo_tensor(size=edges[0].shape, device=params['device']))
    node_types = np.zeros(nodes, dtype=np.int32)
    node_types[concepts:concepts + exercises] = 1
    node_types[concepts + exercises:] = 2
    return dict(params, user_n=users, exer_n=exercises, knowledge_n=concepts,
                node_types=node_types, all_map=adjs,
                local_map=construct_local_map(params['dataset'], str(data_dir.parent)))


def require_disengcd_architecture(state):
    """Reject incomplete checkpoints instead of filling trained architecture randomly."""
    required = ['FusionLayer1.' + name for name in
                ('_as_seq_0', '_as_last_seq_0', '_as_res_0', '_as_last_res_0')]
    missing = [name for name in required if name not in state]
    if missing:
        raise ValueError('Missing trained DisenGCD architecture state: ' + ', '.join(missing))


def icdm_uses_legacy_graph_layers(state):
    """Select legacy construction only if *all* serialized graph layers are absent.

    Partially missing graph states keep the modern path so strict loading fails.
    This selector alone does not recover omitted parameters: callers must replay
    the recorded seed and original construction order and validate predictions.
    """
    prefixes = tuple('net.' + name + '.layers.' for name in
                     ('S_E_right', 'S_E_wrong', 'E_C_right', 'E_C_wrong', 'S_C'))
    return not any(key.startswith(prefixes) for key in state)
