"""Heterogeneous graph for RMCD.

Follows ``build_graph_files.py`` and ``build_graph.py`` of the authors'
implementation (https://github.com/swu-qjw-lab/code/tree/main/RMCD):

* user–exercise edges: every (user, exercise) pair in the training logs;
* user–knowledge edges: the concepts of every exercise a user answered in the
  training logs;
* exercise–knowledge edges: the full Q-matrix.

Only the training logs of the current fold are used, so validation and test
responses never enter the graph.
"""

import numpy as np
import torch


def build_rmcd_graph(user_ids, exer_ids, q_matrix, user_count):
    """Build the ``HeteroData`` graph that :class:`~pycd.models.rmcd.RMCD` expects.

    Args:
        user_ids: user index of every training response.
        exer_ids: exercise index of every training response.
        q_matrix: array of shape ``(n_exercises, n_concepts)``.
        user_count: number of users (nodes), including users without training logs.

    Returns:
        torch_geometric.data.HeteroData
    """
    from torch_geometric.data import HeteroData

    q_matrix = np.asarray(q_matrix)
    n_exer, n_know = q_matrix.shape
    user_ids = np.asarray(user_ids, dtype=np.int64)
    exer_ids = np.asarray(exer_ids, dtype=np.int64)

    # user-exercise pairs from the training logs
    ue = np.unique(np.stack([user_ids, exer_ids], axis=1), axis=0)

    # user-knowledge pairs: concepts of the exercises each user answered
    ex_idx, kc_idx = np.nonzero(q_matrix)
    uk = []
    if len(ue):
        order = np.argsort(ex_idx, kind="stable")
        ex_idx, kc_idx = ex_idx[order], kc_idx[order]
        starts = np.searchsorted(ex_idx, np.arange(n_exer), side="left")
        ends = np.searchsorted(ex_idx, np.arange(n_exer), side="right")
        for u, e in ue:
            for k in kc_idx[starts[e]:ends[e]]:
                uk.append((u, k))
    uk = np.unique(np.asarray(uk, dtype=np.int64).reshape(-1, 2), axis=0)

    # exercise-knowledge pairs from the Q-matrix
    ek = np.stack(np.nonzero(q_matrix), axis=1).astype(np.int64)

    def _edges(pairs):
        return torch.as_tensor(pairs.T.copy(), dtype=torch.long).reshape(2, -1)

    data = HeteroData()
    data["user"].num_nodes = int(user_count)
    data["exercise"].num_nodes = int(n_exer)
    data["knowledge"].num_nodes = int(n_know)

    ue_index = _edges(ue)
    data["user", "u_e", "exercise"].edge_index = ue_index
    data["exercise", "e_u", "user"].edge_index = ue_index.flip(0)

    uk_index = _edges(uk)
    data["user", "u_k", "knowledge"].edge_index = uk_index
    data["knowledge", "k_u", "user"].edge_index = uk_index.flip(0)

    ek_index = _edges(ek)
    data["exercise", "e_k", "knowledge"].edge_index = ek_index
    data["knowledge", "k_e", "exercise"].edge_index = ek_index.flip(0)
    return data
