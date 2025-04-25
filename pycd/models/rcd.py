# PYCD/pycd/models/rcd.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleGCN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        row, col = edge_index
        agg = torch.zeros_like(x)
        agg.index_add_(0, row, x[col])
        deg = torch.bincount(row, minlength=x.size(0)).float().unsqueeze(1) + 1e-6
        out = self.fc(agg / deg)
        return out

class RCD(nn.Module):
    """
    Relational Cognitive Diagnosis (RCD) 模型
    """
    def __init__(self, num_users, num_exercises, num_kcs, hidden_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, hidden_dim)
        self.exer_emb = nn.Embedding(num_exercises, hidden_dim)
        self.kc_emb = nn.Embedding(num_kcs, hidden_dim)

        self.gcn_ue = SimpleGCN(hidden_dim, hidden_dim)
        self.gcn_ek = SimpleGCN(hidden_dim, hidden_dim)
        self.gcn_kk = SimpleGCN(hidden_dim, hidden_dim)

        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, stu_id, exer_id, q_vector, ue_edge_index, ek_edge_index, kk_edge_index):
        # 全量节点特征
        u_h_all = self.user_emb.weight  # [num_users, hidden_dim]
        e_h_all = self.exer_emb.weight  # [num_exercises, hidden_dim]
        k_h_all = self.kc_emb.weight    # [num_kcs, hidden_dim]

        # 图卷积
        ue_h = self.gcn_ue(torch.cat([u_h_all, e_h_all], dim=0), ue_edge_index)
        ek_h = self.gcn_ek(torch.cat([e_h_all, k_h_all], dim=0), ek_edge_index)
        kk_h = self.gcn_kk(k_h_all, kk_edge_index)

        # 从卷积后的特征中取出 batch 的对应节点
        u_h_batch = ue_h[stu_id]
        e_h_batch = ek_h[exer_id]

        # 拼接后进行预测
        x = torch.cat([u_h_batch, e_h_batch], dim=1)
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x)).squeeze()
        return x

    def predict(self, stu_id, exer_id, q_vector, ue_edge_index, ek_edge_index, kk_edge_index):
        return self.forward(stu_id, exer_id, q_vector, ue_edge_index, ek_edge_index, kk_edge_index)

    def loss(self, pred, label):
        return F.binary_cross_entropy(pred, label)