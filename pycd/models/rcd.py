# PYCD/pycd/models/rcd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
class SimpleGATLayer(nn.Module):
    """
    一个不依赖 DGL 的简单 GAT 层实现。
    它执行与原始 DGL GraphLayer 类似的操作：
    1. 对节点特征进行线性变换。
    2. 计算每条边上的注意力分数。
    3. 使用注意力分数对邻居特征进行加权求和。
    """
    def __init__(self, in_dim, out_dim):
        """
        初始化 GAT 层。

        Args:
            in_dim (int): 输入节点特征的维度。
            out_dim (int): 输出节点特征的维度。
        """
        super(SimpleGATLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # 对应 DGL 中的 self.fc
        self.fc = nn.Linear(in_dim, out_dim, bias=False)
        # 对应 DGL 中的 self.attn_fc
        self.attn_fc = nn.Linear(2 * out_dim, 1, bias=False)

        # 注意：标准的 GAT 实现通常还包括 LeakyReLU 激活和 dropout
        # self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, h, edge_index):
        """
        执行前向传播。

        Args:
            h (Tensor): 输入节点特征，形状为 (N, in_dim)，N 是节点数。
            edge_index (LongTensor): 图的边索引，形状为 (2, E)，E 是边数。
                                     edge_index[0] 是源节点索引。
                                     edge_index[1] 是目标节点索引。

        Returns:
            Tensor: 输出节点特征，形状为 (N, out_dim)。
        """
        num_nodes = h.shape[0]
        # 检查 edge_index 的有效性
        if not torch.is_tensor(edge_index) or edge_index.dtype != torch.long or edge_index.shape[0] != 2:
             raise ValueError("edge_index must be a LongTensor of shape (2, E)")
        if edge_index.numel() > 0: # Handle empty edge_index case
             if edge_index.max() >= num_nodes:
                 raise ValueError(f"edge_index contains node indices out of bounds. Max index: {edge_index.max()}, Number of nodes: {num_nodes}")

        # 1. 线性变换 (对应 DGL 中的 self.fc(h) 和 self.g.ndata['z'] = z)
        # h: (N, in_dim) -> z: (N, out_dim)
        z = self.fc(h)

        # 2. 准备计算注意力所需的数据
        # edge_index[0] -> 源节点索引 (E,)
        # edge_index[1] -> 目标节点索引 (E,)
        source_nodes_idx = edge_index[0]
        target_nodes_idx = edge_index[1]

        # 获取每条边的源节点和目标节点的特征
        # z_j: (E, out_dim)  (源节点特征)
        # z_i: (E, out_dim)  (目标节点特征)
        z_j = z[source_nodes_idx]
        z_i = z[target_nodes_idx]

        # 3. 计算原始注意力分数 (对应 DGL 中的 edge_attention)
        # z2: (E, 2 * out_dim)
        z2 = torch.cat([z_j, z_i], dim=1)
        # attn_logits: (E, 1)
        attn_logits = self.attn_fc(z2)
        # 注意：标准 GAT 在这里应用 LeakyReLU
        # attn_logits = self.leaky_relu(attn_logits)

        # 4. 对每个节点的入边注意力分数进行 Softmax 归一化
        #    (对应 DGL 中的 reduce_func 的 F.softmax(nodes.mailbox['e'], dim=1))

        
        # 纯 PyTorch 实现 (可能较慢)
        # 为了数值稳定性，先减去最大值
        attn_logits_max = torch.full_like(attn_logits, -float('inf'))
        # 使用 scatter_add 模拟 scatter_max (如果需要更精确可以用 scatter_reduce)
        # 或者直接计算 softmax
        exp_attn_logits = torch.exp(attn_logits) # (E, 1)
        # 计算每个目标节点的入边 exp(logits) 之和
        sum_exp_attn_logits = torch.zeros(num_nodes, 1, device=h.device)
        sum_exp_attn_logits.index_add_(0, target_nodes_idx, exp_attn_logits) # 对目标节点聚合
        # 加上一个小的 epsilon 防止除零
        sum_exp_attn_logits = sum_exp_attn_logits + 1e-10
        # 归一化 alpha = exp(a_ij) / sum_k(exp(a_ik)) for node i
        alpha = exp_attn_logits / sum_exp_attn_logits[target_nodes_idx] # (E, 1)

        # 5. 聚合邻居特征 (对应 DGL 中的 message_func 和 reduce_func 的聚合部分)
        #    (对应 DGL 中的 nodes.mailbox['z'] 和 torch.sum(alpha * nodes.mailbox['z'], dim=1))
        # h_prime_i = sum_{j in N(i)} alpha_ij * z_j

        # 获取用于聚合的源节点特征 (对应 edges.src['z'] 或 nodes.mailbox['z'])
        # z_j: (E, out_dim)
        messages = alpha * z_j # (E, out_dim) - 注意力加权的源节点特征


        # 纯 PyTorch 实现聚合
        output = torch.zeros(num_nodes, self.out_dim, device=h.device)
        output.index_add_(0, target_nodes_idx, messages) # 将来自源节点的加权消息聚合到目标节点

        # 6. 返回结果 (对应 DGL 中的 return self.g.ndata.pop('h'))
        return output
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