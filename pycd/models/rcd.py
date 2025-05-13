# PYCD/pycd/models/rcd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
class SimpleGATLayer(nn.Module):
    """
    一个不依赖 DGL 的简单 GAT 层实现。
    它执行与原始 DGL SimpleGATLayer 类似的操作：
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

    def forward(self, h,edge_index):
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
    
class RCDFusion(nn.Module):
    def __init__(self, num_users, num_exers, num_kcs):
        
        self.knowledge_dim = num_kcs
        self.exer_n = num_exers
        self.emb_num = num_users
        self.stu_dim = self.knowledge_dim
        super(RCDFusion, self).__init__()

        self.directed_gat = SimpleGATLayer(num_kcs, num_kcs)
        self.undirected_gat = SimpleGATLayer(num_kcs, num_kcs)

        self.k_from_e = SimpleGATLayer(num_kcs, num_kcs)  # src: e
        self.e_from_k = SimpleGATLayer(num_kcs, num_kcs)  # src: k

        self.u_from_e = SimpleGATLayer(num_kcs, num_kcs)  # src: e
        self.e_from_u = SimpleGATLayer(num_kcs, num_kcs)  # src: u

        self.k_attn_fc1 = nn.Linear(2 * num_kcs, 1, bias=True)
        self.k_attn_fc2 = nn.Linear(2 * num_kcs, 1, bias=True)
        self.k_attn_fc3 = nn.Linear(2 * num_kcs, 1, bias=True)

        self.e_attn_fc1 = nn.Linear(2 * num_kcs, 1, bias=True)
        self.e_attn_fc2 = nn.Linear(2 * num_kcs, 1, bias=True)
    def forward(self, kn_emb, exer_emb, all_stu_emb,ue_edge_index, eu_edge_index, ek_edge_index, ke_edge_index, kk_edge_index, kk_undirected_edge_index):
        k_directed = self.directed_gat(kn_emb,kk_edge_index)
        k_undirected = self.undirected_gat(kn_emb,kk_undirected_edge_index)

        e_k_graph = torch.cat((exer_emb, kn_emb), dim=0)
        k_from_e_graph = self.k_from_e(e_k_graph,ke_edge_index)
        e_from_k_graph = self.e_from_k(e_k_graph,ek_edge_index)

        e_u_graph = torch.cat((exer_emb, all_stu_emb), dim=0)
        u_from_e_graph = self.u_from_e(e_u_graph,ue_edge_index)
        e_from_u_graph = self.e_from_u(e_u_graph,eu_edge_index)

        # update concepts
        A = kn_emb
        B = k_directed
        C = k_undirected
        D = k_from_e_graph[self.exer_n:]
        concat_c_1 = torch.cat([A, B], dim=1)
        concat_c_2 = torch.cat([A, C], dim=1)
        concat_c_3 = torch.cat([A, D], dim=1)
        score1 = self.k_attn_fc1(concat_c_1)
        score2 = self.k_attn_fc2(concat_c_2)
        score3 = self.k_attn_fc3(concat_c_3)
        score = F.softmax(torch.cat([torch.cat([score1, score2], dim=1), score3], dim=1),
                          dim=1)  # dim = 1, 按行SoftMax, 行和为1
        kn_emb = A + score[:, 0].unsqueeze(1) * B + score[:, 1].unsqueeze(1) * C + score[:, 2].unsqueeze(1) * D

        # updated exercises
        A = exer_emb
        B = e_from_k_graph[0: self.exer_n]
        C = e_from_u_graph[0: self.exer_n]
        concat_e_1 = torch.cat([A, B], dim=1)
        concat_e_2 = torch.cat([A, C], dim=1)
        score1 = self.e_attn_fc1(concat_e_1)
        score2 = self.e_attn_fc2(concat_e_2)
        score = F.softmax(torch.cat([score1, score2], dim=1), dim=1)  # dim = 1, 按行SoftMax, 行和为1
        exer_emb = exer_emb + score[:, 0].unsqueeze(1) * B + score[:, 1].unsqueeze(1) * C

        # updated students
        all_stu_emb = all_stu_emb + u_from_e_graph[self.exer_n:]

        return kn_emb, exer_emb, all_stu_emb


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
        self.user_emb = nn.Embedding(num_users, num_kcs)
        self.exer_emb = nn.Embedding(num_exercises, num_kcs)
        self.kc_emb = nn.Embedding(num_kcs, num_kcs)

        self.fusion1= RCDFusion(num_users, num_exercises, num_kcs)
        self.fusion2 = RCDFusion(num_users, num_exercises, num_kcs)

        self.prednet_full1 = nn.Linear(2 * num_kcs,num_kcs, bias=False)
        # self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = nn.Linear(2 * num_kcs,num_kcs,bias=False)
        # self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = nn.Linear(1 * num_kcs, 1)

    def forward(self, stu_id, exer_id, q_vector,ue_edge_index,eu_edge_index, ek_edge_index, ke_edge_index, kk_edge_index, kk_undirected_edge_index):
        # 全量节点特征
        u_h_all = self.user_emb.weight  # [num_users, hidden_dim]
        e_h_all = self.exer_emb.weight  # [num_exercises, hidden_dim]
        k_h_all = self.kc_emb.weight    # [num_kcs, hidden_dim]


        # 图卷积
        k_h_all1,e_h_all1,u_h_all1 = self.fusion1( k_h_all,e_h_all,u_h_all, ue_edge_index, eu_edge_index, ek_edge_index, ke_edge_index, kk_edge_index, kk_undirected_edge_index)
        k_h_all2,e_h_all2,u_h_all2 = self.fusion2(k_h_all1, e_h_all1,u_h_all1, ue_edge_index, eu_edge_index, ek_edge_index, ke_edge_index, kk_edge_index, kk_undirected_edge_index)


        # 从卷积后的特征中取出 batch 的对应节点
        batch_stu_emb = u_h_all2[stu_id] # 32 123
        batch_stu_vector = batch_stu_emb.repeat(1, batch_stu_emb.shape[1]).reshape(batch_stu_emb.shape[0], batch_stu_emb.shape[1], batch_stu_emb.shape[1])

        # get batch exercise data
        batch_exer_emb = e_h_all2[exer_id]  # 32 123
        batch_exer_vector = batch_exer_emb.repeat(1, batch_exer_emb.shape[1]).reshape(batch_exer_emb.shape[0], batch_exer_emb.shape[1], batch_exer_emb.shape[1])

        # get batch knowledge concept data
        kn_vector = k_h_all2.repeat(batch_stu_emb.shape[0], 1).reshape(batch_stu_emb.shape[0], k_h_all2.shape[0], k_h_all2.shape[1])

        # Cognitive diagnosis
        preference = torch.sigmoid(self.prednet_full1(torch.cat((batch_stu_vector, kn_vector), dim=2)))
        diff = torch.sigmoid(self.prednet_full2(torch.cat((batch_exer_vector, kn_vector), dim=2)))
        o = torch.sigmoid(self.prednet_full3(preference - diff))

        sum_out = torch.sum(o * q_vector.unsqueeze(2), dim = 1)
        count_of_concept = torch.sum(q_vector, dim = 1).unsqueeze(1)
        output = sum_out / count_of_concept
        return output.view(-1)

    def predict(self, stu_id, exer_id, q_vector, ue_edge_index, ek_edge_index, kk_edge_index):
        return self.forward(stu_id, exer_id, q_vector, ue_edge_index, ek_edge_index, kk_edge_index)

    def loss(self, pred, label):
        print(pred.shape,label.shape)
        print(torch.any(torch.isnan(pred)))
        print(torch.any(torch.isnan(label)))

        return F.binary_cross_entropy(pred, label.to(torch.float32))
    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)

class NoneNegClipper(object):
    def __init__(self):
        super(NoneNegClipper, self).__init__()

    def __call__(self, module):
        if hasattr(module, 'weight'):
            w = module.weight.data
            a = torch.relu(torch.neg(w))
            w.add_(a)