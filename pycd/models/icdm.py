import numpy as np
import scipy.sparse as sp
import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycd.models import BaseCDModel
import warnings
from dgl.base import DGLError
from dgl import function as fn
from dgl.utils import check_eq_shape, expand_as_pair
from dgl.nn.pytorch import GATConv, GATv2Conv


class NoneNegClipper(object):
    def __init__(self):
        super(NoneNegClipper, self).__init__()

    def __call__(self, module):
        if hasattr(module, 'weight'):
            w = module.weight.data
            a = torch.relu(torch.neg(w))
            w.add_(a)


import networkx as nx


def l2_loss(*weights):
    loss = 0.0
    for w in weights:
        loss += torch.sum(torch.pow(w, 2)) / w.shape[0]

    return 0.5 * loss


def dgl2tensor(g):
    nx_graph = g.to_networkx()
    adj_matrix = nx.adjacency_matrix(nx_graph).todense()
    tensor = torch.from_numpy(adj_matrix)
    return tensor


def concept_distill(matrix, concept):
    coeff = 1.0 / torch.sum(matrix, dim=1)
    concept = matrix.to(concept.dtype) @ concept
    concept_distill = concept * coeff[:, None]
    return concept_distill


def get_subgraph(g, id, device):
    return dgl.in_subgraph(g, id).to(device)


warnings.filterwarnings('ignore')


# Build three graphs
def build_graph4CE(config: dict):
    q = config['q']
    q = q.detach().cpu().numpy()
    know_num = int(config['know_num'])
    exer_num = int(config['prob_num'])
    node = exer_num + know_num
    g = dgl.DGLGraph()
    g.add_nodes(node)
    edge_list = []
    indices = np.where(q != 0)
    for exer_id, know_id in zip(indices[0].tolist(), indices[1].tolist()):
        edge_list.append((int(know_id + exer_num), int(exer_id)))
        edge_list.append((int(exer_id), int(know_id + exer_num)))
    src, dst = tuple(zip(*edge_list))
    g.add_edges(src, dst)
    return g


def build_graph4SE(config: dict, mode='tl'):
    if mode == 'tl':
        data = config['np_train']
    elif mode == 'ind_train':
        data = config['np_train_old']
    else:
        data = np.vstack((config['np_train_old'], config['np_train_new']))

    stu_num = config['stu_num']
    exer_num = config['prob_num']
    node = stu_num + exer_num
    g_right = dgl.DGLGraph()
    g_right.add_nodes(node)
    g_wrong = dgl.DGLGraph()
    g_wrong.add_nodes(node)

    right_edge_list = []
    wrong_edge_list = []

    for index in range(data.shape[0]):
        stu_id = int(data[index, 0])
        exer_id = int(data[index, 1])
        if int(float(data[index, 2])) == 1:
            if mode == 'tl' or mode == 'ind_train' or int(stu_id) in config['exist_idx']:
                right_edge_list.append((int(stu_id), int(exer_id + stu_num)))
                right_edge_list.append((int(exer_id + stu_num), int(stu_id)))
            else:
                right_edge_list.append((int(exer_id + stu_num), int(stu_id)))
        else:
            if mode == 'tl' or mode == 'ind_train' or int(stu_id) in config['exist_idx']:
                wrong_edge_list.append((int(stu_id), int(exer_id + stu_num)))
                wrong_edge_list.append((int(exer_id + stu_num), int(stu_id)))
            else:
                wrong_edge_list.append((int(exer_id + stu_num), int(stu_id)))
    right_src, right_dst = tuple(zip(*right_edge_list))
    wrong_src, wrong_dst = tuple(zip(*wrong_edge_list))
    g_right.add_edges(right_src, right_dst)
    g_wrong.add_edges(wrong_src, wrong_dst)
    return g_right, g_wrong


def build_graph4SC(config: dict, mode='tl'):
    if mode == 'tl':
        data = config['np_train']
    elif mode == 'ind_train':
        data = config['np_train_old']
    else:
        data = np.vstack((config['np_train_old'], config['np_train_new']))
    stu_num = int(config['stu_num'])
    know_num = int(config['know_num'])
    q = config['q']
    q = q.detach().cpu().numpy()
    node = stu_num + know_num
    g = dgl.DGLGraph()
    g.add_nodes(node)
    edge_list = []
    sc_matrix = np.zeros(shape=(stu_num, know_num))
    for index in range(data.shape[0]):
        stu_id = data[index, 0]
        exer_id = data[index, 1]
        concepts = np.where(q[int(exer_id)] != 0)[0]
        for concept_id in concepts:
            if mode == 'tl' or mode == 'ind_train' or int(stu_id) in config['exist_idx']:
                if sc_matrix[int(stu_id), int(concept_id)] != 1:
                    edge_list.append((int(stu_id), int(concept_id + stu_num)))
                    edge_list.append((int(concept_id + stu_num), int(stu_id)))
                    sc_matrix[int(stu_id), int(concept_id)] = 1
            else:
                if mode != 'involve':
                    if sc_matrix[int(stu_id), int(concept_id)] != 1:
                        edge_list.append((int(concept_id + stu_num), int(stu_id)))
                        sc_matrix[int(stu_id), int(concept_id)] = 1
                else:
                    if sc_matrix[int(stu_id), int(concept_id)] != 1:
                        edge_list.append((int(stu_id), int(concept_id + stu_num)))
                        sc_matrix[int(stu_id), int(concept_id)] = 1
    src, dst = tuple(zip(*edge_list))
    g.add_edges(src, dst)
    return g


class SAGEConv(nn.Module):
    def __init__(
            self,
            in_feats,
            out_feats,
            aggregator_type,
            feat_drop=0.0,
            bias=True,
            norm=None,
            activation=None,
    ):
        super(SAGEConv, self).__init__()
        valid_aggre_types = {"mean", "gcn", "pool", "lstm"}
        if aggregator_type not in valid_aggre_types:
            raise DGLError(
                "Invalid aggregator_type. Must be one of {}. "
                "But got {!r} instead.".format(
                    valid_aggre_types, aggregator_type
                )
            )

        self._in_src_feats, self._in_dst_feats = expand_as_pair(in_feats)
        self._out_feats = out_feats
        self._aggre_type = aggregator_type
        self.norm = norm
        self.feat_drop = nn.Dropout(feat_drop)
        self.activation = activation

        # aggregator type: mean/pool/lstm/gcn
        if aggregator_type == "pool":
            self.fc_pool = nn.Linear(self._in_src_feats, self._in_src_feats)
        if aggregator_type == "lstm":
            self.lstm = nn.LSTM(
                self._in_src_feats, self._in_src_feats, batch_first=True
            )

        self.fc_neigh = nn.Linear(self._in_src_feats, out_feats, bias=False)

        if aggregator_type != "gcn":
            self.fc_self = nn.Linear(self._in_dst_feats, out_feats, bias=bias)
        elif bias:
            self.bias = nn.parameter.Parameter(torch.zeros(self._out_feats))
        else:
            self.register_buffer("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        r"""

        Description
        -----------
        Reinitialize learnable parameters.

        Note
        ----
        The linear weights :math:`W^{(l)}` are initialized using Glorot uniform initialization.
        The LSTM module is using xavier initialization method for its weights.
        """
        gain = nn.init.calculate_gain("relu")
        if self._aggre_type == "pool":
            nn.init.xavier_uniform_(self.fc_pool.weight, gain=gain)
        if self._aggre_type == "lstm":
            self.lstm.reset_parameters()
        if self._aggre_type != "gcn":
            nn.init.xavier_uniform_(self.fc_self.weight, gain=gain)
        nn.init.xavier_uniform_(self.fc_neigh.weight, gain=gain)

    def _lstm_reducer(self, nodes):
        """LSTM reducer
        NOTE(zihao): lstm reducer with default schedule (degree bucketing)
        is slow, we could accelerate this with degree padding in the future.
        """
        m = nodes.mailbox["m"]  # (B, L, D)
        batch_size = m.shape[0]
        h = (
            m.new_zeros((1, batch_size, self._in_src_feats)),
            m.new_zeros((1, batch_size, self._in_src_feats)),
        )
        _, (rst, _) = self.lstm(m, h)
        return {"neigh": rst.squeeze(0)}

    def forward(self, graph, feat, edge_weight=None):
        r"""

        Description
        -----------
        Compute GraphSAGE layer.

        Parameters
        ----------
        graph : DGLGraph
            The graph.
        feat : torch.Tensor or pair of torch.Tensor
            If a torch.Tensor is given, it represents the input feature of shape
            :math:`(N, D_{in})`
            where :math:`D_{in}` is size of input feature, :math:`N` is the number of nodes.
            If a pair of torch.Tensor is given, the pair must contain two tensors of shape
            :math:`(N_{in}, D_{in_{src}})` and :math:`(N_{out}, D_{in_{dst}})`.
        edge_weight : torch.Tensor, optional
            Optional tensor on the edge. If given, the convolution will weight
            with regard to the message.

        Returns
        -------
        torch.Tensor
            The output feature of shape :math:`(N_{dst}, D_{out})`
            where :math:`N_{dst}` is the number of destination nodes in the input graph,
            :math:`D_{out}` is the size of the output feature.
        """
        with graph.local_scope():
            if isinstance(feat, tuple):
                feat_src = self.feat_drop(feat[0])
                feat_dst = self.feat_drop(feat[1])
            else:
                feat_src = feat_dst = self.feat_drop(feat)
                if graph.is_block:
                    feat_dst = feat_src[: graph.number_of_dst_nodes()]
            msg_fn = fn.copy_u("h", "m")
            if edge_weight is not None:
                assert edge_weight.shape[0] == graph.num_edges()
                graph.edata["_edge_weight"] = edge_weight
                msg_fn = fn.u_mul_e("h", "_edge_weight", "m")

            h_self = feat_dst

            # Handle the case of graphs without edges
            if graph.num_edges() == 0:
                graph.dstdata["neigh"] = torch.zeros(
                    feat_dst.shape[0], self._in_src_feats
                ).to(feat_dst)

            # Determine whether to apply linear transformation before message passing A(XW)
            lin_before_mp = self._in_src_feats > self._out_feats

            # Message Passing
            if self._aggre_type == "mean":
                graph.srcdata["h"] = (
                    self.fc_neigh(feat_src) if lin_before_mp else feat_src
                )
                graph.update_all(msg_fn, fn.mean("m", "neigh"))
                h_neigh = graph.dstdata["neigh"]
            elif self._aggre_type == "gcn":
                check_eq_shape(feat)
                graph.srcdata["h"] = (
                    self.fc_neigh(feat_src) if lin_before_mp else feat_src
                )
                if isinstance(feat, tuple):  # heterogeneous
                    graph.dstdata["h"] = (
                        self.fc_neigh(feat_dst) if lin_before_mp else feat_dst
                    )
                else:
                    if graph.is_block:
                        graph.dstdata["h"] = graph.srcdata["h"][
                                             : graph.num_dst_nodes()
                                             ]
                    else:
                        graph.dstdata["h"] = graph.srcdata["h"]
                graph.update_all(msg_fn, fn.sum("m", "neigh"))
                # divide in_degrees
                degs = graph.in_degrees().to(feat_dst)
                h_neigh = (graph.dstdata["neigh"] + graph.dstdata["h"]) / (
                        degs.unsqueeze(-1) + 1
                )
                if not lin_before_mp:
                    h_neigh = h_neigh
            elif self._aggre_type == "pool":
                graph.srcdata["h"] = feat_src
                graph.update_all(msg_fn, fn.max("m", "neigh"))
                h_neigh = graph.dstdata["neigh"]
            elif self._aggre_type == "lstm":
                graph.srcdata["h"] = feat_src
                graph.update_all(msg_fn, self._lstm_reducer)
                h_neigh = graph.dstdata["neigh"]
            else:
                raise KeyError(
                    "Aggregator type {} not recognized.".format(
                        self._aggre_type
                    )
                )

            # GraphSAGE GCN does not require fc_self.
            if self._aggre_type == "gcn":
                rst = h_neigh
                # add bias manually for GCN
                if self.bias is not None:
                    rst = rst + self.bias
            else:
                rst = h_self + h_neigh

            # activation
            if self.activation is not None:
                rst = self.activation(rst)
            # normalization
            if self.norm is not None:
                rst = self.norm(rst)
            return rst


class Attn(nn.Module):
    def __init__(self, hidden_dim, attn_drop):
        super(Attn, self).__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)

        self.tanh = nn.Tanh()
        self.att = nn.Parameter(torch.empty(size=(1, hidden_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.att.data, gain=1.414)

        self.softmax = nn.Softmax()
        if attn_drop:
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            self.attn_drop = lambda x: x

    def forward(self, embeds):
        beta = []
        attn_curr = self.attn_drop(self.att)
        for embed in embeds:
            sp = self.tanh(self.fc(embed)).mean(dim=0)
            beta.append(attn_curr.matmul(sp.t()))
        beta = torch.cat(beta, dim=-1).view(-1)
        beta = self.softmax(beta)
        z_mc = 0
        for i in range(len(embeds)):
            z_mc += embeds[i] * beta[i]
        return z_mc


class SAGENet(nn.Module):
    def __init__(self, dim, layers_num=2, type='mean', device='cpu', drop=True, legacy_graph_layers=False):
        super(SAGENet, self).__init__()
        self.drop = drop
        self.type = type
        # Historical checkpoints omitted these fixed, randomly initialized
        # layers. Opt in only when replaying their original seed/construction
        # order; default models keep all graph parameters registered.
        self.layers = [] if legacy_graph_layers else nn.ModuleList()
        for i in range(layers_num):
            if type == 'mean':
                self.layers.append(SAGEConv(in_feats=dim, out_feats=dim, aggregator_type=type).to(device))
            elif type == 'gat':
                self.layers.append(GATConv(in_feats=dim, out_feats=dim, num_heads=4).to(device))
            elif type == 'gatv2':
                self.layers.append(GATv2Conv(in_feats=dim, out_feats=dim, num_heads=4).to(device))

    def forward(self, g, h):
        outs = [h]
        tmp = h
        from dgl import DropEdge
        for index, layer in enumerate(self.layers):
            drop = DropEdge(p=0.05 + 0.1 * index)
            if self.drop:
                if self.training:
                    g = drop(g)
                if self.type != 'mean':
                    g = dgl.add_self_loop(g)
                    tmp = torch.mean(layer(g, tmp), dim=1)
                else:
                    tmp = layer(g, tmp)
            else:
                if self.type != 'mean':
                    g = dgl.add_self_loop(g)
                    tmp = torch.mean(layer(g, tmp), dim=1)
                else:
                    tmp = layer(g, tmp)
            outs.append(tmp / (1 + index))
        res = torch.sum(torch.stack(
            outs, dim=1), dim=1)
        return res


class IGNet(nn.Module):
    def __init__(self, stu_num, prob_num, know_num, dim, graph, norm_adj=None, inter_layers=3, hidden_dim=512,
                 device='cuda',
                 gcnlayers=3, agg_type='mean', cdm_type='glif', khop=2, legacy_graph_layers=False):
        super().__init__()
        self.stu_num = stu_num
        self.prob_num = prob_num
        self.know_num = know_num
        self.dim = dim
        self.graph = graph
        self.device = device
        self.norm_adj = norm_adj.to(self.device).to(torch.float64)
        self.cdm_type = cdm_type
        self.khop = khop

        self.stu_emb = nn.Embedding(self.stu_num, self.dim)
        self.exer_emb_right = nn.Embedding(self.prob_num, self.dim)
        self.exer_emb_wrong = nn.Embedding(self.prob_num, self.dim)
        self.know_emb = nn.Embedding(self.know_num, self.dim)
        self.global_user = nn.Parameter(torch.zeros(size=(1, self.dim)))
        self.gcn_layers = gcnlayers

        self.S_E_right = SAGENet(dim=self.dim, type=agg_type, device=device, layers_num=self.khop, legacy_graph_layers=legacy_graph_layers)
        self.S_E_wrong = SAGENet(dim=self.dim, type=agg_type, device=device, layers_num=self.khop, legacy_graph_layers=legacy_graph_layers)
        self.E_C_right = SAGENet(dim=self.dim, type=agg_type, device=device, layers_num=self.khop, legacy_graph_layers=legacy_graph_layers)
        self.E_C_wrong = SAGENet(dim=self.dim, type=agg_type, device=device, layers_num=self.khop, legacy_graph_layers=legacy_graph_layers)
        self.S_C = SAGENet(dim=self.dim, type=agg_type, device=device, layers_num=self.khop, legacy_graph_layers=legacy_graph_layers)

        self.attn_S = Attn(self.dim, attn_drop=0.2)
        self.attn_E_right = Attn(self.dim, attn_drop=0.2)
        self.attn_E_wrong = Attn(self.dim, attn_drop=0.2)
        self.attn_E = Attn(self.dim, attn_drop=0.2)
        self.attn_C = Attn(self.dim, attn_drop=0.2)

        self.Involve_Matrix = dgl2tensor(self.graph['I'])[:self.stu_num, self.stu_num:].to(self.device)
        self.transfer_stu_layer = nn.Linear(self.dim, self.know_num).to(torch.float64)
        self.transfer_exer_layer = nn.Linear(self.dim, self.know_num).to(torch.float64)
        self.transfer_concept_layer = nn.Linear(self.dim, self.know_num).to(torch.float64)

        self.change_latent_stu_mirt = nn.Linear(self.know_num, 16)
        self.change_latent_exer_mirt = nn.Linear(self.know_num, 16)

        self.change_latent_stu_irt = nn.Linear(self.know_num, 1)
        self.change_latent_exer_irt = nn.Linear(self.know_num, 1)

        self.disc_emb = nn.Embedding(self.prob_num, 1)
        layers = []
        for i in range(inter_layers):
            layer = nn.Linear(self.know_num if i == 0 else hidden_dim // pow(2, i - 1), hidden_dim // pow(2, i))
            layers.append(layer.to(torch.float64))
            layers.append(nn.Dropout(p=0.3))
            layers.append(nn.Tanh())

        final_layer = nn.Linear(hidden_dim // pow(2, inter_layers - 1), 1)
        layers.append(final_layer.to(torch.float64))  # convert to float64
        layers.append(nn.Sigmoid())
        self.layers = nn.Sequential(*layers)
        BatchNorm_names = ['layers.{}.weight'.format(4 * i + 1) for i in range(3)]
        for index, (name, param) in enumerate(self.named_parameters()):
            if 'weight' in name:
                if name not in BatchNorm_names:
                    nn.init.xavier_normal_(param)

    def compute(self, emb):
        all_emb = emb.to(torch.float64)
        embs = [emb]
        for layer in range(self.gcn_layers):
            # print(self.norm_adj.dtype, all_emb.dtype)  # 64 32

            all_emb = torch.sparse.mm(self.norm_adj, all_emb)
            embs.append(all_emb)
        out_embs = torch.mean(torch.stack(embs, dim=1), dim=1)
        return out_embs

    def forward(self, stu_id, exer_id, knowledge_point):
        concept_id = torch.where(knowledge_point != 0)[1].to(self.device)
        concept_id_S = concept_id + torch.full(concept_id.shape, self.stu_num).to(self.device)
        concept_id_E = concept_id + torch.full(concept_id.shape, self.prob_num).to(self.device)
        exer_id_S = exer_id + torch.full(exer_id.shape, self.stu_num).to(self.device)

        subgraph_node_id_Q = torch.cat((exer_id.detach().cpu(), concept_id_E.detach().cpu()), dim=-1)
        subgraph_node_id_R = torch.cat((stu_id.detach().cpu(), exer_id_S.detach().cpu()), dim=-1)
        subgraph_node_id_I = torch.cat((stu_id.detach().cpu(), concept_id_S.detach().cpu()), dim=-1)

        R_subgraph_Right = get_subgraph(self.graph['right'], subgraph_node_id_R, device=self.device)
        R_subgraph_Wrong = get_subgraph(self.graph['wrong'], subgraph_node_id_R, device=self.device)
        I_subgraph = get_subgraph(self.graph['I'], subgraph_node_id_I, device=self.device)
        Q_subgraph = get_subgraph(self.graph['Q'], subgraph_node_id_Q, device=self.device)

        exer_info_right = self.exer_emb_right.weight
        exer_info_wrong = self.exer_emb_wrong.weight
        concept_info = self.know_emb.weight

        E_C_right = torch.cat([exer_info_right, concept_info]).to(self.device)
        E_C_wrong = torch.cat([exer_info_wrong, concept_info]).to(self.device)

        E_C_info_right = self.E_C_right(Q_subgraph, E_C_right)
        E_C_info_wrong = self.E_C_wrong(Q_subgraph, E_C_wrong)
        #
        stu_info = self.stu_emb.weight
        S_C = torch.cat([stu_info, concept_info]).to(self.device)
        S_E_right = torch.cat([stu_info, exer_info_right]).to(self.device)
        S_E_wrong = torch.cat([stu_info, exer_info_wrong]).to(self.device)
        S_E_info_right = self.S_E_right(R_subgraph_Right, S_E_right)
        S_E_info_wrong = self.S_E_wrong(R_subgraph_Wrong, S_E_wrong)
        S_C_info = self.S_C(I_subgraph, S_C)

        E_forward_right = self.attn_E_right.forward(
            [E_C_info_right[:self.prob_num], S_E_info_right[self.stu_num:]])
        E_forward_wrong = self.attn_E_wrong.forward(
            [E_C_info_wrong[:self.prob_num], S_E_info_wrong[self.stu_num:]])
        E_forward = E_forward_right * E_forward_wrong
        C_forward = self.attn_C.forward(
            [E_C_info_right[self.prob_num:], E_C_info_wrong[self.prob_num:], S_C_info[self.stu_num:]])
        S_forward = self.attn_S.forward(
            [S_E_info_right[:self.stu_num], S_E_info_wrong[:self.stu_num], S_C_info[:self.stu_num]])

        emb = torch.cat([S_forward, E_forward]).to(self.device)
        disc = torch.sigmoid(self.disc_emb(exer_id))

        def irf(theta, a, b, D=1.702):
            return torch.sigmoid(torch.mean(D * a * (theta - b), dim=1)).to(self.device).view(-1)

        if self.cdm_type == 'glif':
            out = self.compute(emb)
            # out = out.to(torch.float64)
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                out[:self.stu_num]), self.transfer_exer_layer(out[self.stu_num:]), self.transfer_concept_layer(
                C_forward)
            exer_concept_distill = concept_distill(knowledge_point, C_forward)
            state = disc * (torch.sigmoid(S_forward[stu_id] * exer_concept_distill) - torch.sigmoid(
                E_forward[exer_id] * exer_concept_distill)) * knowledge_point
            return self.layers(state.to(torch.float64)).view(-1)

        elif self.cdm_type == 'ncdm':
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                S_forward), self.transfer_exer_layer(E_forward), self.transfer_concept_layer(C_forward)
            state = disc * (torch.sigmoid(S_forward[stu_id]) - torch.sigmoid(
                E_forward[exer_id])) * knowledge_point
            return self.layers(state).view(-1)

        elif self.cdm_type == 'mirt':
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                S_forward), self.transfer_exer_layer(E_forward), self.transfer_concept_layer(C_forward)
            return irf(S_forward[stu_id], disc, E_forward[exer_id])

        elif self.cdm_type == 'irt':
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                S_forward), self.transfer_exer_layer(E_forward), self.transfer_concept_layer(
                C_forward)

            return irf(S_forward[stu_id], disc, E_forward[exer_id])

        else:
            raise ValueError('We do not support it yet')

    def get_mastery_level(self, pin_memory=False):
        if pin_memory:
            device = 'cpu'
        else:
            device = self.device
        R_subgraph_Right = self.graph['right'].to(device)
        R_subgraph_Wrong = self.graph['wrong'].to(device)
        I_subgraph = self.graph['I'].to(device)
        Q_subgraph = self.graph['Q'].to(device)

        exer_info_right = self.exer_emb_right.weight
        exer_info_wrong = self.exer_emb_wrong.weight
        concept_info = self.know_emb.weight

        E_C_right = torch.cat([exer_info_right, concept_info]).to(device)
        E_C_wrong = torch.cat([exer_info_wrong, concept_info]).to(device)

        E_C_info_right = self.E_C_right(Q_subgraph, E_C_right)
        E_C_info_wrong = self.E_C_wrong(Q_subgraph, E_C_wrong)
        #
        stu_info = self.stu_emb.weight
        S_C = torch.cat([stu_info, concept_info]).to(device)
        S_E_right = torch.cat([stu_info, exer_info_right]).to(device)
        S_E_wrong = torch.cat([stu_info, exer_info_wrong]).to(device)
        S_E_info_right = self.S_E_right(R_subgraph_Right, S_E_right)
        S_E_info_wrong = self.S_E_wrong(R_subgraph_Wrong, S_E_wrong)

        self.attn_S = self.attn_S.to(device)
        self.attn_C = self.attn_C.to(device)
        self.attn_E_right = self.attn_E_right.to(device)
        self.attn_E_wrong = self.attn_E_wrong.to(device)
        self.norm_adj = self.norm_adj.to(device)
        self.transfer_stu_layer = self.transfer_stu_layer.to(device)
        self.transfer_exer_layer = self.transfer_exer_layer.to(device)
        self.transfer_concept_layer = self.transfer_concept_layer.to(device)

        E_forward_right = self.attn_E_right.forward(
            [E_C_info_right[:self.prob_num], S_E_info_right[self.stu_num:]])
        E_forward_wrong = self.attn_E_wrong.forward(
            [E_C_info_wrong[:self.prob_num], S_E_info_wrong[self.stu_num:]])
        E_forward = E_forward_right * E_forward_wrong

        S_C_info = self.S_C(I_subgraph, S_C)
        C_forward = self.attn_C.forward(
            [E_C_info_right[self.prob_num:], E_C_info_wrong[self.prob_num:], S_C_info[self.stu_num:]])
        S_forward = self.attn_S.forward(
            [S_E_info_right[:self.stu_num], S_E_info_wrong[:self.stu_num], S_C_info[:self.stu_num]])

        if self.cdm_type == 'glif':
            emb = torch.cat([S_forward, E_forward]).to(device)
            out = self.compute(emb)
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                out[:self.stu_num]), self.transfer_exer_layer(out[self.stu_num:]), self.transfer_concept_layer(
                C_forward)
            stu_concept_distill = concept_distill(self.Involve_Matrix, C_forward)
            return torch.sigmoid(S_forward * stu_concept_distill).detach().cpu().numpy()
        else:
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                S_forward), self.transfer_exer_layer(E_forward), self.transfer_concept_layer(
                C_forward)
            return torch.sigmoid(S_forward).detach().cpu().numpy()
    def get_all_knowledge_emb(self):
        
        device=self.stu_emb.weight.device
        R_subgraph_Right = self.graph['right'].to(device)
        R_subgraph_Wrong = self.graph['wrong'].to(device)
        I_subgraph = self.graph['I'].to(device)
        Q_subgraph = self.graph['Q'].to(device)

        exer_info_right = self.exer_emb_right.weight
        exer_info_wrong = self.exer_emb_wrong.weight
        concept_info = self.know_emb.weight

        E_C_right = torch.cat([exer_info_right, concept_info]).to(device)
        E_C_wrong = torch.cat([exer_info_wrong, concept_info]).to(device)

        E_C_info_right = self.E_C_right(Q_subgraph, E_C_right)
        E_C_info_wrong = self.E_C_wrong(Q_subgraph, E_C_wrong)
        #
        stu_info = self.stu_emb.weight
        S_C = torch.cat([stu_info, concept_info]).to(device)
        S_E_right = torch.cat([stu_info, exer_info_right]).to(device)
        S_E_wrong = torch.cat([stu_info, exer_info_wrong]).to(device)
        S_E_info_right = self.S_E_right(R_subgraph_Right, S_E_right)
        S_E_info_wrong = self.S_E_wrong(R_subgraph_Wrong, S_E_wrong)

        self.attn_S = self.attn_S.to(device)
        self.attn_C = self.attn_C.to(device)
        self.attn_E_right = self.attn_E_right.to(device)
        self.attn_E_wrong = self.attn_E_wrong.to(device)
        self.norm_adj = self.norm_adj.to(device)
        self.transfer_stu_layer = self.transfer_stu_layer.to(device)
        self.transfer_exer_layer = self.transfer_exer_layer.to(device)
        self.transfer_concept_layer = self.transfer_concept_layer.to(device)

        E_forward_right = self.attn_E_right.forward(
            [E_C_info_right[:self.prob_num], S_E_info_right[self.stu_num:]])
        E_forward_wrong = self.attn_E_wrong.forward(
            [E_C_info_wrong[:self.prob_num], S_E_info_wrong[self.stu_num:]])
        E_forward = E_forward_right * E_forward_wrong

        S_C_info = self.S_C(I_subgraph, S_C)
        C_forward = self.attn_C.forward(
            [E_C_info_right[self.prob_num:], E_C_info_wrong[self.prob_num:], S_C_info[self.stu_num:]])
        S_forward = self.attn_S.forward(
            [S_E_info_right[:self.stu_num], S_E_info_wrong[:self.stu_num], S_C_info[:self.stu_num]])

        if self.cdm_type == 'glif':
            emb = torch.cat([S_forward, E_forward]).to(device)
            out = self.compute(emb)
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                out[:self.stu_num]), self.transfer_exer_layer(out[self.stu_num:]), self.transfer_concept_layer(
                C_forward)
            stu_concept_distill = concept_distill(self.Involve_Matrix, C_forward)
            return torch.sigmoid(S_forward * stu_concept_distill).detach().cpu().numpy()
        else:
            S_forward, E_forward, C_forward = self.transfer_stu_layer(
                S_forward), self.transfer_exer_layer(E_forward), self.transfer_concept_layer(
                C_forward)
            return torch.sigmoid(S_forward).detach().cpu().numpy()

    def apply_clipper(self):
        clipper = NoneNegClipper()
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                layer.apply(clipper)


class ICDM(BaseCDModel):
    def __init__(self, stu_num, prob_num, know_num, dim=64, device='cuda:0', graph=None, gcn_layers=3, agg_type='mean',
                 weight_reg=0.05, cdm_type='glif', khop=2, legacy_graph_layers=False):
        super(ICDM, self).__init__()
        self.net = None
        self.know_num = know_num
        self.prob_num = prob_num
        self.stu_num = stu_num
        self._device = device
        self.legacy_graph_layers = legacy_graph_layers
        self.dim = dim
        self.agg_type = agg_type
        self.graph = graph
        self.gcn_layers = gcn_layers
        self.weight_reg = weight_reg
        self.cdm_type = cdm_type
        self.khop = khop

        
        

    def build(self, np_train):
        """Build IGNet with adjacency matrix from training data. Must be called before training."""
        def _get_adj_matrix(tmp_adj):
            adj_mat = tmp_adj + tmp_adj.T
            rowsum = np.array(adj_mat.sum(1))
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)
            norm_adj_tmp = d_mat_inv.dot(adj_mat)
            return norm_adj_tmp.dot(d_mat_inv)

        def _sp_mat_to_sp_tensor(sp_mat):
            coo = sp_mat.tocoo().astype(np.float64)
            indices = torch.from_numpy(np.asarray([coo.row, coo.col]))
            return torch.sparse_coo_tensor(indices, coo.data, coo.shape, dtype=torch.float64).coalesce()

        n_nodes = self.stu_num + self.prob_num
        train_stu = np_train[:, 0]
        train_exer = np_train[:, 1]
        ratings = np.ones_like(train_stu, dtype=np.float64)
        tmp_adj = sp.csr_matrix((ratings, (train_stu, train_exer + self.stu_num)), shape=(n_nodes, n_nodes))
        norm_adj = _sp_mat_to_sp_tensor(_get_adj_matrix(tmp_adj))

        self.net = IGNet(stu_num=self.stu_num, prob_num=self.prob_num, know_num=self.know_num, dim=self.dim,
                        device=self._device, graph=self.graph, norm_adj=norm_adj, gcnlayers=self.gcn_layers,
                        agg_type=self.agg_type, cdm_type=self.cdm_type, khop=self.khop,
                        legacy_graph_layers=self.legacy_graph_layers)
        self.net = self.net.to(torch.float64)

    def forward(self, student_ids, exercise_ids, exercise_features=None):
        self._last_exer_ids = exercise_ids
        return self.net.forward(student_ids, exercise_ids, exercise_features)

    def loss(self, pred, label):
        label = label.to(pred.dtype)
        bce_loss = nn.BCELoss()(pred, label)
        reg_loss = l2_loss(
            self.net.exer_emb_right.weight[self._last_exer_ids],
            self.net.exer_emb_wrong.weight[self._last_exer_ids]
        )
        return bce_loss + self.weight_reg * reg_loss

    def apply_clipper(self):
        self.net.apply_clipper()

    def get_all_knowledge_emb(self):
        self.net.eval()
        return self.net.get_all_knowledge_emb()

    def train(self, mode=True, *args, **kwargs):
        """Support PyTorch mode switching and the historical training entry point."""
        if isinstance(mode, bool) and not args and not kwargs:
            return super().train(mode)
        if isinstance(mode, bool) and 'np_train' in kwargs:
            return self.fit(*args, **kwargs)
        return self.fit(mode, *args, **kwargs)

    def fit(self, np_train, np_val, np_test, q, batch_size, exp_dir, wandb_instance, epoch, lr):
        """
        Train the ICDM model.

        Args:
            np_train: Training data as numpy array [user_id, exer_id, score]
            np_val: Validation data as numpy array
            np_test: Test data as numpy array
            q: Q-matrix as torch tensor
            batch_size: Batch size for training
            exp_dir: Directory to save experiment results
            wandb_instance: WandB instance for logging (can be None)
            epoch: Number of training epochs
            lr: Learning rate

        Returns:
            test_auc, test_accuracy, test_rmse, test_f1, test_doa, best_loss, best_metric, best_epoch
        """
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
        from pycd.evaluate.metrics import doa as compute_doa
        import os

        device = self._device
        self.net = self.net.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

        best_metric = 0.0
        best_epoch = 0
        best_loss = float('inf')
        patience_counter = 0
        early_stop_patience = 5

        # Prepare data loaders
        train_tensor = torch.from_numpy(np_train).to(device)
        val_tensor = torch.from_numpy(np_val).to(device)
        test_tensor = torch.from_numpy(np_test).to(device)

        train_dataset = TensorDataset(train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        for epoch_i in range(1, epoch + 1):
            self.net.train()
            epoch_losses = []

            for batch_data in train_loader:
                batch = batch_data[0]
                student_id = batch[:, 0].long()
                exer_id = batch[:, 1].long()
                score = batch[:, 2].float()
                knowledge_point = q[exer_id]

                self._last_exer_ids = exer_id  # Set for loss computation
                pred = self.net(student_id, exer_id, knowledge_point)
                loss = self.loss(pred, score)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                self.apply_clipper()
                epoch_losses.append(loss.item())

            # Validation
            self.net.eval()
            with torch.no_grad():
                val_student_id = val_tensor[:, 0].long()
                val_exer_id = val_tensor[:, 1].long()
                val_score = val_tensor[:, 2].float()
                val_knowledge_point = q[val_exer_id]

                val_pred = self.net(val_student_id, val_exer_id, val_knowledge_point)
                val_pred_np = val_pred.detach().cpu().numpy()
                val_score_np = val_score.detach().cpu().numpy()

                val_auc = roc_auc_score(val_score_np, val_pred_np)
            # Mean training-batch loss of this epoch (not a validation loss).
            train_loss = sum(epoch_losses) / len(epoch_losses)

            if scheduler:
                scheduler.step(val_auc)

            print(f"Epoch {epoch_i}/{epoch} - Train Loss: {train_loss:.4f}, Val AUC: {val_auc:.4f}")

            # Track best model
            improved = val_auc > best_metric
            if improved:
                best_metric = val_auc
                best_epoch = epoch_i
                best_loss = train_loss
                patience_counter = 0
                # Save best model
                torch.save(self.state_dict(), os.path.join(exp_dir, 'model.pth'))
            else:
                patience_counter += 1

            if wandb_instance:
                import wandb
                wandb.log({
                    'epoch': epoch_i,
                    'train_loss': train_loss,
                    'valid_auc': val_auc,
                    'best_valid_auc': best_metric,
                    'best_epoch': best_epoch,
                })
                wandb.run.summary['best_valid_auc'] = best_metric
                wandb.run.summary['best_epoch'] = best_epoch

            if not improved:
                if patience_counter >= early_stop_patience:
                    print(f"Early stopping at epoch {epoch_i}")
                    break

        # Load best model for testing
        if os.path.exists(os.path.join(exp_dir, 'model.pth')):
            self.load_state_dict(torch.load(os.path.join(exp_dir, 'model.pth')))

        # Test evaluation
        self.net.eval()
        with torch.no_grad():
            test_student_id = test_tensor[:, 0].long()
            test_exer_id = test_tensor[:, 1].long()
            test_score = test_tensor[:, 2].float()
            test_knowledge_point = q[test_exer_id]

            test_pred = self.net(test_student_id, test_exer_id, test_knowledge_point)
            test_pred_np = test_pred.detach().cpu().numpy()
            test_score_np = test_score.detach().cpu().numpy()

            test_auc = roc_auc_score(test_score_np, test_pred_np)
            test_accuracy = accuracy_score(test_score_np, (test_pred_np >= 0.5).astype(int))
            test_rmse = float(np.sqrt(mean_squared_error(test_score_np, test_pred_np)))
            test_f1 = f1_score(test_score_np, (test_pred_np >= 0.5).astype(int))

        # Compute DOA
        q_matrix = q.detach().cpu().numpy()
        # Create DataFrame for DOA computation
        import pandas as pd
        test_df = pd.DataFrame({
            'user_id': test_student_id.detach().cpu().numpy().astype(int),
            'question_id': test_exer_id.detach().cpu().numpy().astype(int),
            'correct': test_score_np.astype(int)
        })
        test_doa = compute_doa(self, q_matrix, test_df)

        # Save test predictions (CSV format consistent with other models)
        pred_file = os.path.join(exp_dir, 'test_predictions.txt')
        test_user_ids = test_student_id.detach().cpu().numpy().astype(int)
        test_exer_ids = test_exer_id.detach().cpu().numpy().astype(int)
        test_labels = test_score_np.astype(int)
        test_pred_labels = (test_pred_np >= 0.5).astype(int)
        with open(pred_file, 'w') as f:
            f.write("user_id,question_id,correct,predict_correct,predict_proba\n")
            for i in range(len(test_pred_np)):
                f.write(f"{test_user_ids[i]},{test_exer_ids[i]},{test_labels[i]},{test_pred_labels[i]},{test_pred_np[i]:.6f}\n")

        print(f"Test AUC: {test_auc:.4f}, Accuracy: {test_accuracy:.4f}, RMSE: {test_rmse:.4f}, F1: {test_f1:.4f}, DOA: {test_doa:.4f}")

        return test_auc, test_accuracy, test_rmse, test_f1, test_doa, best_loss, best_metric, best_epoch