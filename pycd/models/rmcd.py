"""RMCD (IJCAI 2026) adapted to the pyCD model interface.

The relation encoder, MoE diagnosis head, load-balancing regularizer, and
non-negative expert constraint follow the authors' implementation:
https://github.com/swu-qjw-lab/code/tree/main/RMCD
"""

import torch
import torch.nn as nn

try:
    from torch_geometric.nn import GATConv, HeteroConv
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "RMCD requires torch-geometric; install the project requirements."
    ) from exc


class MoE(nn.Module):
    def __init__(self, emb_dim, num_experts=2, t_min=0.3, t_max=5.0):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            nn.Linear(emb_dim, 1) for _ in range(num_experts)
        )
        self.gate = nn.Sequential(
            nn.Linear(3 * emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, num_experts),
        )
        self.log_t = nn.Parameter(torch.tensor(0.0))
        self.t_min, self.t_max = float(t_min), float(t_max)

    def forward(self, diff, student_local, exercise_local, concept_local, q):
        batch_size, concept_count, emb_dim = diff.shape
        mask = q > 0
        student_by_k = diff.new_zeros(batch_size, concept_count, emb_dim)
        exercise_by_k = diff.new_zeros(batch_size, concept_count, emb_dim)
        concept_batch = diff.new_zeros(batch_size, concept_count, emb_dim)
        batch_idx, concept_idx = mask.nonzero(as_tuple=True)
        if batch_idx.numel():
            student_by_k[batch_idx, concept_idx] = student_local[batch_idx]
            exercise_by_k[batch_idx, concept_idx] = exercise_local[batch_idx]
            concept_batch[batch_idx, concept_idx] = concept_local[concept_idx]
        gate_input = torch.cat(
            (student_by_k, exercise_by_k, concept_batch), dim=-1
        )
        temperature = torch.exp(self.log_t).clamp(self.t_min, self.t_max)
        gate_probability = torch.softmax(self.gate(gate_input) / temperature, dim=-1)
        expert_outputs = torch.stack(
            [expert(diff) for expert in self.experts], dim=-1
        )
        output = torch.sum(
            gate_probability.unsqueeze(2) * expert_outputs, dim=-1
        )
        mask_float = mask.to(diff.dtype)
        denominator = mask_float.sum().clamp_min(1.0)
        usage = (gate_probability * mask_float.unsqueeze(-1)).sum(
            dim=(0, 1)
        ) / denominator
        balance_loss = ((usage - 1.0 / self.num_experts) ** 2).sum()
        return output, gate_probability, balance_loss


class RelationAwareFusion(nn.Module):
    def __init__(self, emb_dim, num_layers, hetero_data, edge_init_noise=0.05):
        super().__init__()
        self.emb_dim = emb_dim
        self.hetero_data = hetero_data
        edges = hetero_data.edge_index_dict
        self.register_buffer("uk_edge_index", edges["user", "u_k", "knowledge"])
        self.register_buffer("ek_edge_index", edges["exercise", "e_k", "knowledge"])
        self.register_buffer("ue_edge_index", edges["user", "u_e", "exercise"])
        self.register_buffer("eu_edge_index", edges["exercise", "e_u", "user"])
        self.num_students = hetero_data["user"].num_nodes
        self.num_exercises = hetero_data["exercise"].num_nodes
        self.num_concepts = hetero_data["knowledge"].num_nodes
        self.node_update_u = nn.Linear(2 * emb_dim, emb_dim)
        self.node_update_e = nn.Linear(2 * emb_dim, emb_dim)
        self.node_update_k = nn.Linear(3 * emb_dim, emb_dim)
        self.ln_node_u = nn.LayerNorm(emb_dim)
        self.ln_node_e = nn.LayerNorm(emb_dim)
        self.ln_node_k = nn.LayerNorm(emb_dim)
        self.edge_update_sc = nn.Linear(3 * emb_dim, emb_dim)
        self.edge_update_ce = nn.Linear(3 * emb_dim, emb_dim)
        self.gate_sc_layer = nn.Linear(3 * emb_dim, emb_dim)
        self.gate_ce_layer = nn.Linear(3 * emb_dim, emb_dim)
        self.edge_sc_logit = nn.Parameter(
            torch.randn(self.uk_edge_index.size(1), emb_dim) * edge_init_noise
        )
        self.edge_ce_logit = nn.Parameter(
            torch.randn(self.ek_edge_index.size(1), emb_dim) * edge_init_noise
        )
        self.gnn_layers = nn.ModuleList(
            HeteroConv(
                {
                    ("user", "u_e", "exercise"): GATConv(
                        emb_dim, emb_dim, heads=1, concat=False, add_self_loops=False
                    ),
                    ("exercise", "e_k", "knowledge"): GATConv(
                        emb_dim, emb_dim, heads=1, concat=False, add_self_loops=False
                    ),
                    ("exercise", "e_u", "user"): GATConv(
                        emb_dim, emb_dim, heads=1, concat=False, add_self_loops=False
                    ),
                    ("knowledge", "k_e", "exercise"): GATConv(
                        emb_dim, emb_dim, heads=1, concat=False, add_self_loops=False
                    ),
                },
                aggr="mean",
            )
            for _ in range(num_layers)
        )

    @staticmethod
    def scatter_sum(source, index, size):
        output = source.new_zeros(size, source.size(1))
        if source.numel():
            output.index_add_(0, index, source)
        return output

    @classmethod
    def scatter_mean(cls, source, index, size):
        output = cls.scatter_sum(source, index, size)
        count = source.new_zeros(size, 1)
        if source.numel():
            count.index_add_(0, index, source.new_ones(index.size(0), 1))
        return output / count.clamp_min(1.0)

    def encode(self, h_k, h_e, h_u):
        edge_sc_logit, edge_ce_logit = self.edge_sc_logit, self.edge_ce_logit
        u_idx, k_from_u = self.uk_edge_index
        e_idx, k_from_e = self.ek_edge_index
        for layer in self.gnn_layers:
            h_dict = {"user": h_u, "exercise": h_e, "knowledge": h_k}
            edge_dict = {
                ("user", "u_e", "exercise"): self.ue_edge_index,
                ("exercise", "e_k", "knowledge"): self.ek_edge_index,
                ("exercise", "e_u", "user"): self.eu_edge_index,
                ("knowledge", "k_e", "exercise"): self.ek_edge_index.flip(0),
            }
            update = layer(h_dict, edge_dict)
            h_u = h_u + update.get("user", torch.zeros_like(h_u))
            h_e = h_e + update.get("exercise", torch.zeros_like(h_e))
            h_k = h_k + update.get("knowledge", torch.zeros_like(h_k))
            edge_sc, edge_ce = torch.sigmoid(edge_sc_logit), torch.sigmoid(edge_ce_logit)
            input_sc = torch.cat((edge_sc, h_u[u_idx], h_k[k_from_u]), dim=-1)
            input_ce = torch.cat((edge_ce, h_k[k_from_e], h_e[e_idx]), dim=-1)
            attention_sc = torch.sigmoid(
                (h_u[u_idx] * h_k[k_from_u]).sum(dim=-1, keepdim=True)
            )
            attention_ce = torch.sigmoid(
                (h_k[k_from_e] * h_e[e_idx]).sum(dim=-1, keepdim=True)
            )
            gate_sc = torch.sigmoid(self.gate_sc_layer(input_sc))
            gate_ce = torch.sigmoid(self.gate_ce_layer(input_ce))
            edge_sc_logit = gate_sc * edge_sc_logit + (
                1.0 - gate_sc
            ) * self.edge_update_sc(input_sc) * attention_sc
            edge_ce_logit = gate_ce * edge_ce_logit + (
                1.0 - gate_ce
            ) * self.edge_update_ce(input_ce) * attention_ce
            edge_sc, edge_ce = torch.sigmoid(edge_sc_logit), torch.sigmoid(edge_ce_logit)
            h_u = self.ln_node_u(
                h_u + self.node_update_u(torch.cat((
                    h_u, self.scatter_sum(
                        edge_sc * h_k[k_from_u], u_idx, self.num_students
                    )), dim=-1))
            )
            h_e = self.ln_node_e(
                h_e + self.node_update_e(torch.cat((
                    h_e, self.scatter_sum(
                        edge_ce * h_k[k_from_e], e_idx, self.num_exercises
                    )), dim=-1))
            )
            h_k = self.ln_node_k(
                h_k + self.node_update_k(torch.cat((
                    h_k,
                    self.scatter_sum(edge_sc * h_u[u_idx], k_from_u, self.num_concepts),
                    self.scatter_sum(edge_ce * h_e[e_idx], k_from_e, self.num_concepts),
                ), dim=-1))
            )
        return torch.sigmoid(edge_sc_logit), torch.sigmoid(edge_ce_logit), h_u, h_e, h_k

    def forward(self, h_k, h_e, h_u, student_ids, exercise_ids):
        edge_sc, edge_ce, h_u, h_e, h_k = self.encode(h_k, h_e, h_u)
        u_idx, k_from_u = self.uk_edge_index
        e_idx, k_from_e = self.ek_edge_index
        batch_size = student_ids.size(0)
        z_sc = h_k.new_zeros(batch_size, self.num_concepts, self.emb_dim)
        z_ce = h_k.new_zeros(batch_size, self.num_concepts, self.emb_dim)
        seen = torch.zeros(
            batch_size, self.num_concepts, dtype=torch.bool, device=h_k.device
        )
        student_mask = student_ids[:, None] == u_idx[None, :]
        if student_mask.any():
            batch_idx, edge_idx = student_mask.nonzero(as_tuple=True)
            concept_idx = k_from_u[edge_idx]
            z_sc.view(-1, self.emb_dim).index_add_(
                0, batch_idx * self.num_concepts + concept_idx, edge_sc[edge_idx]
            )
            seen[batch_idx, concept_idx] = True
        exercise_mask = exercise_ids[:, None] == e_idx[None, :]
        if exercise_mask.any():
            batch_idx, edge_idx = exercise_mask.nonzero(as_tuple=True)
            concept_idx = k_from_e[edge_idx]
            z_ce.view(-1, self.emb_dim).index_add_(
                0, batch_idx * self.num_concepts + concept_idx, edge_ce[edge_idx]
            )
        if edge_sc.numel():
            concept_prior = self.scatter_mean(edge_sc, k_from_u, self.num_concepts)
            student_prior = self.scatter_mean(edge_sc, u_idx, self.num_students)
            missing = (~seen) & (z_ce.abs().sum(dim=-1) > 0)
            if missing.any():
                batch_idx, concept_idx = missing.nonzero(as_tuple=True)
                z_sc[batch_idx, concept_idx] = 0.5 * (
                    concept_prior[concept_idx] + student_prior[student_ids[batch_idx]]
                )
        return z_sc, z_ce, h_u, h_e, h_k

    def all_student_mastery(self, h_k, h_e, h_u):
        """Scalarize the original student-concept relation vectors for pyCD DOA."""
        edge_sc, _, _, _, _ = self.encode(h_k, h_e, h_u)
        u_idx, k_idx = self.uk_edge_index
        relation = edge_sc.mean(dim=-1)
        mastery = relation.new_zeros(self.num_students, self.num_concepts)
        counts = relation.new_zeros(self.num_students, self.num_concepts)
        mastery.index_put_((u_idx, k_idx), relation, accumulate=True)
        counts.index_put_((u_idx, k_idx), torch.ones_like(relation), accumulate=True)
        concept_prior = self.scatter_mean(
            edge_sc, k_idx, self.num_concepts
        ).mean(dim=-1)
        student_prior = self.scatter_mean(
            edge_sc, u_idx, self.num_students
        ).mean(dim=-1)
        observed = counts > 0
        mastery[observed] /= counts[observed]
        fill = 0.5 * (student_prior[:, None] + concept_prior[None, :])
        mastery[~observed] = fill[~observed]
        return mastery


class RMCD(nn.Module):
    def __init__(self, student_num, exercise_num, knowledge_num, hetero_data,
                 emb_dim=128, num_layers=1, num_experts=2,
                 moe_loss_weight=0.3, edge_init_noise=0.05):
        super().__init__()
        self.student_emb = nn.Embedding(student_num, emb_dim)
        self.knowledge_emb = nn.Embedding(knowledge_num, emb_dim)
        self.exercise_emb = nn.Embedding(exercise_num, emb_dim)
        self.fusion = RelationAwareFusion(
            emb_dim, num_layers, hetero_data, edge_init_noise
        )
        self.moe = MoE(emb_dim, num_experts)
        self.moe_loss_weight = moe_loss_weight
        self._balance_loss = None
        for name, parameter in self.named_parameters():
            if "weight" in name:
                if parameter.dim() > 1:
                    nn.init.xavier_normal_(parameter)
                else:
                    nn.init.normal_(parameter, mean=0.0, std=0.01)

    def forward(self, student_ids, exercise_ids, q):
        mastery, difficulty, h_u, h_e, h_k = self.fusion(
            self.knowledge_emb.weight, self.exercise_emb.weight,
            self.student_emb.weight, student_ids, exercise_ids
        )
        output, _, self._balance_loss = self.moe(
            mastery - difficulty, h_u[student_ids], h_e[exercise_ids], h_k, q
        )
        probability = torch.sigmoid(output)
        denominator = q.sum(dim=1, keepdim=True).clamp_min(1.0)
        return ((probability * q.unsqueeze(2)).sum(dim=1) / denominator).squeeze(-1)

    def loss(self, prediction, label):
        main_loss = nn.functional.binary_cross_entropy(prediction, label.float())
        return main_loss if self._balance_loss is None else (
            main_loss + self.moe_loss_weight * self._balance_loss
        )

    def apply_clipper(self):
        with torch.no_grad():
            for expert in self.moe.experts:
                expert.weight.clamp_(min=0.0)

    def get_all_knowledge_emb(self):
        with torch.no_grad():
            return self.fusion.all_student_mastery(
                self.knowledge_emb.weight,
                self.exercise_emb.weight,
                self.student_emb.weight,
            )
