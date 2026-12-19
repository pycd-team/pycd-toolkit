"""H2CD with question and student–question hypergraphs."""

import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseCDModel


class _ComparisonHead(nn.Module):
    """Compare student mastery and question difficulty along one learned direction."""

    def __init__(self, dim):
        super().__init__()
        self.f_sk = nn.Linear(2 * dim, dim)
        self.f_qk = nn.Linear(2 * dim, dim)
        self.projection_vector = nn.Parameter(torch.randn(dim, 1))
        nn.init.xavier_uniform_(self.projection_vector)
        self.logit_scale = nn.Parameter(torch.ones(1))
        self.comparison_mlp = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))

    def score(self, nodes, concepts, layer):
        nodes = nodes.unsqueeze(1).expand(-1, concepts.size(1), -1)
        pairs = torch.cat((nodes, concepts), dim=-1)
        return (torch.tanh(layer(pairs)) @ self.projection_vector).squeeze(-1)

    def forward(self, students, questions, concepts, mask):
        # Both comparisons share the same per-batch concept representation.
        concepts = concepts.unsqueeze(0).expand(len(students), -1, -1)
        mastery = self.score(students, concepts, self.f_sk)
        difficulty = self.score(questions, concepts, self.f_qk)
        utility = self.comparison_mlp((mastery - difficulty).unsqueeze(-1)).squeeze(-1)
        mean = (mask * utility).sum(1) / (mask.sum(1) + 1e-8)
        return torch.sigmoid(self.logit_scale * mean)


def _incidence(rows, cols, values, num_nodes, num_edges):
    """Return sparse node–edge incidence and inverse square root degrees."""
    h = torch.sparse_coo_tensor(
        torch.stack((rows, cols)), values, (num_nodes, num_edges)
    ).coalesce()
    dv = values.new_zeros(num_nodes).index_add(0, h.indices()[0], h.values())
    de = values.new_zeros(num_edges).index_add(0, h.indices()[1], h.values())
    return h, (dv + 1e-6).pow(-0.5), (de + 1e-6).pow(-0.5)


def _propagate(x, graph, weights=None):
    h, dv, de = graph
    if weights is not None:
        de = de * weights.clamp_min(1e-6)
    scaled = x * dv[:, None]
    messages = torch.sparse.mm(h.t(), scaled)
    out = torch.sparse.mm(h, messages * de[:, None])
    return out * dv[:, None]


class H2CD(BaseCDModel):
    """Joint attention over question KCs and step KCs, followed by batch propagation.

    The input features include two incidence lists in the graph's original
    order. The dataset Q-matrix separately masks the output of the comparison
    head. The student–question graph depends on minibatch membership.
    """

    def __init__(
        self,
        n_students,
        features,
        emb_dim=128,
        feature_dim=64,
        layers=3,
        sq_layers=1,
        graph_dropout=0.3,
        device="cpu",
    ):
        super().__init__()
        if layers < 0 or sq_layers < 0:
            raise ValueError("Graph layer counts must be non-negative")
        if not hasattr(torch.Tensor, "scatter_reduce"):
            raise RuntimeError("H2CD needs PyTorch with Tensor.scatter_reduce (>= 1.12)")
        for name, values in features.items():
            self.register_buffer(name, values, persistent=False)
        self.n_students = n_students
        self.n_questions = len(self.question)
        self.n_concepts = len(self.concept)
        self.n_nodes = n_students + self.n_questions + self.n_concepts + len(self.step)

        d = feature_dim
        self.proj_q = nn.Linear(self.question.shape[1], d)
        self.proj_k = nn.Linear(self.concept.shape[1], d)
        self.proj_s = nn.Linear(self.step.shape[1], d)
        self.projection_head = _ComparisonHead(d)
        self.q_att_q = nn.Linear(d, d, bias=False)
        self.q_att_k = nn.Linear(d, d, bias=False)
        self.q_att_s = nn.Linear(d, d, bias=False)
        self.attn_tau = nn.Parameter(torch.tensor(1.0))
        # Question hyperedges have unit weights when edge features are absent.
        self.edge_weight_q = nn.Linear(d, 1).requires_grad_(False)
        self.edge_weight_sq = nn.Linear(2 * d, 1)
        self.layer_norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.sq_layer_norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(sq_layers))
        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.proj_student = nn.Linear(emb_dim, d) if emb_dim != d else nn.Identity()
        self.alpha_msg_q = nn.Parameter(torch.tensor(0.1))
        self.alpha_msg_sq = nn.Parameter(torch.tensor(0.05))
        self.graph_dropout = nn.Dropout(graph_dropout)
        self.to(device)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.xavier_normal_(module.weight)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _question_graph(self, questions, concepts, steps):
        tau = F.softplus(self.attn_tau).clamp(0.1, 10.0)
        scale = (questions.shape[1] ** 0.5) * tau

        def attention(nodes, rows, cols, key_projection):
            query = self.q_att_q(questions)[cols]
            keys = key_projection(nodes)[rows]
            return (query * keys).sum(-1) / scale

        kc = attention(concepts, self.kc_row, self.kc_col, self.q_att_k)
        step = attention(steps, self.step_row, self.step_col, self.q_att_s)
        logits = torch.cat((kc, step))
        columns = torch.cat((self.kc_col, self.step_col))
        # Segment softmax jointly over both types of concept for each question.
        maximum = logits.new_full((self.n_questions,), -torch.inf)
        maximum = maximum.scatter_reduce(0, columns, logits, reduce="amax")
        exp = (logits - maximum[columns]).exp()
        denom = logits.new_zeros(self.n_questions).index_add(0, columns, exp)
        attention = (exp / (denom[columns] + 1e-12)).clamp_min(1e-8)

        ids = torch.arange(self.n_questions, device=questions.device)
        start = self.n_students + self.n_questions
        rows = torch.cat(
            (start + self.kc_row, start + self.n_concepts + self.step_row, self.n_students + ids)
        )
        values = torch.cat((attention, questions.new_ones(self.n_questions)))
        return _incidence(rows, torch.cat((columns, ids)), values, self.n_nodes, self.n_questions)

    def _project_features(self):
        return self.proj_q(self.question), self.proj_k(self.concept), self.proj_s(self.step)

    def _nodes(self, *, apply_dropout=True):
        features = self._project_features()
        students = self.proj_student(self.student_emb.weight)
        x = torch.cat((students, *features))
        if self.layer_norms:
            # Project separately so attention and node messages accumulate gradients independently.
            graph = self._question_graph(*self._project_features())
            for norm in self.layer_norms:
                message = F.relu(self.alpha_msg_q * _propagate(norm(x), graph))
                x = x + (self.graph_dropout(message) if apply_dropout else message)
        return x

    def _lookup(self, x, student_ids, exercise_ids):
        students = x[: self.n_students]
        questions = x[self.n_students : self.n_students + self.n_questions]
        return F.embedding(student_ids, students), F.embedding(exercise_ids, questions)

    def forward(self, student_ids, exercise_ids, q_vector):
        x = self._nodes()
        question_ids = self.n_students + exercise_ids
        if self.sq_layer_norms:
            batch = len(student_ids)
            rows = torch.stack((student_ids, question_ids), dim=1).reshape(-1)
            cols = torch.arange(batch, device=x.device).repeat_interleave(2)
            graph = _incidence(rows, cols, x.new_ones(2 * batch), self.n_nodes, batch)
            for norm in self.sq_layer_norms:
                pairs = torch.cat(self._lookup(x, student_ids, exercise_ids), dim=-1)
                weights = F.softplus(self.edge_weight_sq(pairs).squeeze(-1)) + 1e-6
                message = self.alpha_msg_sq * _propagate(norm(x), graph, weights)
                x = x + self.graph_dropout(F.relu(message))
        start = self.n_students + self.n_questions
        return self.projection_head(
            *self._lookup(x, student_ids, exercise_ids),
            x[start : start + self.n_concepts],
            q_vector.float(),
        )

    @torch.no_grad()
    def get_all_knowledge_emb(self):
        """Per-KC probability at zero difficulty, independent of the test batch.

        The learned comparator can be decreasing. Applying it to the projected
        score fixes the direction without using held-out responses.
        """
        x = self._nodes(apply_dropout=False)
        start = self.n_students + self.n_questions
        concepts = x[start : start + self.n_concepts]
        head = self.projection_head
        scores = torch.cat(
            [
                head.score(chunk, concepts.expand(len(chunk), -1, -1), head.f_sk)
                for chunk in x[: self.n_students].split(64)
            ]
        )
        utility = head.comparison_mlp(scores.unsqueeze(-1)).squeeze(-1)
        return torch.sigmoid(head.logit_scale * utility)
