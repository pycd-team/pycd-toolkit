"""Cognitive skill-guided knowledge adaptation for response prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseCDModel


class _NonlinearProjector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.base_linear = nn.Linear(width, 64)
        self.basis_weights = nn.Parameter(torch.empty(64, 3))
        self.frequency1 = nn.Linear(width, 1)
        self.frequency2 = nn.Linear(width, 1)
        nn.init.xavier_uniform_(self.base_linear.weight)
        nn.init.zeros_(self.base_linear.bias)
        nn.init.normal_(self.basis_weights, std=0.02)

    def forward(self, x):
        base = self.base_linear(x)
        weights = self.basis_weights
        basis = (
            weights[:, 0] * F.silu(base)
            + weights[:, 1] * torch.sin(base * torch.pi * self.frequency1(x))
            + weights[:, 2] * torch.cos(base * torch.pi * self.frequency2(x))
        )
        return base + basis


class _CSGuidedKCAdaptation(nn.Module):
    def __init__(self, emb_dim, a_dim):
        super().__init__()
        self.context_projector = _NonlinearProjector(emb_dim + a_dim)
        self.kc_projector = _NonlinearProjector(emb_dim)
        self.bilinear_dropout = nn.Dropout(0.01)
        self.q_proj = nn.Linear(1, 64)
        self.out_proj = nn.Sequential(
            nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, emb_dim)
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.out_proj[-1].weight, std=1e-4)

    def forward(self, knowledge, exercise, a, q):
        batch, concepts = q.shape
        # Only the main diagnosis path updates the exercise embedding.
        context = torch.cat([exercise.detach(), a], dim=-1)
        semantic = self.context_projector(context).view(batch, 1, 4, 16)
        features = self.kc_projector(knowledge).view(batch, concepts, 4, 16)
        structure = self.q_proj(q.unsqueeze(-1)).view(batch, concepts, 4, 16)
        fused = (semantic * features + structure) * q.view(batch, concepts, 1, 1)
        return self.out_proj(self.bilinear_dropout(fused.view(batch, concepts, 64)))


class CSCD(BaseCDModel):
    """Adapt knowledge concept embeddings to an exercise's cognitive skills.

    The fixed A matrix has one row per mapped exercise. Supply the same
    matrix again when loading a checkpoint. The Q matrix selects which
    concepts contribute to each response probability.
    """

    def __init__(self, n_students, n_exercises, n_concepts, a_matrix, emb_dim=64):
        super().__init__()
        a = torch.as_tensor(a_matrix, dtype=torch.float32)
        if a.ndim != 2 or a.shape[0] != n_exercises or not a.shape[1]:
            raise ValueError("Expected one nonempty A vector per exercise")
        if not torch.isfinite(a).all():
            raise ValueError("A matrix must contain only finite values")
        self.register_buffer("a_matrix", a.detach().clone(), persistent=False)
        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
        self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
        self.emb_dropout = nn.Dropout(0.2)
        nn.init.kaiming_normal_(self.knowledge_emb)
        self.f_sk = nn.Linear(emb_dim * 2, n_concepts)
        self.f_ek = nn.Linear(emb_dim * 2, n_concepts)
        self.f_se = nn.Linear(n_concepts, 1)
        self.kc_adaptation = _CSGuidedKCAdaptation(emb_dim, a.shape[1])
        self.fusion_alpha = nn.Parameter(torch.tensor(0.1))
        for name, param in self.named_parameters():
            if param.dim() >= 2 and "weight" in name:
                nn.init.xavier_normal_(param)
        nn.init.xavier_normal_(self.knowledge_emb)

    def forward(self, stu_id, exer_id, q_vector):
        """Return one probability per student, exercise and Q row."""
        if stu_id.ndim != 1 or exer_id.shape != stu_id.shape:
            raise ValueError("Expected matching one-dimensional student and exercise IDs")
        if q_vector.shape != (stu_id.size(0), self.knowledge_emb.size(0)):
            raise ValueError("Expected one Q row per response with one column per concept")
        q_vector = q_vector.to(dtype=self.knowledge_emb.dtype)
        student = self.emb_dropout(self.student_emb(stu_id))
        exercise = self.emb_dropout(self.exercise_emb(exer_id))
        static = self.knowledge_emb.unsqueeze(0).expand(stu_id.size(0), -1, -1)
        delta_k = self.kc_adaptation(static, exercise, self.a_matrix[exer_id], q_vector)
        knowledge = static + F.softplus(self.fusion_alpha) * delta_k
        students = student.unsqueeze(1).expand_as(knowledge)
        exercises = exercise.unsqueeze(1).expand_as(knowledge)
        ability = torch.sigmoid(self.f_sk(torch.cat([students, knowledge], dim=-1)))
        difficulty = torch.sigmoid(self.f_ek(torch.cat([exercises, knowledge], dim=-1)))
        utility = self.f_se(ability - difficulty).squeeze(-1)
        logits = (utility * q_vector).sum(dim=1) / (q_vector.sum(dim=1) + 1e-8)
        return torch.sigmoid(logits)
