"""SACD with question and concept semantics and Gaussian kernel alignment."""

import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseCDModel


class _PositiveLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, 2 * F.relu(-self.weight) + self.weight, self.bias)


def _alignment(ids, text, initial, gamma):
    """Match pairwise Gaussian kernels and constrain drift from the initial IDs."""

    def kernel(x):
        return torch.exp(-torch.cdist(x, x).square() / (2 * gamma**2))

    ids = F.normalize(ids, dim=1)
    return (
        F.mse_loss(kernel(ids), kernel(F.normalize(text, dim=1))),
        F.mse_loss(ids, F.normalize(initial, dim=1)),
    )


class SACD(BaseCDModel):
    """Fuse learned IDs and fixed normalized text vectors at both granularities.

    The alignment loss uses every KC and all questions in the minibatch,
    including repetitions. The Gaussian kernel widths stay fixed during training.
    """

    max_grad_norm = 1.0

    def __init__(
        self,
        n_students,
        features,
        emb_dim=256,
        hidden_dims=(512, 128),
        dropout=(0.2, 0.5),
        gamma_concept=0.1,
        gamma_question=0.01,
        lambda_align=0.05,
        regularization_weight=0.05,
    ):
        super().__init__()
        if gamma_concept <= 0 or gamma_question <= 0:
            raise ValueError("Gaussian kernel widths must be positive")
        self.gamma_concept = float(gamma_concept)
        self.gamma_question = float(gamma_question)
        self.lambda_align = lambda_align
        self.regularization_weight = regularization_weight
        self.register_buffer("concept_emb_buffer", features["concept"], persistent=False)
        self.register_buffer("question_emb_buffer", features["question"], persistent=False)
        nc, dc = self.concept_emb_buffer.shape
        nq, dq = self.question_emb_buffer.shape

        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.exercise_emb = nn.Embedding(nq, emb_dim)
        self.knowledge_emb = nn.Embedding(nc, emb_dim)
        self.concept_proj = nn.Linear(dc, emb_dim)
        self.concept_fusion_weight = nn.Parameter(torch.tensor(0.5))
        self.question_proj = nn.Linear(dq, emb_dim)
        self.question_fusion_weight = nn.Parameter(torch.tensor(0.5))
        self.e_discrimination = nn.Embedding(nq, 1)
        self.prednet_full1 = _PositiveLinear(nc, hidden_dims[0])
        self.drop_1 = nn.Dropout(dropout[0])
        self.prednet_full2 = _PositiveLinear(hidden_dims[0], hidden_dims[1])
        self.drop_2 = nn.Dropout(dropout[1])
        self.prednet_full3 = _PositiveLinear(hidden_dims[1], 1)
        self.k_diff_full = nn.Linear(emb_dim, 1)
        self.stat_full = nn.Linear(emb_dim, 1)

        for name, param in self.named_parameters():
            if name.endswith("weight") and param.ndim >= 2:
                nn.init.xavier_normal_(param)
            elif name.endswith("bias"):
                nn.init.zeros_(param)
        self.register_buffer("initial_exercise_emb", self.exercise_emb.weight.detach().clone())
        self.register_buffer("initial_knowledge_emb", self.knowledge_emb.weight.detach().clone())
        self._aux_loss = None

    @staticmethod
    def _fuse(ids, text, weight):
        w = torch.sigmoid(weight)
        return (1 - w) * ids + w * text

    def forward(self, student_ids, exercise_ids, q_vector):
        students = self.student_emb(student_ids)
        questions = self.exercise_emb(exercise_ids)
        concepts = self.knowledge_emb.weight
        q_text = self.question_proj(self.question_emb_buffer[exercise_ids])
        c_text = self.concept_proj(self.concept_emb_buffer)
        self._aux_loss = None
        if self.training:
            q_align, q_reg = _alignment(
                questions, q_text, self.initial_exercise_emb[exercise_ids], self.gamma_question
            )
            c_align, c_reg = _alignment(
                concepts, c_text, self.initial_knowledge_emb, self.gamma_concept
            )
            self._aux_loss = (
                self.lambda_align * (q_align + c_align) / 2,
                self.regularization_weight * (q_reg + c_reg) / 2,
            )

        questions = self._fuse(questions, q_text, self.question_fusion_weight)
        concepts = self._fuse(concepts, c_text, self.concept_fusion_weight)
        proficiency = torch.sigmoid(self.stat_full(students[:, None] * concepts)).squeeze(-1)
        difficulty = torch.sigmoid(self.k_diff_full(questions[:, None] * concepts)).squeeze(-1)
        discrimination = torch.sigmoid(self.e_discrimination(exercise_ids))
        interaction = discrimination * (proficiency - difficulty) * q_vector
        hidden = self.drop_1(torch.tanh(self.prednet_full1(interaction)))
        hidden = self.drop_2(torch.tanh(self.prednet_full2(hidden)))
        return torch.sigmoid(self.prednet_full3(hidden)).squeeze(-1)

    def loss(self, pred, label):
        loss = F.binary_cross_entropy(pred, label)
        if self.training:
            align, reg = self._aux_loss
            loss = loss + align + reg
        return loss

    @torch.no_grad()
    def get_all_knowledge_emb(self):
        concepts = self._fuse(
            self.knowledge_emb.weight,
            self.concept_proj(self.concept_emb_buffer),
            self.concept_fusion_weight,
        )
        students = self.student_emb.weight * self.stat_full.weight
        return torch.sigmoid(students @ concepts.T + self.stat_full.bias)
