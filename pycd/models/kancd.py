# pycd/models/kancd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCDModel

class PosLinear(nn.Linear):
    def forward(self, input):
        weight = 2 * F.relu(-self.weight) + self.weight
        return F.linear(input, weight, self.bias)

class KaNCD(BaseCDModel):
    """Knowledge and Neural Cognitive Diagnosis Model"""
    def __init__(self, n_concepts, n_exercises, n_students,
                 emb_dim=20, mf_type='gmf',
                 hidden_dims=(256, 128), dropout=(0.5, 0.5)):
        
        assert mf_type in ['mf', 'gmf', 'ncf1', 'ncf2'], \
        f"mf_type must be one of ['mf', 'gmf', 'ncf1', 'ncf2'], but got {mf_type}"
        
        super().__init__()
        self.n_concepts = n_concepts
        self.emb_dim = emb_dim
        self.mf_type = mf_type

        # 嵌入层
        self.student_emb = nn.Embedding(n_students, emb_dim)
        self.exercise_emb = nn.Embedding(n_exercises, emb_dim)
        self.knowledge_emb = nn.Parameter(torch.zeros(n_concepts, emb_dim))
        self.e_discrimination = nn.Embedding(n_exercises, 1)

        # MF类型特定的层
        if mf_type == 'gmf':
            self.k_diff_full = nn.Linear(emb_dim, 1)
            self.stat_full = nn.Linear(emb_dim, 1)
        elif mf_type == 'ncf1':
            self.k_diff_full = nn.Linear(2 * emb_dim, 1)
            self.stat_full = nn.Linear(2 * emb_dim, 1)
        elif mf_type == 'ncf2':
            self.k_diff_full1 = nn.Linear(2 * emb_dim, emb_dim)
            self.k_diff_full2 = nn.Linear(emb_dim, 1)
            self.stat_full1 = nn.Linear(2 * emb_dim, emb_dim)
            self.stat_full2 = nn.Linear(emb_dim, 1)

        # 预测网络
        d1, d2 = hidden_dims
        self.fc1 = PosLinear(n_concepts, d1)
        self.drop1 = nn.Dropout(dropout[0])
        self.fc2 = PosLinear(d1, d2)
        self.drop2 = nn.Dropout(dropout[1])
        self.fc3 = PosLinear(d2, 1)

        # 参数初始化
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
        nn.init.xavier_normal_(self.knowledge_emb)

    def _get_knowledge_state(self, stu_emb):
        batch, dim = stu_emb.size()
        stu_emb = stu_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        knowledge_emb = self.knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)

        if self.mf_type == 'mf':
            return torch.sigmoid((stu_emb * knowledge_emb).sum(dim=-1, keepdim=False))
        elif self.mf_type == 'gmf':
            return torch.sigmoid(self.stat_full(stu_emb * knowledge_emb)).view(batch, -1)
        elif self.mf_type == 'ncf1':
            return torch.sigmoid(self.stat_full(torch.cat((stu_emb, knowledge_emb), dim=-1))).view(batch, -1)
        elif self.mf_type == 'ncf2':
            x = torch.sigmoid(self.stat_full1(torch.cat((stu_emb, knowledge_emb), dim=-1)))
            return torch.sigmoid(self.stat_full2(x)).view(batch, -1)

    def _get_knowledge_difficulty(self, exer_emb):
        batch, dim = exer_emb.size()
        exer_emb = exer_emb.view(batch, 1, dim).repeat(1, self.n_concepts, 1)
        knowledge_emb = self.knowledge_emb.repeat(batch, 1).view(batch, self.n_concepts, -1)

        if self.mf_type == 'mf':
            return torch.sigmoid((exer_emb * knowledge_emb).sum(dim=-1, keepdim=False))
        elif self.mf_type == 'gmf':
            return torch.sigmoid(self.k_diff_full(exer_emb * knowledge_emb)).view(batch, -1)
        elif self.mf_type == 'ncf1':
            return torch.sigmoid(self.k_diff_full(torch.cat((exer_emb, knowledge_emb), dim=-1))).view(batch, -1)
        elif self.mf_type == 'ncf2':
            x = torch.sigmoid(self.k_diff_full1(torch.cat((exer_emb, knowledge_emb), dim=-1)))
            return torch.sigmoid(self.k_diff_full2(x)).view(batch, -1)

    def forward(self, stu_id, exer_id, q_vector):
        # 获取嵌入
        stu_emb = self.student_emb(stu_id)
        exer_emb = self.exercise_emb(exer_id)
        
        # 获取知识状态和难度
        knowledge_state = self._get_knowledge_state(stu_emb)
        knowledge_diff = self._get_knowledge_difficulty(exer_emb)
        
        # 获取练习区分度
        disc = torch.sigmoid(self.e_discrimination(exer_id))
        
        # 预测层
        x = disc * (knowledge_state - knowledge_diff) * q_vector
        x = self.drop1(torch.tanh(self.fc1(x)))
        x = self.drop2(torch.tanh(self.fc2(x)))
        y = torch.sigmoid(self.fc3(x)).view(-1)
        
        return y