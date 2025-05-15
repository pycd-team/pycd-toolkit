import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCDModel

# 导入所需的工具类
class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)

class SVGCD(BaseCDModel):
    """
    Semantic Virtual Graph-Based Cognitive Diagnosis Model
    
    此模型将语义虚拟图用于认知诊断，融合了图神经网络和对比学习
    """
    def __init__(self, n_students, n_exercises, n_concepts, 
                 emb_dim=128, 
                 hidden_dims=(256, 128), 
                 dropout_rate=0.5,
                 n_gnn_layer=2,
                 cl_tau=0.7,
                 cl_weight=0.5,
                 beta=0.4,
                 se_norm_graph_info=None,
                 device='cuda:0' if torch.cuda.is_available() else 'cpu'):
        """
        参数初始化
        
        Args:
            n_students: 学生数量
            n_exercises: 习题数量
            n_concepts: 知识点数量
            emb_dim: 嵌入维度
            hidden_dims: 隐藏层维度
            dropout_rate: Dropout率
            n_gnn_layer: GNN层数
            cl_tau: 对比学习温度参数
            cl_weight: 对比学习权重
            beta: KL散度损失权重
            se_norm_graph_info: 语义图信息
            device: 计算设备
        """
        super().__init__()
        # 基本参数
        self.n_user = n_students
        self.n_exer = n_exercises
        self.n_cpt = n_concepts
        self.emb_dim = emb_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.n_gnn_layer = n_gnn_layer
        self.cl_tau = cl_tau
        self.cl_weight = cl_weight
        self.beta = beta
        self.device = device
        
        # 初始化模型
        self._build_model()
        
        # 语义图
        if se_norm_graph_info is not None:
            self._setup_semantic_graphs(se_norm_graph_info)
    
    def _build_model(self):
        """构建模型组件"""
        init = nn.init.xavier_uniform_
        
        # 嵌入层
        self.stu_emb = nn.Parameter(init(torch.empty(self.n_user, self.emb_dim)))
        self.exer_emb = nn.Parameter(init(torch.empty(self.n_exer, self.emb_dim)))
        self.cpt_emb = nn.Parameter(init(torch.empty(self.n_cpt, self.emb_dim)))
        self.exer_disc = nn.Parameter(init(torch.empty(self.n_exer, 1)))
        
        # 认知诊断层
        self.prednet_stu = PosLinear(self.n_cpt, self.n_cpt)
        self.prednet_exer = PosLinear(self.n_cpt, self.n_cpt)
        
        # 验证诊断结果
        self.prednet_1 = PosLinear(self.n_cpt, self.hidden_dims[0])
        self.drop_1 = nn.Dropout(p=self.dropout_rate)
        self.prednet_2 = PosLinear(self.hidden_dims[0], self.hidden_dims[1])
        self.drop_2 = nn.Dropout(p=self.dropout_rate)
        self.prednet_final = PosLinear(self.hidden_dims[1], 1)
        
        # 语义GNN编码器和解码器
        self.ct_encoder_std = nn.Sequential(
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Softplus()
        )
        self.ict_encoder_std = nn.Sequential(
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Softplus()
        )
        
        self.ct_decoder = nn.Sequential(
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Linear(self.n_cpt, 1)
        )
        self.ict_decoder = nn.Sequential(
            nn.Linear(self.n_cpt, self.n_cpt), 
            nn.Linear(self.n_cpt, 1)
        )

    def _setup_semantic_graphs(self, se_norm_graph_info):
        """设置语义图信息"""
        # 语义图信息
        self.se_ct_norm_graph = se_norm_graph_info['se_correct_norm_graph'].to(self.device)
        self.se_ict_norm_graph = se_norm_graph_info['se_incorrect_norm_graph'].to(self.device)
        
        # 提取上三角和下三角索引
        def get_upper_lower(se_norm_graph):
            ind_row, ind_col = se_norm_graph._indices()
            values = se_norm_graph._values()
            mask_upper = (ind_row <= ind_col)
            ind_upper = torch.stack((ind_row[mask_upper], ind_col[mask_upper]), dim=0)
            value_upper = values[mask_upper]
            mask_lower = (ind_row > ind_col)
            ind_lower = torch.stack((ind_row[mask_lower], ind_col[mask_lower]), dim=0)
            value_lower = values[mask_lower]
            ct_ind = torch.cat((ind_upper, ind_lower), dim=1)
            ct_value = torch.cat((value_upper, value_lower), dim=0)
            return ind_upper, ind_lower, ct_ind, ct_value
        
        self.ct_ind_upper, self.ct_ind_lower, self.ct_ind, self.ct_value = get_upper_lower(self.se_ct_norm_graph)
        self.ict_ind_upper, self.ict_ind_lower, self.ict_ind, self.ict_value = get_upper_lower(self.se_ict_norm_graph)
        
    def graph_cl_learning(self, stu_abit_all, exer_diff_all, bs_stu_id=[], bs_exer_id=[]):
        """对比学习损失计算"""
        loss = 0
        selected_stus = [stu_abit_all[0][bs_stu_id], stu_abit_all[1][bs_stu_id]]
        selected_exers = [exer_diff_all[0][bs_exer_id], exer_diff_all[1][bs_exer_id]]
        
        for embed in [selected_stus, selected_exers]:
            embed0 = F.normalize(embed[0], p=2, dim=-1)
            embed1 = F.normalize(embed[1], p=2, dim=-1)
            ratings = torch.matmul(embed0, torch.transpose(embed1, 0, 1))
            
            ratings_diag = torch.diag(ratings)
            numerator = torch.exp(ratings_diag / self.cl_tau)
            denominator = torch.sum(torch.exp(ratings / self.cl_tau), dim=1)
            
            ssm_loss = -torch.mean(torch.log(numerator / denominator))
            loss = loss + ssm_loss
        return loss

    def graph_emb_compute(self, se_ct_adj, se_ict_adj, x_emb, y_emb, reduction='sum', dropout=False):
        """计算图嵌入"""
        all_embed = torch.cat((x_emb, y_emb), dim=0)
        emb_lists = [all_embed]
        agg_emb_ct, agg_emb_ict = all_embed, all_embed
        emb_ct_lists, emb_ict_list = [], []
        
        for _ in range(self.n_gnn_layer):
            if not dropout:
                # 融合正确和错误语义图的结果
                agg_emb_ct = torch.sparse.mm(se_ct_adj, emb_lists[-1])
                agg_emb_ict = torch.sparse.mm(se_ict_adj, emb_lists[-1])
                
                agg_emb = agg_emb_ct + agg_emb_ict
                emb_lists.append(agg_emb)
            else:
                # 正确和错误语义图单独处理
                agg_emb_ct = torch.sparse.mm(se_ct_adj, agg_emb_ct)
                agg_emb_ict = torch.sparse.mm(se_ict_adj, agg_emb_ict)
                
                emb_ct_lists.append(agg_emb_ct)
                emb_ict_list.append(agg_emb_ict)
        
        # 根据聚合方式处理最终嵌入
        if reduction == "mean":
            if not dropout:
                light_out = torch.mean(torch.stack(emb_lists, dim=1), dim=1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.mean(torch.stack(emb_ct_lists, dim=1), dim=1)
                light_out_ict = torch.mean(torch.stack(emb_ict_list, dim=1), dim=1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]
        elif reduction == "final":
            light_out = emb_lists[-1]
            stu_abit_all = [light_out[:self.n_user, :]]
            exer_diff_all = [light_out[self.n_user:, :]]
        elif reduction == "sum":
            if not dropout:
                light_out = torch.sum(torch.stack(emb_lists, dim=1), dim=1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.sum(torch.stack(emb_ct_lists, dim=1), dim=1)
                light_out_ict = torch.sum(torch.stack(emb_ict_list, dim=1), dim=1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]
        elif reduction == "concat":
            if not dropout:
                light_out = torch.cat(emb_lists, dim=-1)
                stu_abit_all, exer_diff_all = [light_out[:self.n_user, :]], [light_out[self.n_user:, :]]
            else:
                light_out_ct = torch.cat(emb_ct_lists, dim=-1)
                light_out_ict = torch.cat(emb_ict_list, dim=-1)
                stu_abit_all = [light_out_ct[:self.n_user, :], light_out_ict[:self.n_user, :]]
                exer_diff_all = [light_out_ct[self.n_user:, :], light_out_ict[self.n_user:, :]]
        
        return stu_abit_all, exer_diff_all

    def graph_representations(self, dropout=False, Q_mat=None, vgae_kl=False):
        """获取图表示"""
        def _get_stu_exer_to_cpt(stu_emb, exer_emb, cpt_emb):
            # 学生能力
            batch, dim = stu_emb.size()
            stu_emb = stu_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
            stu_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
            stu_state = (stu_emb * stu_cpt_emb).sum(dim=-1, keepdim=False)
            # 习题难度
            batch, dim = exer_emb.size()
            exer_emb = exer_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
            exer_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
            exer_diff = (exer_emb * exer_cpt_emb).sum(dim=-1, keepdim=False)
            return stu_state, exer_diff
        
        stu_emb_tmp, exer_emb_tmp, cpt_emb_tmp = self.stu_emb, self.exer_emb, self.cpt_emb
        stu_state, exer_diff = _get_stu_exer_to_cpt(stu_emb_tmp, exer_emb_tmp, cpt_emb_tmp)
        
        # 根据是否需要更新图结构
        if dropout:
            if hasattr(self, 'se_ct_norm_graph') and hasattr(self, 'se_ict_norm_graph'):
                se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
                stu_abit_all, exer_diff_all = self.graph_emb_compute(se_ct_adj, se_ict_adj, stu_state, exer_diff, reduction='mean', dropout=True)
                
                if vgae_kl:
                    # 图重构对比学习
                    se_ct_adj_new, se_ict_adj_new = self.vgae_generate(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_mix, exer_diff_mix = self.graph_emb_compute(se_ct_adj_new, se_ict_adj_new, stu_state, exer_diff, reduction='sum', dropout=False)
                    return stu_abit_all, exer_diff_all, stu_abit_mix, exer_diff_mix
                else:
                    # 对比学习视图
                    with torch.no_grad():
                        se_ct_adj_new, se_ict_adj_new = self.vgae_generate(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_all_new, exer_diff_all_new = self.graph_emb_compute(se_ct_adj_new, se_ict_adj_new, stu_state, exer_diff, reduction='sum', dropout=dropout)
                    return stu_abit_all_new, exer_diff_all_new
            else:
                # 如果没有设置语义图，返回基本表示
                return [stu_state], [exer_diff]
        else:
            if hasattr(self, 'se_ct_norm_graph') and hasattr(self, 'se_ict_norm_graph'):
                se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
                stu_abit_all, exer_diff_all = self.graph_emb_compute(se_ct_adj, se_ict_adj, stu_state, exer_diff)
                return stu_abit_all[0], exer_diff_all[0]
            else:
                # 如果没有设置语义图，返回基本表示
                return stu_state, exer_diff

    def vgae_encoder(self, stu_abit_all, exer_diff_all):
        """变分图自编码器编码器"""
        ct_node_emb = torch.concat([stu_abit_all[0], exer_diff_all[0]], axis=0)
        ict_node_emb = torch.concat([stu_abit_all[1], exer_diff_all[1]], axis=0)
        
        ct_mean, ct_std = ct_node_emb, self.ct_encoder_std(ct_node_emb)
        ict_mean, ict_std = ict_node_emb, self.ict_encoder_std(ict_node_emb)
        
        ct_gaussian_noise = torch.randn(ct_mean.shape).to(self.device)
        ict_gaussian_noise = torch.randn(ict_mean.shape).to(self.device)
        
        ct_ret = ct_gaussian_noise * torch.exp(ct_std) + ct_mean
        ict_ret = ict_gaussian_noise * torch.exp(ict_std) + ict_mean
        
        return [ct_ret, ct_mean, ct_std], [ict_ret, ict_mean, ict_std]

    def vgae_generate(self, stu_abit_all, exer_diff_all, Q_mat=None):
        """变分图自编码器生成器"""
        def graph_norm(se_graph):
            ind = se_graph._indices()
            row, col = ind[0, :], ind[1, :]
            rowsum = torch.sparse.sum(se_graph, dim=-1).to_dense()
            d_inv_sqrt = torch.reshape(torch.pow(rowsum, -0.5), [-1])
            d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
            row_inv_sqrt = d_inv_sqrt[row]
            col_inv_sqrt = d_inv_sqrt[col]
            values = torch.mul(se_graph._values(), row_inv_sqrt)
            values = torch.mul(values, col_inv_sqrt)
            return torch.sparse.FloatTensor(se_graph._indices(), values, se_graph.shape)
        
        ct_info, ict_info = self.vgae_encoder(stu_abit_all, exer_diff_all)
        ct_res_input = torch.cat((ct_info[0][self.ct_ind_upper[0]] - ct_info[0][self.ct_ind_upper[1]], 
                                 ct_info[0][self.ct_ind_lower[1]] - ct_info[0][self.ct_ind_lower[0]]), dim=0)
        ct_edge_pred = torch.sigmoid(self.ct_decoder(ct_res_input))
        
        ict_res_input = torch.cat((ict_info[0][self.ict_ind_upper[1]] - ct_info[0][self.ict_ind_upper[0]], 
                                  ct_info[0][self.ict_ind_lower[0]] - ct_info[0][self.ict_ind_lower[1]]), dim=0)
        ict_edge_pred = torch.sigmoid(self.ict_decoder(ict_res_input))
        
        val_ct_new = torch.squeeze(ct_edge_pred)
        val_ict_new = torch.squeeze(ict_edge_pred)
        
        se_ct_graph = torch.sparse.FloatTensor(self.ct_ind, val_ct_new, self.se_ct_norm_graph.shape)
        se_ict_graph = torch.sparse.FloatTensor(self.ict_ind, val_ict_new, self.se_ict_norm_graph.shape)
        se_ct_norm_graph = graph_norm(se_ct_graph)
        se_ict_norm_graph = graph_norm(se_ict_graph)
        
        return se_ct_norm_graph, se_ict_norm_graph

    def model_forward(self, batch_s_emb, batch_e_emb, batch_e_disc, e_Qmat):
        """模型前向传播核心逻辑"""
        batch_s_emb = torch.sigmoid(self.prednet_stu(batch_s_emb))
        batch_e_emb = torch.sigmoid(self.prednet_exer(batch_e_emb))
        
        batch_e_disc = torch.sigmoid(batch_e_disc)
        o = e_Qmat * (batch_s_emb - batch_e_emb) * batch_e_disc
        input_x = self.drop_1(torch.tanh(self.prednet_1(o)))
        input_x = self.drop_2(torch.tanh(self.prednet_2(input_x)))
        output = self.prednet_final(input_x).sigmoid()
        
        return output

    def forward(self, student_ids, exercise_ids, q_matrix=None):
        """
        标准前向传播接口
        
        Args:
            student_ids: 学生ID张量
            exercise_ids: 习题ID张量
            q_matrix: Q矩阵，描述习题-知识点关系
            
        Returns:
            预测概率
        """
        # 获取图表示
        stu_abit, exer_diff = self.graph_representations()
        
        # 获取批次数据的嵌入
        batch_s_emb = stu_abit[student_ids]
        batch_e_emb = exer_diff[exercise_ids]
        batch_e_disc = self.exer_disc[exercise_ids]
        
        # 如果没有提供Q矩阵，则使用全1矩阵
        if q_matrix is None:
            e_Qmat = torch.ones((len(exercise_ids), self.n_cpt)).to(self.device)
        else:
            e_Qmat = q_matrix[exercise_ids]
        
        # 前向传播
        output = self.model_forward(batch_s_emb, batch_e_emb, batch_e_disc, e_Qmat)
        
        return output.flatten()

    def loss(self, pred, label, student_ids=None, exercise_ids=None, q_matrix=None, mode='standard'):
        """
        计算损失
        
        Args:
            pred: 预测概率
            label: 真实标签
            student_ids: 学生ID（对比学习需要）
            exercise_ids: 习题ID（对比学习需要）
            q_matrix: Q矩阵（KL损失需要）
            mode: 损失模式 ('standard', 'cl', 'kl')
            
        Returns:
            损失值
        """
        # 标准二元交叉熵损失
        bce_loss = F.binary_cross_entropy(pred, label)
        
        # 如果仅使用标准损失
        if mode == 'standard' or student_ids is None or exercise_ids is None:
            return bce_loss
        
        # 对比学习损失
        if mode == 'cl':
            cl_loss = 0
            stu_ct_abit_all, exer_ct_diff_all = [], []
            stu_ict_abit_all, exer_ict_diff_all = [], []
            
            for _ in range(2):  # 生成两个视图
                stu_abit_all_new, exer_diff_all_new = self.graph_representations(Q_mat=q_matrix, dropout=True)
                stu_ct_abit_all.append(stu_abit_all_new[0])
                exer_ct_diff_all.append(exer_diff_all_new[0])
                stu_ict_abit_all.append(stu_abit_all_new[1])
                exer_ict_diff_all.append(exer_diff_all_new[1])
            
            # 正确和错误答案的对比学习
            positive_indices = (label == 1)
            negative_indices = (label == 0)
            
            if torch.sum(positive_indices) > 0:
                ct_cl_loss = self.graph_cl_learning(
                    stu_ct_abit_all, 
                    exer_ct_diff_all, 
                    student_ids[positive_indices], 
                    exercise_ids[positive_indices]
                )
                cl_loss += ct_cl_loss * torch.sum(positive_indices) / len(student_ids)
            
            if torch.sum(negative_indices) > 0:
                ict_cl_loss = self.graph_cl_learning(
                    stu_ict_abit_all, 
                    exer_ict_diff_all, 
                    student_ids[negative_indices], 
                    exercise_ids[negative_indices]
                )
                cl_loss += ict_cl_loss * torch.sum(negative_indices) / len(student_ids)
            
            return bce_loss + cl_loss * self.cl_weight
        
        # KL散度损失
        if mode == 'kl':
            stu_abit_all, exer_diff_all, stu_abit_mix, exer_diff_mix = self.graph_representations(
                dropout=True, 
                Q_mat=q_matrix, 
                vgae_kl=True
            )
            ct_info, ict_info = self.vgae_encoder(stu_abit_all, exer_diff_all)
            
            # 计算KL散度
            ct_kl_divergence = -0.5 * (1 + 2 * torch.log(ct_info[2]) - ct_info[1]**2 - ct_info[2]**2).sum(dim=1)
            ict_kl_divergence = -0.5 * (1 + 2 * torch.log(ict_info[2]) - ict_info[1]**2 - ict_info[2]**2).sum(dim=1)
            
            positive_indices = (label == 1)
            negative_indices = (label == 0)
            
            kl_divergence = 0
            if torch.sum(positive_indices) > 0:
                kl_divergence += ct_kl_divergence.mean() * torch.sum(positive_indices) / len(student_ids)
            
            if torch.sum(negative_indices) > 0:
                kl_divergence += ict_kl_divergence.mean() * torch.sum(negative_indices) / len(student_ids)
            
            # 重构损失
            batch_s_emb = stu_abit_mix[0][student_ids]
            batch_e_emb = exer_diff_mix[0][exercise_ids]
            batch_e_disc = self.exer_disc[exercise_ids]
            
            if q_matrix is None:
                e_Qmat = torch.ones((len(exercise_ids), self.n_cpt)).to(self.device)
            else:
                e_Qmat = q_matrix[exercise_ids]
            
            y_pd = self.model_forward(batch_s_emb, batch_e_emb, batch_e_disc, e_Qmat)
            res_bce_loss = F.binary_cross_entropy(y_pd.flatten(), label)
            
            return res_bce_loss + kl_divergence * self.beta
        
        return bce_loss