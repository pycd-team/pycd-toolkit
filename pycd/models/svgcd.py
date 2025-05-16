import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from pycd.models.base import BaseCDModel

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class PosLinear(nn.Linear):
    """Linear layer with positive weight constraint"""
    def forward(self, x):
        # Apply weight constraint: weights must be positive
        weight = F.softplus(self.weight)
        return F.linear(x, weight, self.bias)
    
class BaseCDModel(nn.Module):
    """Base class for Cognitive Diagnosis models"""
    def __init__(self):
        super().__init__()

class SVGCD(BaseCDModel):
    """
    Self-Verifying Graph-Based Cognitive Diagnosis model
    """
    def __init__(self, num_concepts, num_exercises, num_students, device="cuda", **kwargs):
        super().__init__()
        self.device = device
        self.n_user = num_students
        self.n_exer = num_exercises
        self.n_cpt = num_concepts
        
        # Model configuration
        self.emb_dim = kwargs.get('emb_dim', 128)
        self.dnn_units = kwargs.get('dnn_units', [256, 128])
        self.dropout_rate = kwargs.get('dropout_rate', 0.5)
        self.n_gnn_layer = kwargs.get('n_gnn_layer', 2)
        self.reg_weight = kwargs.get('reg_weight', 1e-5)
        self.dp_type = kwargs.get('dp_type', 'vgae')
        self.cl_tau = kwargs.get('cl_tau', 0.7)
        self.cl_weight = kwargs.get('cl_weight', 0.5)
        self.beta = kwargs.get('beta', 0.4)
        
        # Initialize embeddings
        self.stu_emb = nn.Parameter(torch.empty(self.n_user, self.emb_dim))
        self.exer_emb = nn.Parameter(torch.empty(self.n_exer, self.emb_dim))
        self.cpt_emb = nn.Parameter(torch.empty(self.n_cpt, self.emb_dim))
        self.exer_disc = nn.Parameter(torch.empty(self.n_exer, 1))
        nn.init.xavier_uniform_(self.stu_emb)
        nn.init.xavier_uniform_(self.exer_emb)
        nn.init.xavier_uniform_(self.cpt_emb)
        nn.init.xavier_uniform_(self.exer_disc)
        
        # Cognitive Diagnosis Layer
        self.prednet_stu = PosLinear(self.n_cpt, self.n_cpt)
        self.prednet_exer = PosLinear(self.n_cpt, self.n_cpt)
        self.prednet_1 = PosLinear(self.n_cpt, self.dnn_units[0])
        self.drop_1 = nn.Dropout(p=self.dropout_rate)
        self.prednet_2 = PosLinear(self.dnn_units[0], self.dnn_units[1])
        self.drop_2 = nn.Dropout(p=self.dropout_rate)
        self.prednet_final = PosLinear(self.dnn_units[1], 1)
        
        # Share callbacks dict for training state
        self.share_callback_dict = {}
        
        # Placeholder for graphs - will be initialized during prepare_graph
        self.se_ct_norm_graph = None
        self.se_ict_norm_graph = None
        self.ct_ind = None
        self.ct_ind_upper = None
        self.ct_ind_lower = None
        self.ct_value = None
        self.ict_ind = None
        self.ict_ind_upper = None
        self.ict_ind_lower = None
        self.ict_value = None
        
        # VGAE components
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
        
        # Apply weight initialization
        self.ct_encoder_std.apply(init_weights)
        self.ict_encoder_std.apply(init_weights)
        self.ct_decoder.apply(init_weights)
        self.ict_decoder.apply(init_weights)

    def prepare_graph(self, q_matrix):
        """
        Prepare the semantic graphs based on q_matrix and interaction data
        
        Args:
            q_matrix: Question-concept matrix (numpy array or torch tensor)
        """
        if isinstance(q_matrix, np.ndarray):
            q_matrix = torch.FloatTensor(q_matrix).to(self.device)
        
        # Generate exercise-exercise similarity matrix
        se_mat = torch.mm(q_matrix, q_matrix.t())
        
        # Create correct and incorrect matrices (placeholder - these should be filled with actual data)
        # In a real implementation, we would compute these from training data
        se_correct_mat = se_mat.clone()
        se_incorrect_mat = se_mat.clone()
        
        # Convert to sparse format and normalize
        def normalize_graph(graph):
            """Convert a dense adjacency matrix to normalized sparse format"""
            # Convert to sparse
            indices = torch.nonzero(graph).t()
            values = graph[indices[0], indices[1]]
            sparse_graph = torch.sparse.FloatTensor(indices, values, graph.size())
            
            # Normalize
            row_sum = torch.sparse.sum(sparse_graph, dim=1).to_dense()
            d_inv_sqrt = torch.pow(row_sum, -0.5)
            d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
            d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
            
            # D^(-1/2) A D^(-1/2)
            indices = sparse_graph._indices()
            values = sparse_graph._values()
            i, j = indices[0], indices[1]
            normalized_values = values * d_inv_sqrt[i] * d_inv_sqrt[j]
            
            return torch.sparse.FloatTensor(indices, normalized_values, sparse_graph.size())
        
        # Add self-loops and normalize
        se_ct_norm_graph = normalize_graph(se_correct_mat + torch.eye(se_correct_mat.size(0)).to(self.device))
        se_ict_norm_graph = normalize_graph(se_incorrect_mat + torch.eye(se_incorrect_mat.size(0)).to(self.device))
        
        self.se_ct_norm_graph = se_ct_norm_graph
        self.se_ict_norm_graph = se_ict_norm_graph
        
        # Prepare indices for upper/lower triangular parts
        def get_upper_lower(se_norm_graph):
            ind_row, ind_col = se_norm_graph._indices()
            values = se_norm_graph._values()
            mask_upper = (ind_row <= ind_col)
            ind_upper = torch.stack((ind_row[mask_upper], ind_col[mask_upper]), dim=0)
            valuer_upper = values[mask_upper]
            mask_lower = (ind_row > ind_col)
            ind_lower = torch.stack((ind_row[mask_lower], ind_col[mask_lower]), dim=0)
            valuer_lower = values[mask_lower]
            ct_ind = torch.cat((ind_upper, ind_lower), dim=1)
            ct_value = torch.cat((valuer_upper, valuer_lower), dim=0)
            return ind_upper, ind_lower, ct_ind, ct_value
        
        self.ct_ind_upper, self.ct_ind_lower, self.ct_ind, self.ct_value = get_upper_lower(self.se_ct_norm_graph)
        self.ict_ind_upper, self.ict_ind_lower, self.ict_ind, self.ict_value = get_upper_lower(self.se_ict_norm_graph)

    def get_stu_emb(self, stu_id):
        """Get student embeddings by ID"""
        return self.stu_emb[stu_id]

    def get_exer_emb(self, exer_id):
        """Get exercise embeddings by ID"""
        return self.exer_emb[exer_id]

    def get_cpt_emb(self):
        """Get concept embeddings"""
        return self.cpt_emb
    
    def _get_stu_exer_to_cpt(self, stu_emb, exer_emb, cpt_emb):
        """Compute student ability and exercise difficulty in concept space"""
        # Student ability
        batch, dim = stu_emb.size()
        stu_emb = stu_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        stu_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
        stu_state = (stu_emb * stu_cpt_emb).sum(dim=-1, keepdim=False)
        
        # Exercise difficulty
        batch, dim = exer_emb.size()
        exer_emb = exer_emb.view(batch, 1, dim).repeat(1, self.n_cpt, 1)
        exer_cpt_emb = cpt_emb.repeat(batch, 1).view(batch, self.n_cpt, -1)
        exer_diff = (exer_emb * exer_cpt_emb).sum(dim=-1, keepdim=False)
        
        return stu_state, exer_diff

    def graph_emb_compute(self, se_ct_adj, se_ict_adj, x_emb, y_emb, reduction='sum', dropout=False):
        """Compute embeddings through graph neural network layers"""
        all_embed = torch.cat((x_emb, y_emb), dim=0)
        emb_lists = [all_embed]
        agg_emb_ct, agg_emb_ict = all_embed, all_embed
        emb_ct_lists, emb_ict_list = [], []
        
        for _ in range(self.n_gnn_layer):
            if not dropout:
                # Fusion results from Semantic-correct GNN and Semantic-wrong GNN
                agg_emb_ct = torch.sparse.mm(se_ct_adj, emb_lists[-1])
                agg_emb_ict = torch.sparse.mm(se_ict_adj, emb_lists[-1])
                
                agg_emb = agg_emb_ct + agg_emb_ict
                emb_lists.append(agg_emb)
            else:
                # Semantic-correct GNN and Semantic-wrong GNN
                agg_emb_ct = torch.sparse.mm(se_ct_adj, agg_emb_ct)
                agg_emb_ict = torch.sparse.mm(se_ict_adj, agg_emb_ict)
                
                emb_ct_lists.append(agg_emb_ct)
                emb_ict_list.append(agg_emb_ict)
        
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
        """Get student and exercise representations through graph neural networks"""
        stu_emb_tmp, exer_emb_tmp, cpt_emb_tmp = self.stu_emb, self.exer_emb, self.cpt_emb
        stu_state, exer_diff = self._get_stu_exer_to_cpt(stu_emb_tmp, exer_emb_tmp, cpt_emb_tmp)
        
        # Whether update GNN Graph Structure
        if dropout:
            if self.dp_type == 'vgae':
                se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
                stu_abit_all, exer_diff_all = self.graph_emb_compute(
                    se_ct_adj, se_ict_adj, stu_state, exer_diff, reduction='mean', dropout=True
                )
                
                if vgae_kl:
                    # Graph Reconstructive-Contrastive Learning
                    se_ct_adj_new, se_ict_adj_new = self.vgae_genetare(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_mix, exer_diff_mix = self.graph_emb_compute(
                        se_ct_adj_new, se_ict_adj_new, stu_state, exer_diff, reduction='sum', dropout=False
                    )
                    return stu_abit_all, exer_diff_all, stu_abit_mix, exer_diff_mix
                else:
                    # Contrastive Learning View
                    with torch.no_grad():
                        se_ct_adj_new, se_ict_adj_new = self.vgae_genetare(stu_abit_all, exer_diff_all, Q_mat=Q_mat)
                    stu_abit_all_new, exer_diff_all_new = self.graph_emb_compute(
                        se_ct_adj_new, se_ict_adj_new, stu_state, exer_diff, reduction='sum', dropout=dropout
                    )
                    return stu_abit_all_new, exer_diff_all_new
        else:
            se_ct_adj, se_ict_adj = self.se_ct_norm_graph, self.se_ict_norm_graph
            stu_abit_all, exer_diff_all = self.graph_emb_compute(se_ct_adj, se_ict_adj, stu_state, exer_diff)
            return stu_abit_all[0], exer_diff_all[0]

    def vgae_encoder(self, stu_abit_all, exer_diff_all):
        """VGAE encoder for graph reconstruction"""
        ct_node_emb = torch.cat([stu_abit_all[0], exer_diff_all[0]], dim=0)
        ict_node_emb = torch.cat([stu_abit_all[1], exer_diff_all[1]], dim=0)
        
        ct_mean, ct_std = ct_node_emb, self.ct_encoder_std(ct_node_emb)
        ict_mean, ict_std = ict_node_emb, self.ict_encoder_std(ict_node_emb)
        
        ct_gaussian_noise = torch.randn(ct_mean.shape).to(self.device)
        ict_gaussian_noise = torch.randn(ict_mean.shape).to(self.device)
        
        ct_ret = ct_gaussian_noise * torch.exp(ct_std) + ct_mean
        ict_ret = ict_gaussian_noise * torch.exp(ict_std) + ict_mean
        
        return [ct_ret, ct_mean, ct_std], [ict_ret, ict_mean, ict_std]

    def vgae_genetare(self, stu_abit_all, exer_diff_all, Q_mat=None):
        """Generate new graph structure using VGAE"""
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
        
        ct_res_input = torch.cat((
            ct_info[0][self.ct_ind_upper[0]] - ct_info[0][self.ct_ind_upper[1]],
            ct_info[0][self.ct_ind_lower[1]] - ct_info[0][self.ct_ind_lower[0]]
        ), dim=0)
        ct_edge_pred = torch.sigmoid(self.ct_decoder(ct_res_input))
        
        ict_res_input = torch.cat((
            ict_info[0][self.ict_ind_upper[1]] - ct_info[0][self.ict_ind_upper[0]],
            ct_info[0][self.ict_ind_lower[0]] - ct_info[0][self.ict_ind_lower[1]]
        ), dim=0)
        ict_edge_pred = torch.sigmoid(self.ict_decoder(ict_res_input))
        
        val_ct_new = torch.squeeze(ct_edge_pred)
        val_ict_new = torch.squeeze(ict_edge_pred)
        
        se_ct_graph = torch.sparse.FloatTensor(self.ct_ind, val_ct_new, self.se_ct_norm_graph.shape)
        se_ict_graph = torch.sparse.FloatTensor(self.ict_ind, val_ict_new, self.se_ict_norm_graph.shape)
        
        se_ct_norm_graph = graph_norm(se_ct_graph)
        se_ict_norm_graph = graph_norm(se_ict_graph)
        
        return se_ct_norm_graph, se_ict_norm_graph

    def graph_cl_learning(self, stu_abit_all, exer_diff_all, bs_stu_id=None, bs_exer_id=None):
        """Contrastive learning for graph embeddings"""
        loss = 0
        
        if bs_stu_id is None or bs_stu_id == []:
            bs_stu_id = torch.arange(self.n_user).to(self.device)
        if bs_exer_id is None or bs_exer_id == []:
            bs_exer_id = torch.arange(self.n_exer).to(self.device)
        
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

    def forward_process(self, stu_emb, exer_emb, exer_disc, q_mat):
        """Forward process for prediction"""
        batch_s_emb = torch.sigmoid(self.prednet_stu(stu_emb))
        batch_e_emb = torch.sigmoid(self.prednet_exer(exer_emb))
        
        batch_e_disc = torch.sigmoid(exer_disc)
        o = q_mat * (batch_s_emb - batch_e_emb) * batch_e_disc
        
        input_x = self.drop_1(torch.tanh(self.prednet_1(o)))
        input_x = self.drop_2(torch.tanh(self.prednet_2(input_x)))
        output = torch.sigmoid(self.prednet_final(input_x))
        
        return output

    def forward(self, student_ids, exercise_ids, correct=None, **kwargs):
        """
        Forward pass for prediction
        
        Args:
            student_ids: Tensor of student IDs
            exercise_ids: Tensor of exercise IDs
            correct: Ground truth labels (optional)
            
        Returns:
            Tensor of prediction probabilities
        """
        # Check if graph is prepared
        if self.se_ct_norm_graph is None or self.se_ict_norm_graph is None:
            raise ValueError("Graph not prepared. Call prepare_graph() first.")
        
        # Get Q matrix for exercises
        q_matrix = kwargs.get('q_matrix', None)
        if q_matrix is None:
            raise ValueError("Q matrix is required for SVGCD model")
        
        # Get embeddings from graph representations
        stu_abit, exer_diff = self.graph_representations()
        
        # Get embeddings for batch
        batch_s_emb = stu_abit[student_ids]
        batch_e_emb = exer_diff[exercise_ids]
        batch_e_disc = self.exer_disc[exercise_ids]
        batch_q_mat = q_matrix[exercise_ids]
        
        # Forward process
        pred = self.forward_process(batch_s_emb, batch_e_emb, batch_e_disc, batch_q_mat)
        
        return pred.squeeze()

    def cal_loss(self, student_ids, exercise_ids, correct, q_matrix=None):
        """Calculate standard BCE loss"""
        pred = self.forward(student_ids, exercise_ids, correct, q_matrix=q_matrix)
        loss = F.binary_cross_entropy(pred, correct.float())
        return loss

    def cal_loss_cl(self, student_ids, exercise_ids, correct, q_matrix=None):
        """Calculate contrastive learning loss"""
        # Get two contrastive views
        stu_ct_abit_all, exer_ct_diff_all = [], []
        stu_ict_abit_all, exer_ict_diff_all = [], []
        
        for _ in range(2):
            stu_abit_all_new, exer_diff_all_new = self.graph_representations(Q_mat=q_matrix, dropout=True)
            stu_ct_abit_all.append(stu_abit_all_new[0])
            exer_ct_diff_all.append(exer_diff_all_new[0])
            stu_ict_abit_all.append(stu_abit_all_new[1])
            exer_ict_diff_all.append(exer_diff_all_new[1])
        
        # Calculate contrastive loss for correct and incorrect cases
        correct_indices = torch.nonzero(correct == 1).squeeze()
        incorrect_indices = torch.nonzero(correct == 0).squeeze()
        
        # Handle empty tensors or single element tensors
        if correct_indices.dim() == 0 and len(correct_indices) > 0:
            correct_indices = correct_indices.unsqueeze(0)
        if incorrect_indices.dim() == 0 and len(incorrect_indices) > 0:
            incorrect_indices = incorrect_indices.unsqueeze(0)
        
        # Calculate CL loss
        ct_cl_loss = 0
        ict_cl_loss = 0
        
        if len(correct_indices) > 0:
            ct_stu_ids = student_ids[correct_indices]
            ct_exer_ids = exercise_ids[correct_indices]
            ct_cl_loss = self.graph_cl_learning(stu_ct_abit_all, exer_ct_diff_all, ct_stu_ids, ct_exer_ids)
        
        if len(incorrect_indices) > 0:
            ict_stu_ids = student_ids[incorrect_indices]
            ict_exer_ids = exercise_ids[incorrect_indices]
            ict_cl_loss = self.graph_cl_learning(stu_ict_abit_all, exer_ict_diff_all, ict_stu_ids, ict_exer_ids)
        
        # Weight CL loss by proportion of correct/incorrect samples
        num_correct = len(correct_indices)
        num_incorrect = len(incorrect_indices)
        total_samples = len(student_ids)
        
        if total_samples > 0:
            cl_loss = (
                (ct_cl_loss * num_correct / total_samples if num_correct > 0 else 0) +
                (ict_cl_loss * num_incorrect / total_samples if num_incorrect > 0 else 0)
            ) * self.cl_weight
        else:
            cl_loss = torch.tensor(0.0).to(self.device)
        
        return cl_loss

    def cal_loss_kl(self, student_ids, exercise_ids, correct, q_matrix=None):
        """Calculate KL divergence loss for VGAE"""
        # Get embeddings with VGAE
        stu_abit_all, exer_diff_all, stu_abit_mix, exer_diff_mix = self.graph_representations(dropout=True, vgae_kl=True)
        ct_info, ict_info = self.vgae_encoder(stu_abit_all, exer_diff_all)
        
        # KL-divergence loss
        ct_kl_divergence = -0.5 * (1 + 2 * torch.log(ct_info[2]) - ct_info[1]**2 - ct_info[2]**2).sum(dim=1)
        ict_kl_divergence = -0.5 * (1 + 2 * torch.log(ict_info[2]) - ict_info[1]**2 - ict_info[2]**2).sum(dim=1)
        
        # Weight by proportion of correct/incorrect samples
        correct_mask = correct == 1
        incorrect_mask = correct == 0
        num_correct = correct_mask.sum().item()
        num_incorrect = incorrect_mask.sum().item()
        total_samples = len(correct)
        
        kl_divergence = 0
        if total_samples > 0:
            kl_divergence = (
                (ct_kl_divergence.mean() * num_correct / total_samples if num_correct > 0 else 0) +
                (ict_kl_divergence.mean() * num_incorrect / total_samples if num_incorrect > 0 else 0)
            ) * self.beta
        else:
            kl_divergence = torch.tensor(0.0).to(self.device)
        
        # Reconstruction loss (BCE)
        batch_s_emb = stu_abit_mix[0][student_ids]
        batch_e_emb = exer_diff_mix[0][exercise_ids]
        batch_e_disc = self.exer_disc[exercise_ids]
        batch_q_mat = q_matrix[exercise_ids]
        
        pred = self.forward_process(batch_s_emb, batch_e_emb, batch_e_disc, batch_q_mat)
        res_bce_loss = F.binary_cross_entropy(pred.squeeze(), correct.float(), reduction='none')
        
        # Combine losses
        loss = (res_bce_loss + kl_divergence).mean()
        
        return loss

    def train_batch(self, batch_data, **kwargs):
        """
        Train model with a batch of data
        
        Args:
            batch_data: Dictionary containing batch data with keys:
                - student_ids: Tensor of student ids
                - exercise_ids: Tensor of exercise ids
                - correct: Tensor of correct/incorrect labels
                - q_matrix: Q-matrix for exercises
                
        Returns:
            Dictionary of losses
        """
        student_ids = batch_data['student_ids']
        exercise_ids = batch_data['exercise_ids']
        correct = batch_data['correct']
        q_matrix = batch_data.get('q_matrix', None)
        
        # Reset gradients
        if hasattr(self, 'optimizer'):
            self.optimizer.zero_grad()
        
        # Calculate contrastive learning loss
        loss_cl = self.cal_loss_cl(student_ids, exercise_ids, correct, q_matrix=q_matrix)
        loss_cl.backward()
        if hasattr(self, 'optimizer'):
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        # Calculate VGAE KL loss
        loss_vgae = self.cal_loss_kl(student_ids, exercise_ids, correct, q_matrix=q_matrix)
        loss_vgae.backward()
        if hasattr(self, 'optimizer'):
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        # Calculate main BCE loss
        loss_main = self.cal_loss(student_ids, exercise_ids, correct, q_matrix=q_matrix)
        loss_main.backward()
        if hasattr(self, 'optimizer'):
            self.optimizer.step()
        
        # Return losses
        return {
            'loss': loss_main.item() + loss_cl.item() + loss_vgae.item(),
            'bce_loss': loss_main.item(),
            'cl_loss': loss_cl.item(),
            'kl_loss': loss_vgae.item()
        }

    def predict(self, student_ids, exercise_ids, **kwargs):
        """
        Make predictions for student-exercise pairs
        
        Args:
            student_ids: Tensor of student ids
            exercise_ids: Tensor of exercise ids
            
        Returns:
            Tensor of prediction probabilities
        """
        q_matrix = kwargs.get('q_matrix', None)
        if q_matrix is None:
            raise ValueError("Q matrix is required for SVGCD model")
        
        self.eval()
        with torch.no_grad():
            return self.forward(student_ids, exercise_ids, q_matrix=q_matrix)
    
    def get_stu_status(self):
        """
        Get student knowledge status
        
        Returns:
            Tensor of student knowledge status on concepts
        """
        self.eval()
        with torch.no_grad():
            stu_abit, _ = self.graph_representations()
            return torch.sigmoid(self.prednet_stu(stu_abit))
            
    def load_pretrained(self, path):
        """
        Load pretrained model
        
        Args:
            path: Path to pretrained model
        """
        self.load_state_dict(torch.load(path, map_location=self.device))
        self.eval()