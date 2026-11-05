import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import math
from .base import BaseCDModel


def t_to_1(tensor, num_classes):
    """Convert tensor to one-hot encoding"""
    return torch.nn.functional.one_hot(tensor, num_classes=num_classes).float()


class KLayer(torch.nn.Module):
    """Kolmogorov-Arnold Network Layer"""
    def __init__(
            self,
            in_features: int,
            out_features: int,
            grid_size: int = 5,
            spline_order: int = 3,
            scale_noise: float = 0.1,
            scale_base: float = 1.0,
            scale_spline: float = 1.0,
            enable_standalone_scale_spline: bool = True,
            base_activation=torch.nn.SiLU,
            grid_eps: float = 0.02,
            grid_range: list = [-1, 1],
    ):
        super(KLayer, self).__init__()
        self.input_dim = in_features
        self.output_dim = out_features
        self.grid_segments = grid_size
        self.spline_degree = spline_order
        self.noise_scale_factor = scale_noise
        self.base_weight_scale = scale_base
        self.spline_weight_scale = scale_spline
        self.use_separate_spline_scaler = enable_standalone_scale_spline
        self.base_fn = base_activation()
        self.grid_point_epsilon = grid_eps

        # Initialize grid
        grid_step = (grid_range[1] - grid_range[0]) / self.grid_segments
        knot_vector = (
                torch.arange(-self.spline_degree, self.grid_segments + self.spline_degree + 1) * grid_step
                + grid_range[0]
        )
        expanded_grid = knot_vector.expand(self.input_dim, -1).contiguous()
        self.register_buffer("grid_knots", expanded_grid)

        # Initialize learnable parameters
        self.base_weight_param = torch.nn.Parameter(torch.empty(self.output_dim, self.input_dim))
        self.spline_weight_param = torch.nn.Parameter(
            torch.empty(self.output_dim, self.input_dim, self.grid_segments + self.spline_degree)
        )
        if self.use_separate_spline_scaler:
            self.spline_scaler_param = torch.nn.Parameter(
                torch.empty(self.output_dim, self.input_dim)
            )

        self.initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (x.dim() == 2 and x.size(1) == self.input_dim):
            raise ValueError(
                f"Input tensor must have shape (batch_size, {self.input_dim}), "
                f"but got {x.shape}"
            )

        # Base component computation
        activated_base = self.base_fn(x)
        base_component = F.linear(activated_base, self.base_weight_param)

        # Spline component computation
        b_spline_values = self._calculate_b_spline_basis(x)
        flattened_spline_basis = b_spline_values.view(x.size(0), -1)

        effective_spline_coeffs = self._get_effective_spline_weights  # 访问属性，不是方法调用
        flattened_spline_coeffs = effective_spline_coeffs.view(self.output_dim, -1)

        spline_component = F.linear(flattened_spline_basis, flattened_spline_coeffs)

        return base_component + spline_component

    def _calculate_b_spline_basis(self, x: torch.Tensor) -> torch.Tensor:
        """Computes B-spline basis functions"""
        if not (x.dim() == 2 and x.size(1) == self.input_dim):
            raise ValueError(
                f"Input for B-spline basis calculation must have shape (batch_size, {self.input_dim}), "
                f"but got {x.shape}"
            )

        x_reshaped = x.unsqueeze(-1)

        basis_functions = (
                (x_reshaped >= self.grid_knots[:, :-1]) & (x_reshaped < self.grid_knots[:, 1:])
        ).to(x.dtype)

        # Cox-de Boor recursion formula
        for k_order in range(1, self.spline_degree + 1):
            numerator1 = x_reshaped - self.grid_knots[:, : -(k_order + 1)]
            denominator1 = self.grid_knots[:, k_order:-1] - self.grid_knots[:, : -(k_order + 1)]
            term1 = (numerator1 / (denominator1 + 1e-8)) * basis_functions[:, :, :-1]

            numerator2 = self.grid_knots[:, k_order + 1:] - x_reshaped
            denominator2 = self.grid_knots[:, k_order + 1:] - self.grid_knots[:, 1:(-k_order)]
            term2 = (numerator2 / (denominator2 + 1e-8)) * basis_functions[:, :, 1:]

            basis_functions = term1 + term2

        return basis_functions.contiguous()

    @property
    def _get_effective_spline_weights(self) -> torch.Tensor:
        """Returns spline_weight_param, potentially scaled by spline_scaler_param"""
        if self.use_separate_spline_scaler:
            return self.spline_weight_param * self.spline_scaler_param.unsqueeze(-1)
        return self.spline_weight_param

    def initialize_weights(self):
        """Initializes learnable parameters"""
        torch.nn.init.kaiming_uniform_(self.base_weight_param, a=math.sqrt(5) * self.base_weight_scale)

        with torch.no_grad():
            noise_dimensions = (self.grid_segments + 1, self.input_dim, self.output_dim)
            random_noise_values = (
                    (torch.rand(noise_dimensions, device=self.base_weight_param.device) - 0.5)
                    * self.noise_scale_factor / self.grid_segments
            )

            core_grid_indices = slice(self.spline_degree, self.spline_degree + self.grid_segments + 1)
            init_grid_subset = self.grid_knots[:, core_grid_indices].T.contiguous()

            coeff_init_scale = self.spline_weight_scale
            if self.use_separate_spline_scaler:
                coeff_init_scale = 1.0

            initial_spline_coeffs = self._calculate_coeffs_from_curve(
                init_grid_subset, random_noise_values
            )
            self.spline_weight_param.data.copy_(coeff_init_scale * initial_spline_coeffs)

            if self.use_separate_spline_scaler:
                torch.nn.init.kaiming_uniform_(
                    self.spline_scaler_param, a=math.sqrt(5) * self.spline_weight_scale
                )

    def _calculate_coeffs_from_curve(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Computes spline coefficients that interpolate given (x, y) points"""
        if not (x.dim() == 2 and x.size(1) == self.input_dim):
            raise ValueError(f"Input x for curve2coeff must have shape (batch_size, {self.input_dim})")
        if not (y.size() == (x.size(0), self.input_dim, self.output_dim)):
            raise ValueError(
                f"Input y for curve2coeff must have shape (batch_size, {self.input_dim}, {self.output_dim})")

        basis_matrix_A = self._calculate_b_spline_basis(x).transpose(0, 1)
        target_matrix_B = y.transpose(0, 1)

        try:
            solved_coefficients = torch.linalg.lstsq(basis_matrix_A, target_matrix_B).solution
        except torch.linalg.LinAlgError as e:
            raise RuntimeError(f"torch.linalg.lstsq failed: {e}")

        final_coefficients = solved_coefficients.permute(2, 0, 1)
        return final_coefficients.contiguous()


class QKAN(torch.nn.Module):
    """Quantum-inspired Kolmogorov-Arnold Network"""
    def __init__(
            self,
            layer_dims: list,
            grid_size: int = 5,
            spline_order: int = 3,
            scale_noise: float = 0.1,
            scale_base: float = 1.0,
            scale_spline: float = 1.0,
            base_activation=torch.nn.SiLU,
            grid_eps: float = 0.02,
            grid_range: list = [-1, 1],
    ):
        super(QKAN, self).__init__()

        self.network_layers = torch.nn.ModuleList()
        for idx in range(len(layer_dims) - 1):
            current_in_features = layer_dims[idx]
            current_out_features = layer_dims[idx + 1]
            self.network_layers.append(
                KLayer(
                    in_features=current_in_features,
                    out_features=current_out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grids_dynamically: bool = False) -> torch.Tensor:
        processed_x = x
        for active_layer in self.network_layers:
            if update_grids_dynamically:
                active_layer.update_grid_from_data(processed_x)
            processed_x = active_layer(processed_x)
        return processed_x


class KAN2CDNet(nn.Module):
    """KAN-based Cognitive Diagnosis Network"""
    def __init__(self, knowledge_n, exer_n, student_n, **kan_kwargs):
        super(KAN2CDNet, self).__init__()

        self.stu_num = student_n
        self.know_num = knowledge_n
        self.exer_num = exer_n
        self.embed_dim = knowledge_n

        # Exercise KAN embeddings (5 parallel KAN layers)
        e_size = [self.exer_num, self.embed_dim, 1]
        self.kan_embed_e1 = QKAN(e_size, **kan_kwargs)
        self.kan_embed_e2 = QKAN(e_size, **kan_kwargs)
        self.kan_embed_e3 = QKAN(e_size, **kan_kwargs)
        self.kan_embed_e4 = QKAN(e_size, **kan_kwargs)
        self.kan_embed_e5 = QKAN(e_size, **kan_kwargs)

        # Knowledge KAN embeddings (5 parallel KAN layers)
        k_size = [self.know_num, self.embed_dim, 1]
        self.kan_embed_k1 = QKAN(k_size, **kan_kwargs)
        self.kan_embed_k2 = QKAN(k_size, **kan_kwargs)
        self.kan_embed_k3 = QKAN(k_size, **kan_kwargs)
        self.kan_embed_k4 = QKAN(k_size, **kan_kwargs)
        self.kan_embed_k5 = QKAN(k_size, **kan_kwargs)

        # Student KAN embeddings (5 parallel KAN layers)
        s_size = [self.stu_num, self.embed_dim, 1]
        self.kan_embed_s1 = QKAN(s_size, **kan_kwargs)
        self.kan_embed_s2 = QKAN(s_size, **kan_kwargs)
        self.kan_embed_s3 = QKAN(s_size, **kan_kwargs)
        self.kan_embed_s4 = QKAN(s_size, **kan_kwargs)
        self.kan_embed_s5 = QKAN(s_size, **kan_kwargs)

        # Fusion KAN layer
        self.kan_param = [15, 1]  # 5*3 = 15 features from 3 entities
        self.fusion_kan = QKAN(self.kan_param, **kan_kwargs)

        # Initialize parameters
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, exer_id, q_vector):
        """
        Forward pass of KAN2CD

        Args:
            stu_id: Student IDs
            exer_id: Exercise IDs
            q_vector: Q-matrix vectors (knowledge relevance)
        """
        # Convert IDs to one-hot encoding
        e_one_hot = t_to_1(exer_id, self.exer_num)
        s_one_hot = t_to_1(stu_id, self.stu_num)

        # Exercise embeddings through parallel KAN layers
        e1_embed = self.kan_embed_e1(e_one_hot)
        e2_embed = self.kan_embed_e2(e_one_hot)
        e3_embed = self.kan_embed_e3(e_one_hot)
        e4_embed = self.kan_embed_e4(e_one_hot)
        e5_embed = self.kan_embed_e5(e_one_hot)
        e_all = torch.cat((e1_embed, e2_embed, e3_embed, e4_embed, e5_embed), dim=1)

        # Knowledge embeddings through parallel KAN layers
        k1_embed = self.kan_embed_k1(q_vector)
        k2_embed = self.kan_embed_k2(q_vector)
        k3_embed = self.kan_embed_k3(q_vector)
        k4_embed = self.kan_embed_k4(q_vector)
        k5_embed = self.kan_embed_k5(q_vector)
        k_all = torch.cat((k1_embed, k2_embed, k3_embed, k4_embed, k5_embed), dim=1)

        # Student embeddings through parallel KAN layers
        s1_embed = self.kan_embed_s1(s_one_hot)
        s2_embed = self.kan_embed_s2(s_one_hot)
        s3_embed = self.kan_embed_s3(s_one_hot)
        s4_embed = self.kan_embed_s4(s_one_hot)
        s5_embed = self.kan_embed_s5(s_one_hot)
        s_all = torch.cat((s1_embed, s2_embed, s3_embed, s4_embed, s5_embed), dim=1)

        # Fusion of all features
        all_features = torch.cat((e_all, k_all, s_all), dim=1)
        output = self.fusion_kan(all_features)
        output = torch.sigmoid(output)

        return output.view(-1)


class KAN2CD(BaseCDModel):
    """
    KAN-based Cognitive Diagnosis Model

    This model uses Kolmogorov-Arnold Networks (KAN) to replace traditional
    embedding layers and MLPs, providing learnable spline-based activation
    functions for better nonlinear modeling capability.

    Parameters:
    -----------
    n_students : int
        Number of students
    n_exercises : int
        Number of exercises
    n_concepts : int
        Number of knowledge concepts
    grid_size, spline_order, scale_noise, scale_base, scale_spline, grid_eps
        Settings of every KAN layer (see ``KLayer``).
    """
    def __init__(self, n_students, n_exercises, n_concepts, grid_size=5,
                 spline_order=3, scale_noise=0.1, scale_base=1.0,
                 scale_spline=1.0, grid_eps=0.02):
        super(KAN2CD, self).__init__()
        self.kan2cd_net = KAN2CDNet(
            knowledge_n=n_concepts,
            exer_n=n_exercises,
            student_n=n_students,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            scale_base=scale_base,
            scale_spline=scale_spline,
            grid_eps=grid_eps,
        )

    def forward(self, stu_id, exer_id, q_vector):
        """
        Forward pass to calculate probability of correct response

        Parameters:
        -----------
        stu_id : torch.Tensor
            Student ID tensor
        exer_id : torch.Tensor
            Exercise ID tensor
        q_vector : torch.Tensor
            Knowledge relevance vector from Q-matrix

        Returns:
        --------
        torch.Tensor
            Predicted probability of correct response
        """
        return self.kan2cd_net(stu_id, exer_id, q_vector)

    def get_all_knowledge_emb(self, batch_size: int = 256):
        """
        Get knowledge mastery for all students.

        Batched + no_grad to avoid OOM on large datasets (e.g., assist2012),
        where feeding the full [n_stu, n_stu] one-hot into the KAN layers
        blows up the internal B-spline basis tensor.
        """
        device = next(self.kan2cd_net.parameters()).device
        n_stu = self.kan2cd_net.stu_num
        n_know = self.kan2cd_net.know_num

        self.kan2cd_net.eval()
        chunks = []

        with torch.no_grad():
            # Process students in chunks; move each chunk to CPU immediately
            # so GPU memory does not accumulate across batches.
            for start in range(0, n_stu, batch_size):
                end = min(start + batch_size, n_stu)
                ids = torch.arange(start, end, device=device)
                s_one_hot = t_to_1(ids, n_stu)  # [B, n_stu]

                # Same 5 parallel KAN layers as in forward(), each outputs 1 dim
                s1 = self.kan2cd_net.kan_embed_s1(s_one_hot)
                s2 = self.kan2cd_net.kan_embed_s2(s_one_hot)
                s3 = self.kan2cd_net.kan_embed_s3(s_one_hot)
                s4 = self.kan2cd_net.kan_embed_s4(s_one_hot)
                s5 = self.kan2cd_net.kan_embed_s5(s_one_hot)
                s_all = torch.cat((s1, s2, s3, s4, s5), dim=1)  # [B, 5]

                # Expand 5-dim output to n_concepts via repeat/truncate
                # (kept consistent with the original implementation)
                if s_all.shape[1] < n_know:
                    rep = n_know // s_all.shape[1] + 1
                    s_exp = s_all.repeat(1, rep)[:, :n_know]
                else:
                    s_exp = s_all[:, :n_know]

                chunks.append(torch.sigmoid(s_exp).cpu())
                del s_one_hot, s1, s2, s3, s4, s5, s_all, s_exp

        return torch.cat(chunks, dim=0).numpy()
