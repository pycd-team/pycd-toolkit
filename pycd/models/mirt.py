import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCDModel

def irt2pl(theta, a, b, *, F=torch):
    """
    2PL IRT model's item response function

    Parameters:
    -----------
    theta: latent ability vector
    a: item discrimination vector
    b: item difficulty parameter
    F: computation library (torch or numpy)

    Returns:
    --------
    probability of correct response
    """
    return 1 / (1 + F.exp(- F.sum(F.multiply(a, theta), axis=-1) + b))


class MIRTNet(nn.Module):
    def __init__(self, n_students, n_exercises, latent_dim, a_range):
        super(MIRTNet, self).__init__()
        self.user_num = n_students
        self.item_num = n_exercises
        self.theta = nn.Embedding(self.user_num, latent_dim)
        self.a = nn.Embedding(self.item_num, latent_dim)
        self.b = nn.Embedding(self.item_num, 1)
        self.a_range = a_range

    def forward(self, user, item, q_matrix=None):
        theta = torch.squeeze(self.theta(user), dim=-1)
        a = torch.squeeze(self.a(item), dim=-1)
        if self.a_range is not None:
            a = self.a_range * torch.sigmoid(a)
        else:
            a = F.softplus(a)
        b = torch.squeeze(self.b(item), dim=-1)
        
        if torch.max(theta != theta) or torch.max(a != a) or torch.max(b != b):
            raise ValueError('ValueError:theta,a,b may contains nan! The a_range is too large.')
        
        return self.irf(theta, a, b)

    @classmethod
    def irf(cls, theta, a, b, **kwargs):
        return irt2pl(theta, a, b, F=torch)


class MIRT(BaseCDModel):
    """
    Multidimensional Item Response Theory Model (MIRT)
    
    Parameters:
    -----------
    n_concepts : int
        Number of latent concepts/dimensions
    n_exercises : int
        Number of exercises/items
    n_students : int
        Number of students/users
    a_range : float or None
        If specified, constrains the discrimination parameters to [0, a_range]
        using sigmoid. If None, softplus is used to ensure positive values.
    """
    def __init__(self, n_students, n_exercises, n_concepts, a_range=None):
        super(MIRT, self).__init__()
        self.mirt_net = MIRTNet(
            n_students=n_students, 
            n_exercises=n_exercises, 
            latent_dim=n_concepts, 
            a_range=a_range
        )
    
    def forward(self, stu_id, exer_id, q_vector=None):
        """
        Forward pass to calculate probability of correct response

        Parameters:
        -----------
        stu_id : torch.Tensor
            Student ID tensor
        exer_id : torch.Tensor
            Exercise ID tensor
        q_vector : torch.Tensor or None
            Q-matrix vector, not used in MIRT but kept for interface consistency

        Returns:
        --------
        torch.Tensor
            Predicted probability of correct response
        """
        return self.mirt_net(stu_id, exer_id, q_vector)
    
    def get_knowledge_status(self, stu_id):
        """
        Get the student's knowledge state (latent ability)

        Parameters:
        -----------
        stu_id: torch.Tensor or int
            Student ID

        Returns:
        --------
        torch.Tensor
            Student's latent ability vector
        """
        if not isinstance(stu_id, torch.Tensor):
            stu_id = torch.tensor([stu_id])
        return torch.squeeze(self.mirt_net.theta(stu_id), dim=-1)
    
    def get_exercise_params(self, exer_id):
        """
        Get exercise parameters

        Parameters:
        -----------
        exer_id: torch.Tensor or int
            Exercise ID

        Returns:
        --------
        tuple(torch.Tensor, torch.Tensor)
            Exercise's discrimination vector and difficulty parameter
        """
        if not isinstance(exer_id, torch.Tensor):
            exer_id = torch.tensor([exer_id])
        
        a = torch.squeeze(self.mirt_net.a(exer_id), dim=-1)
        if self.mirt_net.a_range is not None:
            a = self.mirt_net.a_range * torch.sigmoid(a)
        else:
            a = F.softplus(a)
        
        b = torch.squeeze(self.mirt_net.b(exer_id), dim=-1)
        
        return a, b

    def get_all_knowledge_emb(self):
        """
        Return student parameters across all ability dimensions.
        Returns:
            numpy.ndarray: shape (n_students, n_concepts)
        """
        all_student_ids = torch.arange(self.mirt_net.user_num).to(self.mirt_net.theta.weight.device)
        theta = self.mirt_net.theta(all_student_ids)
        return theta.detach().cpu().numpy()