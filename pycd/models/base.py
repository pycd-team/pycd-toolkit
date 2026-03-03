import torch
import torch.nn as nn

class BaseCDModel(nn.Module):
    """
    Abstract base class defining the interface that all cognitive diagnosis models should implement.
    """
    def __init__(self):
        super().__init__()

    def forward(self, student_ids: torch.LongTensor,
                exercise_ids: torch.LongTensor,
                exercise_features=None) -> torch.Tensor:
        """
        Forward pass, returns predicted probability tensor.
        """
        raise NotImplementedError

    def loss(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """
        Compute loss.
        """
        return nn.BCELoss()(pred, label)

    def predict(self, *args, **kwargs) -> torch.Tensor:
        """
        Inference interface, can directly call forward.
        """
        self.eval()
        with torch.no_grad():
            return self.forward(*args, **kwargs)
    
    def get_all_knowledge_emb(self):
        """
        Returns None by default, indicating the model does not support DOA computation.
        """
        return None