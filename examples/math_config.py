"""Parameter types and learning rate policies for fixed-split experiments."""

from typing import Dict, NamedTuple


class MathConfig(NamedTuple):
    csv_schedule: str
    fields: Dict[str, type]

    @property
    def schedules(self):
        if self.csv_schedule == "val_auc":
            return ("val_auc",)
        return ("val_auc", self.csv_schedule)


MATH_MODELS = {
    "cscd": MathConfig(csv_schedule="val_auc", fields={}),
    "sacd": MathConfig(
        csv_schedule="train_loss",
        fields=dict(
            hidden_dims1=int,
            hidden_dims2=int,
            dropout1=float,
            dropout2=float,
            gamma_concept=float,
            gamma_question=float,
            lambda_align=float,
            regularization_weight=float,
        ),
    ),

    "h2cd": MathConfig(
        csv_schedule="constant",
        fields=dict(feature_dim=int, layers=int, sq_layers=int, graph_dropout=float),
    ),
}
