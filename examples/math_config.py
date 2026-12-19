"""Parameter types and learning rate policies for fixed-split experiments."""

from typing import Dict, NamedTuple


class MathConfig(NamedTuple):
    csv_schedule: str
    fields: Dict[str, type]

    @property
    def schedules(self):
        return ("val_auc", self.csv_schedule)


MATH_MODELS = {

    "h2cd": MathConfig(
        csv_schedule="constant",
        fields=dict(feature_dim=int, layers=int, sq_layers=int, graph_dropout=float),
    ),
}
