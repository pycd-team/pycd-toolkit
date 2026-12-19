"""Parameter types and learning rate policies for fixed-split experiments."""

from typing import Dict, NamedTuple


class MathConfig(NamedTuple):
    csv_schedule: str
    fields: Dict[str, type]

    @property
    def schedules(self):
        return ("val_auc", self.csv_schedule)


MATH_MODELS = {

}
