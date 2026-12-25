"""Decide whether a new model replaces the one in use."""

import pandas as pd

from aabohawa.features.targets import HORIZON
from aabohawa.training.evaluate import deciding_score, score_together
from aabohawa.training.models import Model

# Identical models can differ in the last decimals. That is rounding, not an improvement.
MIN_IMPROVEMENT = 1e-6


def fair_hours(validation: pd.DatetimeIndex, trained_until: str) -> pd.DatetimeIndex:
    """Validation hours that the model in use has not been trained on.

    Its last training target was observed 24 hours after its last training row.
    """
    return validation[validation > pd.Timestamp(trained_until) + HORIZON]


def beats_current(
    metric: str,
    new: Model,
    current: Model | None,
    trained_until: str | None,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    validation: pd.DatetimeIndex,
) -> tuple[bool, float | None, float | None]:
    """Score both models on the same hours. Return (replace, new score, current score).

    The new model must be strictly better. With no current model, it is always used.
    """
    if current is None:
        return True, None, None
    hours = fair_hours(validation, trained_until)
    if hours.empty:
        return False, None, None
    predictions = {"new": new.predict(features, hours), "current": current.predict(features, hours)}
    scores = score_together(metric, predictions, targets)
    new_score, current_score = (scores[k][deciding_score(metric)] for k in ("new", "current"))
    better = new_score < current_score * (1 - MIN_IMPROVEMENT)
    return better, new_score, current_score
