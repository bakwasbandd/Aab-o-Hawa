"""Split the data by time into training and validation rows."""

from dataclasses import dataclass

import pandas as pd

from aabohawa.config import load_config
from aabohawa.features.targets import HORIZON, split_rows


@dataclass
class Split:
    features: pd.DataFrame  # every hour, so that models can look back in time
    targets: pd.DataFrame
    train: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    forecast: pd.DatetimeIndex  # the newest 24 hours, which have no target yet


def make_split(features: pd.DataFrame, observations: pd.DataFrame) -> Split:
    """The newest hours are for validation. Rows are never shuffled.

    A training target is observed 24 hours after its row. The gap is on top of that, so the
    last training target is at least 24 hours older than the first validation row.
    """
    settings = load_config()["training"]
    training, targets, forecast = split_rows(features, observations)
    start = training.index[-1] - pd.Timedelta(days=settings["validation_days"])
    train_end = start - HORIZON - pd.Timedelta(hours=settings["gap_hours"])
    return Split(
        features=features,
        targets=targets,
        train=training.index[training.index <= train_end],
        validation=training.index[training.index > start],
        forecast=forecast.index,
    )
