"""Forecast targets: what was observed 24 hours after each hour.

Targets are taken from raw_observations, which never contains imputed values, and are
shifted when they are read. Storing them separately would mean rewriting each row a day
later, and any row missed by that update would silently stay without a target.
"""

import pandas as pd

from aabohawa.features.build import wind_components

HORIZON = pd.Timedelta(hours=24)
RAIN_THRESHOLD_MM = 0.1
TARGET_METRICS = (
    "aqi",
    "temperature",
    "precipitation",
    "rain",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_u",
    "wind_v",
)


def observed_values(observations: pd.DataFrame) -> pd.DataFrame:
    """The observed value of every target metric, at the hour it was observed."""
    observed = observations.copy()
    observed["wind_u"], observed["wind_v"] = wind_components(
        observations["wind_speed"], observations["wind_direction"]
    )
    precipitation = observations["precipitation"]
    observed["rain"] = (
        (precipitation >= RAIN_THRESHOLD_MM).astype(float).where(precipitation.notna())
    )
    return observed[list(TARGET_METRICS)]


def build_targets(observations: pd.DataFrame) -> pd.DataFrame:
    """Return target_<metric> for each hour t: the value observed at t + 24 hours.

    The shift uses timestamps, not row positions, so missing rows cannot misalign it.
    """
    future = observed_values(observations)
    future.index = future.index - HORIZON
    return future.reindex(observations.index).add_prefix("target_")


def split_rows(
    features: pd.DataFrame, observations: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return training features, their targets, and the features to forecast from.

    The newest 24 hours have no target yet, so they are used for forecasting only.
    """
    latest = observations.index.max()
    has_future = features.index <= latest - HORIZON
    training = features[has_future]
    return training, build_targets(observations).reindex(training.index), features[~has_future]
