"""Turn fused hourly records into model features.

Both the hourly run and the backfill call build_features, so the logic exists once.
Every feature at time t uses data from time t or earlier.
"""

import numpy as np
import pandas as pd

from aabohawa.config import load_config
from aabohawa.features.impute import impute

# The forecast metrics. Only these get lags, changes and rolling statistics.
MAIN_METRICS = (
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_u",
    "wind_v",
)
# Used at their current value only.
EXTRA_METRICS = (
    "dew_point",
    "pressure",
    "cloud_cover",
    "pm2_5",
    "pm10",
    "o3",
    "no2",
    "so2",
    "co",
)
LAG_HOURS = (1, 2, 3, 6, 12, 24, 48)
CHANGE_HOURS = (1, 3, 24)
ROLLING_HOURS = (3, 6, 12, 24)


def wind_components(speed: pd.Series, direction: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split wind into eastward (u) and northward (v) parts.

    Direction is where the wind blows from, so a westerly (270°) has positive u.
    """
    radians = np.deg2rad(direction)
    return -speed * np.sin(radians), -speed * np.cos(radians)


def time_features(hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features in local time, because daily patterns follow the local day."""
    local = hours.tz_convert(load_config()["city"]["timezone"])
    features = pd.DataFrame(
        {
            "hour": local.hour,
            "day_of_week": local.dayofweek,
            "day_of_month": local.day,
            "month": local.month,
            "day_of_year": local.dayofyear,
        },
        index=hours,
    ).astype("int64")
    periods = {"hour": 24, "day_of_week": 7, "month": 12, "day_of_year": 365.25}
    for name, period in periods.items():
        angle = 2 * np.pi * features[name] / period
        features[f"{name}_sin"] = np.sin(angle)
        features[f"{name}_cos"] = np.cos(angle)
    return features


def history_features(values: pd.DataFrame) -> pd.DataFrame:
    """Lags, changes and rolling statistics. Rolling windows include the current hour."""
    columns = {}
    for metric in MAIN_METRICS:
        series = values[metric]
        for hours in LAG_HOURS:
            columns[f"{metric}_lag_{hours}h"] = series.shift(hours)
        for hours in CHANGE_HOURS:
            columns[f"{metric}_change_{hours}h"] = series - series.shift(hours)
        for hours in ROLLING_HOURS:
            window = series.rolling(hours, min_periods=hours * 3 // 4)
            for statistic in ("mean", "min", "max", "std"):
                columns[f"{metric}_{statistic}_{hours}h"] = getattr(window, statistic)()
            if metric == "precipitation":
                columns[f"{metric}_sum_{hours}h"] = window.sum()
    return pd.DataFrame(columns)


def build_features(records: pd.DataFrame) -> pd.DataFrame:
    """Build features from fused records with an hourly index and no missing hours."""
    expected = pd.date_range(records.index[0], records.index[-1], freq="h")
    if not records.index.equals(expected):
        raise ValueError("records must have exactly one row for every hour")

    observed = records.copy()
    observed["wind_u"], observed["wind_v"] = wind_components(
        records["wind_speed"], records["wind_direction"]
    )
    values, flags = impute(observed[[*MAIN_METRICS, *EXTRA_METRICS]])
    return pd.concat(
        [values, time_features(records.index), history_features(values), flags], axis=1
    )
