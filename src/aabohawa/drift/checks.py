"""Data drift and model drift measures."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from aabohawa.config import load_config
from aabohawa.features.build import EXTRA_METRICS, MAIN_METRICS
from aabohawa.training.evaluate import SERVED_METRICS

INPUTS = [*MAIN_METRICS, *EXTRA_METRICS]  # no time features: they always change
WEEK = pd.Timedelta(days=7)


def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index over the tenths of the reference values. 0 means equal."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(edges) == 0:  # nearly all values are the same, such as rain
        edges = np.array([np.median(reference) + 1e-9])
    shares = [
        np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1) / len(values)
        for values in (reference, live)
    ]
    # An empty bin would make the logarithm infinite.
    expected, actual = (np.clip(share, 1e-3, None) for share in shares)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def same_season(
    training: pd.DataFrame, end: pd.Timestamp, leave_out: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Training rows from the same time of year, in any year.

    `leave_out` removes the two weeks around a week, to compare it with other data only.
    """
    window = load_config()["drift"]["data"]["season_window_days"]
    distance = np.abs(training.index.dayofyear.to_numpy() - end.dayofyear)
    near = np.minimum(distance, 365 - distance) <= window
    if leave_out is not None:
        near &= (training.index < leave_out - 2 * WEEK) | (training.index > end + 2 * WEEK)
    return training[near]


def normal_limits(training: pd.DataFrame) -> pd.Series:
    """How large the PSI of an ordinary training week gets, for each input."""
    rows = []
    for end in pd.date_range(training.index[0] + WEEK, training.index[-1], freq=WEEK):
        reference = same_season(training, end, leave_out=end - WEEK)
        if len(reference) >= 500:
            week = training.loc[end - WEEK : end]
            rows.append({name: psi(reference[name], week[name]) for name in training})
    settings = load_config()["drift"]["data"]
    limits = pd.DataFrame(rows).quantile(settings["normal_quantile"])
    return limits.clip(lower=settings["min_psi"])


def data_drift(training: pd.DataFrame, features: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Compare the last week of inputs with the training data of the same season."""
    settings = load_config()["drift"]["data"]
    training = training[INPUTS].dropna()
    live = features.loc[now - pd.Timedelta(days=settings["live_days"]) :, INPUTS]
    reference, limits = same_season(training, now), normal_limits(training)
    if len(reference) < 500:  # not enough data from this season
        reference = training
    rows = []
    for name in INPUTS:
        values = live[name].dropna()
        if len(values) < 24:
            continue
        score = psi(reference[name].to_numpy(), values.to_numpy())
        test = ks_2samp(reference[name], values)
        rows.append(
            {
                "metric": name,
                "drift_type": "data",
                "score": score,
                "threshold": float(limits[name]),
                "is_drift": bool(score > limits[name] and test.pvalue < settings["max_ks_p_value"]),
                "ks_statistic": float(test.statistic),
                "ks_p_value": float(test.pvalue),
            }
        )
    return pd.DataFrame(rows)


def model_drift(errors: dict[str, pd.Series], usual: dict[str, dict]) -> pd.DataFrame:
    """Compare the mean error of recent forecasts with the usual error on validation data."""
    settings = load_config()["drift"]["model"]
    rows = []
    for metric in SERVED_METRICS:
        recent = errors.get(metric, pd.Series(dtype=float)).dropna()
        if metric not in usual or len(recent) < settings["min_hours"]:
            continue
        threshold = max(
            usual[metric]["mae"] * settings["min_ratio"],
            usual[metric].get("limit", 0),
            settings["min_error"].get(metric, 0),
        )
        rows.append(
            {
                "metric": metric,
                "drift_type": "model",
                "score": float(recent.mean()),
                "threshold": float(threshold),
                "is_drift": bool(recent.mean() > threshold),
                "ks_statistic": float("nan"),
                "ks_p_value": float("nan"),
            }
        )
    return pd.DataFrame(rows)
