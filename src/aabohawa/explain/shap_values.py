"""Explain the models in use: which inputs matter overall, and why a forecast is what it is.

- Ridge: exact values from LinearExplainer.
- Random Forest: exact values from TreeExplainer.
- LSTM: GradientExplainer on a sample, added up over the 48 hours of each input.
- SARIMAX: its coefficients, since it only uses the metric's own past.
- Baseline: nothing to explain.
"""

import numpy as np
import pandas as pd
import shap
import torch

from aabohawa.training.models import (
    SEED,
    Baseline,
    ForestModel,
    LstmModel,
    Model,
    RidgeModel,
    SarimaxModel,
)

BACKGROUND_ROWS = 100
GLOBAL_ROWS = 200
TOP_GLOBAL = 20
TOP_LOCAL = 8


def sample(hours: pd.DatetimeIndex, count: int) -> pd.DatetimeIndex:
    chosen = np.random.default_rng(SEED).choice(len(hours), min(count, len(hours)), replace=False)
    return hours[np.sort(chosen)]


def _tabular(model, target: str, features, hours, background):
    pipeline = model.estimators[target]
    prepare, estimator = pipeline[:-1], pipeline[-1]
    rows = prepare.transform(model.inputs(features, hours))
    if isinstance(model, ForestModel):
        values = shap.TreeExplainer(estimator).shap_values(rows, check_additivity=False)
        if values.ndim == 3:  # a classifier has one set of values per class
            values = values[:, :, 1]
    else:
        reference = prepare.transform(model.inputs(features, background))
        values = shap.LinearExplainer(estimator, reference).shap_values(rows)
    return pd.DataFrame(values, index=hours, columns=model.columns)


def _lstm(model: LstmModel, target: str, features, hours, background):
    output = model.CHANGES.index(target) if target != "rain" else len(model.CHANGES)
    torch.manual_seed(SEED)

    class OneOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model.network()

        def forward(self, sequences):
            return self.network(sequences)[:, [output]]

    explainer = shap.GradientExplainer(OneOutput(), model.sequences(features, background))
    values = np.asarray(explainer.shap_values(model.sequences(features, hours), rseed=SEED))
    values = values.reshape(len(hours), -1, len(model.INPUTS)).sum(axis=1)
    scale = 1.0 if target == "rain" else model.scale[output]
    return pd.DataFrame(values * scale, index=hours, columns=model.INPUTS)


def contributions(
    model: Model, target: str, features: pd.DataFrame, hours, background
) -> pd.DataFrame | None:
    """SHAP values with a row per hour and a column per input, or None if not applicable.

    They are in the units of the target, except for the rain probability of Ridge and the
    LSTM, where they are in log-odds. Ridge and LSTM values explain the change from the
    current value, and Random Forest values explain the forecast itself.
    """
    if isinstance(model, RidgeModel | ForestModel):
        return _tabular(model, target, features, hours, background)
    if isinstance(model, LstmModel):
        return _lstm(model, target, features, hours, background)
    return None


def sarimax_coefficients(model: SarimaxModel, target: str) -> pd.Series:
    names = [f"{target} {lag} h before" for lag in range(1, model.order[0] + 1)]
    names += [f"forecast error {lag} h before" for lag in range(1, model.order[2] + 1)]
    season = model.seasonal_order[3]
    names += [f"{target} {lag * season} h before" for lag in range(1, model.seasonal_order[0] + 1)]
    names += [
        f"forecast error {lag * season} h before" for lag in range(1, model.seasonal_order[2] + 1)
    ]
    return pd.Series(model.estimators[target][: len(names)], index=names)


def explain(
    model: Model,
    target: str,
    features: pd.DataFrame,
    train: pd.DatetimeIndex,
    validation: pd.DatetimeIndex,
    forecast: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return the most important inputs overall, and for each of the newest forecasts."""
    if isinstance(model, Baseline):
        return pd.DataFrame()
    if isinstance(model, SarimaxModel):
        values = sarimax_coefficients(model, target)
        values = values.loc[values.abs().sort_values(ascending=False).index]
        return _rows("global", 0, values.abs(), values)

    background = sample(train, BACKGROUND_ROWS)
    overall = contributions(model, target, features, sample(validation, GLOBAL_ROWS), background)
    importance = overall.abs().mean().sort_values(ascending=False).head(TOP_GLOBAL)
    parts = [_rows("global", 0, importance, importance * np.nan)]

    local = contributions(model, target, features, forecast, background)
    for hour, values in local.iterrows():
        top = values.loc[values.abs().sort_values(ascending=False).index].head(TOP_LOCAL)
        inputs = features.loc[hour, top.index].astype(float)
        target_time = int((hour + pd.Timedelta(hours=24)).timestamp())
        parts.append(_rows("forecast", target_time, top, inputs))
    return pd.concat(parts, ignore_index=True)


def _rows(kind: str, target_time: int, contribution: pd.Series, value: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "kind": kind,
            "target_unix_time": target_time,
            "importance_rank": np.arange(1, len(contribution) + 1),
            "feature": contribution.index,
            "contribution": contribution.to_numpy(dtype=float),
            "feature_value": value.to_numpy(dtype=float),
        }
    )
