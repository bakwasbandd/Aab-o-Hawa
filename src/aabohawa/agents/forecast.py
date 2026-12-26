"""Forecast Agent: the next 24 hours of every metric, from the models in use."""

import numpy as np
import pandas as pd

from aabohawa.agents.logbook import Logbook
from aabohawa.features.heat_index import heat_index
from aabohawa.store.model_registry import RegisteredModel
from aabohawa.training.evaluate import SERVED_METRICS, direction_from_components
from aabohawa.training.models import HORIZON_HOURS, current_values

AGENT = "forecast_agent"
DAY = pd.Timedelta(hours=HORIZON_HOURS)
FALLBACK = "baseline (fallback)"


def same_hour_before(features: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """The naive forecast: the newest known value at the same hour of an earlier day."""
    values = current_values(features)
    result = values.reindex(targets - DAY).set_axis(targets)
    for days in range(2, 8):
        result = result.fillna(values.reindex(targets - days * DAY).set_axis(targets))
    return result


def forecast_metric(
    metric: str,
    model: RegisteredModel | None,
    features: pd.DataFrame,
    naive: pd.DataFrame,
    logbook: Logbook,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the forecast of one metric, and which model made each hour."""
    names, targets = SERVED_METRICS[metric], naive.index
    values = pd.DataFrame(float("nan"), index=targets, columns=names)
    if model is not None:
        # The forecast for an hour comes from the features 24 hours before it.
        hours = (targets - DAY).intersection(features.index)
        try:
            if len(hours):
                predicted = model.model.predict(features, hours)[names]
                values.loc[hours + DAY] = predicted.to_numpy()
        except Exception as exc:  # any failure of one model must not stop the others
            logbook.fail(f"{AGENT}/{metric}", type(exc).__name__, str(exc), "baseline")
    complete = values.notna().all(axis=1)
    used = pd.Series(FALLBACK, index=targets)
    if model is not None:
        used[complete] = model.model.name
    return values[complete].reindex(targets).fillna(naive[names]), used


def make_forecast(
    models: dict[str, RegisteredModel | None],
    features: pd.DataFrame,
    now: pd.Timestamp,
    logbook: Logbook,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast the 24 hours after now.

    Returns a table with a row per hour, and the rows for the Forecast Ledger.
    """
    targets = pd.date_range(now, periods=HORIZON_HOURS + 1, freq="h")[1:]
    naive = same_hour_before(features, targets)
    age = int((now - features.index.max()) / pd.Timedelta(hours=1))

    table, ledger = pd.DataFrame(index=targets), []
    for metric, names in SERVED_METRICS.items():
        model = models.get(metric)
        values, used = forecast_metric(metric, model, features, naive, logbook)
        if metric == "wind_direction":
            table[metric] = direction_from_components(values["wind_u"], values["wind_v"])
            baseline = direction_from_components(naive["wind_u"], naive["wind_v"])
        else:
            table[metric], baseline = values[names[0]], naive[names[0]]
        ledger.append(
            pd.DataFrame(
                {
                    "metric": metric,
                    "target_time": targets,
                    "forecast": table[metric].to_numpy(dtype=float),
                    "baseline": baseline.to_numpy(dtype=float),
                    "model": used.to_numpy(),
                    "model_version": np.where(used == FALLBACK, 0, model.version if model else 0),
                }
            )
        )
        replaced = int((used == FALLBACK).sum())
        logbook.decide(
            AGENT,
            f"{metric}: baseline for {replaced} of 24 hours"
            if replaced
            else f"{metric}: {used.iloc[0]}",
            f"features up to {features.index.max():%Y-%m-%d %H:%M} UTC, {max(age, 0)} h old",
            "no model, missing input or old data for those hours"
            if replaced
            else f"best model on validation data, version {model.version}",
        )

    # Values that the alert rules need, in the units people use.
    table["rain_probability"] = table["rain_probability"] * 100
    table["wind_kmh"] = table["wind_speed"] * 3.6
    table["heat_index"] = heat_index(table["temperature"], table["humidity"])
    return table, pd.concat(ledger, ignore_index=True)
