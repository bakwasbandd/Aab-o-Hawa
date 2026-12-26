"""Score forecasts and pick the best model for each metric."""

import numpy as np
import pandas as pd

# What is served, and the model targets each one needs.
SERVED_METRICS = {
    "aqi": ["aqi"],
    "temperature": ["temperature"],
    "precipitation": ["precipitation"],
    "rain_probability": ["rain"],
    "humidity": ["humidity"],
    "uv_index": ["uv_index"],
    "wind_speed": ["wind_speed"],
    "wind_direction": ["wind_u", "wind_v"],
}
# The score that decides. Lower is better for all of them.
DECIDING_SCORE = {"rain_probability": "brier", "wind_direction": "angular_error"}


def deciding_score(metric: str) -> str:
    return DECIDING_SCORE.get(metric, "rmse")


def direction_from_components(u: pd.Series, v: pd.Series) -> pd.Series:
    """The direction the wind blows from, in degrees."""
    return np.degrees(np.arctan2(-u, -v)) % 360


def angular_error(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """The smaller angle between two directions: 350° and 10° are 20° apart."""
    difference = (predicted - actual).abs() % 360
    return difference.where(difference <= 180, 360 - difference)


def absolute_errors(metric: str, predicted: pd.DataFrame, actual: pd.DataFrame) -> pd.Series:
    """The error of each hour. Both frames have the columns in SERVED_METRICS[metric]."""
    if metric == "wind_direction":
        return angular_error(
            direction_from_components(actual["wind_u"], actual["wind_v"]),
            direction_from_components(predicted["wind_u"], predicted["wind_v"]),
        )
    name = SERVED_METRICS[metric][0]
    return (predicted[name] - actual[name]).abs()


def usual_error(metric: str, predicted: pd.DataFrame, targets: pd.DataFrame) -> dict[str, float]:
    """The mean error on validation data, and how large a 72-hour mean normally gets.

    The Drift Agent compares recent forecasts with these.
    """
    actual = targets.loc[predicted.index].rename(columns=lambda name: name.removeprefix("target_"))
    errors = absolute_errors(metric, predicted, actual)
    recent = errors.rolling(72, min_periods=48).mean()
    return {"mae": float(errors.mean()), "limit": float(recent.quantile(0.99))}


def score_together(
    metric: str, predictions: dict[str, pd.DataFrame], targets: pd.DataFrame
) -> dict[str, dict]:
    """Score several models on one metric, on exactly the same hours.

    An hour counts only if it has a target and every model has a prediction for it. A model
    has none when the current value it starts from is missing.
    """
    indexes = [frame.index for frame in predictions.values()]
    if not all(index.equals(indexes[0]) for index in indexes):
        raise ValueError("models must be scored on the same hours")
    names = SERVED_METRICS[metric]
    usable = pd.concat([frame[names].notna().all(axis=1) for frame in predictions.values()], axis=1)
    hours = indexes[0][usable.all(axis=1)]
    return {name: score(metric, frame.loc[hours], targets) for name, frame in predictions.items()}


def score(metric: str, predictions: pd.DataFrame, targets: pd.DataFrame) -> dict:
    """Return the scores of one served metric. Rows without a target are left out."""
    names = SERVED_METRICS[metric]
    actual = targets.loc[predictions.index, [f"target_{name}" for name in names]]
    known = actual.notna().all(axis=1)
    actual, predicted = actual[known].to_numpy(), predictions.loc[known, names].to_numpy()

    # For wind direction, these three are over the u and v components (m/s).
    errors = predicted - actual
    spread = ((actual - actual.mean(axis=0)) ** 2).sum()
    result = {
        "hours": int(known.sum()),
        "rmse": float(np.sqrt((errors**2).mean())),
        "mae": float(np.abs(errors).mean()),
        "r2": float(1 - (errors**2).sum() / spread) if spread > 0 else float("nan"),
        "brier": float("nan"),
        "angular_error": float("nan"),
    }
    if metric == "rain_probability":
        result["brier"] = float((errors**2).mean())
    if metric == "wind_direction":
        directions = (pd.DataFrame(values, columns=["u", "v"]) for values in (actual, predicted))
        actual_angle, predicted_angle = (
            direction_from_components(d["u"], d["v"]) for d in directions
        )
        result["angular_error"] = float(angular_error(actual_angle, predicted_angle).mean())
    return result


def compare(predictions: dict[str, pd.DataFrame], targets: pd.DataFrame) -> pd.DataFrame:
    """Score every model on every metric."""
    rows = [
        {"metric": metric, "model": name, **scores}
        for metric in SERVED_METRICS
        for name, scores in score_together(metric, predictions, targets).items()
    ]
    return pd.DataFrame(rows)


def pick_best(comparison: pd.DataFrame) -> dict[str, str]:
    """Return the best model for each metric. The baseline wins ties and can be chosen."""
    best = {}
    for metric, rows in comparison.groupby("metric", sort=False):
        scores = rows.set_index("model")[deciding_score(metric)]
        winner = scores.idxmin()
        best[metric] = winner if scores[winner] < scores["baseline"] else "baseline"
    return best
