"""Turns the stored tables into what the pages show. No Streamlit here, so it can be tested."""

import json

import numpy as np
import pandas as pd

from aabohawa.features.heat_index import heat_index
from aabohawa.features.targets import RAIN_THRESHOLD_MM
from aabohawa.training.evaluate import angular_error, deciding_score
from metrics import METRICS, MODELS

FALLBACK = "baseline (fallback)"
HOUR = pd.Timedelta(hours=1)
STEPS = {
    "load_state": "Load state",
    "forecast_agent": "Forecast Agent",
    "alert_agent": "Alert Agent",
    "weather_report_agent": "Weather Report Agent",
    "drift_agent": "Drift Agent",
    "save_state": "Save state",
}


def forecast_rows(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger if ledger.empty else ledger[ledger["record"] == "forecast"]


def newest_forecast(ledger: pd.DataFrame) -> pd.DataFrame | None:
    """The 24 hours of the last run, in the units that are shown.

    The columns are the metrics, "<metric>_baseline" and "<metric>_model". The time of the
    run is in attrs["issued"].
    """
    rows = forecast_rows(ledger)
    if rows.empty:
        return None
    last = rows.sort_values(["issued_unix_time", "event_time"]).iloc[-1]
    rows = rows[rows["run_id"] == last["run_id"]]
    parts = {}
    for metric, part in rows.groupby("metric"):
        part = part.set_index("target_time")
        scale = METRICS[metric].scale
        parts[metric] = part["forecast"] * scale
        parts[f"{metric}_baseline"] = part["baseline"] * scale
        parts[f"{metric}_model"] = part["model"]
    table = pd.DataFrame(parts).sort_index()
    table["heat_index"] = heat_index(table["temperature"], table["humidity"])
    table.attrs["issued"] = pd.Timestamp(last["event_time"])
    table.attrs["run_id"] = last["run_id"]
    return table


def observed(observations: pd.DataFrame) -> pd.DataFrame:
    """Observed values by hour, in the units that are shown."""
    if observations.empty:
        return pd.DataFrame(columns=list(METRICS), index=pd.DatetimeIndex([], tz="UTC"))
    table = observations.set_index("event_time").sort_index()
    rain = table["precipitation"]
    table["rain_probability"] = (rain >= RAIN_THRESHOLD_MM).astype(float).where(rain.notna())
    for metric, details in METRICS.items():
        table[metric] = table[metric] * details.scale
    return table


def past_forecasts(ledger: pd.DataFrame, actual: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Forecasts whose hour has come, next to what was observed.

    Every run repeats the hours ahead, so the first forecast of each hour counts. It is the
    one made the longest before.
    """
    rows = forecast_rows(ledger)
    columns = ["forecast", "baseline", "observed"]
    if rows.empty or actual.empty:
        return pd.DataFrame(columns=columns)
    rows = rows[(rows["metric"] == metric) & (rows["model"] != FALLBACK)]
    rows = rows.sort_values("issued_unix_time").drop_duplicates("target_time")
    table = rows.set_index("target_time")[["forecast", "baseline"]] * METRICS[metric].scale
    table["observed"] = actual[metric].reindex(table.index)
    return table.dropna(subset=["observed"]).sort_index()


def average_errors(table: pd.DataFrame, metric: str) -> tuple[float, float]:
    """The average error of the forecasts and of the baseline."""

    def error(column: str) -> float:
        if metric == "wind_direction":
            return float(angular_error(table["observed"], table[column]).mean())
        return float((table[column] - table["observed"]).abs().mean())

    return error("forecast"), error("baseline")


def saved_states(ledger: pd.DataFrame) -> dict[str, dict]:
    """What every run saved for the next one, by run."""
    if ledger.empty:
        return {}
    rows = ledger[ledger["record"] == "state"].sort_values("event_time")
    return {row.run_id: json.loads(row.state) for row in rows.itertuples()}


def active_alerts(states: dict[str, dict], now: pd.Timestamp) -> list[dict]:
    """Alerts of the last run that are not over yet. The most serious ones come first."""
    if not states:
        return []
    alerts = {alert["id"]: alert for alert in list(states.values())[-1]["active_alerts"]}
    current = [a for a in alerts.values() if pd.Timestamp(a["window_end"]) + HOUR > now]
    order = ["severe", "warning", "advisory"]
    return sorted(current, key=lambda a: (order.index(a["severity"]), a["window_start"]))


def agent_runs(
    decisions: pd.DataFrame, calls: pd.DataFrame, ledger: pd.DataFrame, limit: int = 12
) -> list[dict]:
    """The newest runs, each with its steps: what was decided, how long it took, any fallback."""
    if decisions.empty:
        return []
    states = saved_states(ledger)
    times = decisions.groupby("run_id")["event_time"].max().sort_values(ascending=False)
    runs = []
    for run_id, time in times.head(limit).items():
        rows = decisions[decisions["run_id"] == run_id].sort_values("step")
        seconds = states.get(run_id, {}).get("seconds", {})
        steps = []
        for agent, part in rows.groupby("agent", sort=False):
            own = calls if calls.empty else _calls_of(calls, run_id, agent)
            steps.append(
                {
                    "name": STEPS.get(agent, agent),
                    "decisions": list(zip(part["decision"], part["reason"], strict=True)),
                    "seconds": seconds.get(agent),
                    "calls": [] if own.empty else own.to_dict("records"),
                    "fallback": _used_fallback(part, own),
                }
            )
        runs.append({"run_id": run_id, "time": time, "steps": steps})
    return runs


def _calls_of(calls: pd.DataFrame, run_id: str, agent: str) -> pd.DataFrame:
    return calls[(calls["run_id"] == run_id) & (calls["agent"] == agent)].sort_values("step")


def _used_fallback(decisions: pd.DataFrame, calls: pd.DataFrame) -> bool:
    words = " ".join([*decisions["decision"], *decisions["reason"]])
    failed_call = not calls.empty and (calls["status"] != "ok").any()
    return failed_call or any(
        sign in words for sign in ("baseline for", "by template", "stopped by an error")
    )


def is_test(failures: pd.DataFrame) -> pd.Series:
    """Failures that were made on purpose to test the system."""
    return failures["message"].str.startswith("TEST")


def newest_run(table: pd.DataFrame) -> pd.DataFrame:
    """Only the rows of the last run of a table."""
    if table.empty:
        return table
    return table[table["run_id"] == table.sort_values("event_time")["run_id"].iloc[-1]]


def model_scores(model_metrics: pd.DataFrame, metric: str) -> pd.DataFrame:
    """The scores of the last training run for one metric, best first."""
    rows = newest_run(model_metrics)
    if rows.empty:
        return rows
    rows = rows[rows["metric"] == metric].copy()
    rows["score"] = rows[deciding_score(metric)]
    baseline = rows.loc[rows["model"] == "baseline", "score"].iloc[0]
    rows["better_by"] = 100 * (1 - rows["score"] / baseline)
    rows["name"] = rows["model"].map(MODELS)
    return rows.sort_values("score").reset_index(drop=True)


def sun_height(times: pd.DatetimeIndex, latitude: float, longitude: float) -> np.ndarray:
    """Degrees of the sun above the horizon. Negative at night. Accurate to about a degree."""
    utc = times.tz_convert("UTC")
    hours = utc.hour + utc.minute / 60
    angle = 2 * np.pi * (utc.dayofyear - 1 + (hours - 12) / 24) / 365
    declination = (
        0.006918
        - 0.399912 * np.cos(angle)
        + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle)
        + 0.000907 * np.sin(2 * angle)
    )
    minutes = 229.18 * (
        0.000075
        + 0.001868 * np.cos(angle)
        - 0.032077 * np.sin(angle)
        - 0.014615 * np.cos(2 * angle)
        - 0.040849 * np.sin(2 * angle)
    )
    hour_angle = np.radians((hours * 60 + minutes + 4 * longitude) / 4 - 180)
    place = np.radians(latitude)
    height = np.sin(place) * np.sin(declination)
    height += np.cos(place) * np.cos(declination) * np.cos(hour_angle)
    return np.degrees(np.arcsin(height))


def missing_hours(actual: pd.DataFrame) -> int:
    """Hours without a row, between the first and the last one."""
    if actual.empty:
        return 0
    expected = pd.date_range(actual.index[0], actual.index[-1], freq="h")
    return len(expected.difference(actual.index))
