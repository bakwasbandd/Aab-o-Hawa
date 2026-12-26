"""Drift Agent: check inputs and recent errors, tell the team, and ask for training."""

import pandas as pd

from aabohawa.agents.alert import local_time
from aabohawa.agents.forecast import FALLBACK
from aabohawa.agents.logbook import Logbook
from aabohawa.config import load_config
from aabohawa.drift.actions import ActionFailed
from aabohawa.drift.checks import data_drift, model_drift
from aabohawa.training.evaluate import SERVED_METRICS, angular_error

AGENT = "drift_agent"


def recent_errors(
    ledger: pd.DataFrame, observations: pd.DataFrame, now: pd.Timestamp
) -> dict[str, pd.Series]:
    """Errors of the forecasts whose time has come, for the last 72 hours.

    Every run repeats the forecasts of the hours ahead, so the first one of each hour counts:
    it was made a full 24 hours before.
    """
    if ledger.empty:
        return {}
    start = now - pd.Timedelta(hours=load_config()["drift"]["model"]["recent_hours"])
    rows = ledger[(ledger["record"] == "forecast") & (ledger["model"] != FALLBACK)].copy()
    rows["target"] = pd.to_datetime(rows["target_unix_time"], unit="s", utc=True)
    rows = rows[(rows["target"] > start) & (rows["target"] <= now)]
    rows = rows.sort_values("issued_unix_time").drop_duplicates(["metric", "target"])

    errors = {}
    for metric, part in rows.groupby("metric"):
        forecast = part.set_index("target")["forecast"].sort_index()
        if metric == "rain_probability":
            rain = observations["precipitation"]
            actual = (rain >= 0.1).astype(float).where(rain.notna())
        else:
            actual = observations[metric]
        actual = actual.reindex(forecast.index)
        if metric == "wind_direction":
            errors[metric] = angular_error(actual, forecast).dropna()
        else:
            errors[metric] = (forecast - actual).abs().dropna()
    return errors


def run_drift(
    models: dict,
    features: pd.DataFrame,
    observations: pd.DataFrame,
    ledger: pd.DataFrame,
    previous: dict,
    now: pd.Timestamp,
    services,
) -> tuple[dict, pd.DataFrame]:
    """Return what the next run must know, and the rows for the drift log."""
    logbook: Logbook = services.logbook
    in_use = {metric: model for metric, model in models.items() if model is not None}
    parts = []
    if in_use:
        newest = max(in_use.values(), key=lambda model: model.metadata["training_end"])
        parts.append(data_drift(newest.training_values, features, now))
    errors = recent_errors(ledger, observations, now)
    usual = {
        metric: model.metadata.get("usual_error") or {"mae": model.metadata["scores"]["mae"]}
        for metric, model in in_use.items()
    }
    parts.append(model_drift(errors, usual))
    checks = pd.concat([part for part in parts if len(part)] or [pd.DataFrame()])

    state = {
        "active": [],
        "last_training_request": previous.get("last_training_request"),
        "last_logged": previous.get("last_logged"),
    }
    if checks.empty:
        logbook.decide(AGENT, "no check possible", "no model or no data", "nothing to compare")
        return state, checks

    drifting = checks[checks["is_drift"]]
    state["active"] = sorted(f"{row.drift_type}:{row.metric}" for row in drifting.itertuples())
    new = sorted(set(state["active"]) - set(previous.get("active", [])))
    inputs = drifting.loc[drifting["drift_type"] == "data", "metric"]
    metrics = drifting.loc[drifting["drift_type"] == "model", "metric"]
    settings = load_config()["drift"]
    summary = (
        f"{int((checks['drift_type'] == 'data').sum())} inputs and "
        f"{int((checks['drift_type'] == 'model').sum())} of {len(SERVED_METRICS)} metrics checked"
    )

    actions = []
    needs_training = len(inputs) >= settings["data"]["retrain_inputs"] or len(metrics) > 0
    if needs_training:
        actions.append(_ask_for_training(state, state["active"], now, services))
    if new:
        actions.append(_tell_team(drifting, actions, services))
    if drifting.empty:
        logbook.decide(AGENT, "no drift", summary, "every score is below its threshold")
    else:
        logbook.decide(
            AGENT,
            f"drift in {', '.join(state['active'])}",
            summary,
            "; ".join(actions) or "already reported, and not enough to ask for training",
        )

    # Every check is logged once a day. In between, only runs where something happened are.
    today = local_time(now).date().isoformat()
    if not new and not needs_training and state["last_logged"] == today:
        return state, pd.DataFrame()
    state["last_logged"] = today
    taken = "; ".join(actions) or "logged"
    return state, checks.assign(
        action_taken=["none" if not drift else taken for drift in checks["is_drift"]]
    )


def _ask_for_training(state: dict, active: list[str], now: pd.Timestamp, services) -> str:
    last, wait = (
        state["last_training_request"],
        pd.Timedelta(hours=load_config()["drift"]["min_hours_between_training"]),
    )
    if last is not None and now - pd.Timestamp(last) < wait:
        return "training already requested in the last 24 hours"
    try:
        if services.request_training(f"Drift in {', '.join(active)}"):
            state["last_training_request"] = now.isoformat()
            return "training requested"
        return "training not requested: only possible on GitHub Actions"
    except ActionFailed as exc:
        services.logbook.fail(f"{AGENT}/training", "ActionFailed", str(exc), "the daily training")
        return "training request failed"


def _tell_team(drifting: pd.DataFrame, actions: list[str], services) -> str:
    lines = [
        f"- {row.metric} ({row.drift_type}): {row.score:.3g}, threshold {row.threshold:.3g}"
        for row in drifting.itertuples()
    ]
    city = load_config()["city"]["name"]
    text = "\n".join([f"Aab-o-Hawa {city}: drift found", *lines, *actions])
    try:
        return "team alerted" if services.notify(text) else "team not alerted: no webhook is set"
    except ActionFailed as exc:
        services.logbook.fail(f"{AGENT}/notify", "ActionFailed", str(exc), "the dashboard")
        return "team alert failed"
