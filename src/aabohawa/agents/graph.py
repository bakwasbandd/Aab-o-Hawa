"""The four agents as one LangGraph graph.

    load_state -> forecast -> alert -> [report due?] -> weather_report -> drift -> save_state

The nodes share one state. What the next run needs is saved as a row in the Forecast Ledger.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from aabohawa.agents.alert import alert_rows, run_alerts
from aabohawa.agents.drift import run_drift
from aabohawa.agents.forecast import make_forecast
from aabohawa.agents.llm import Writer
from aabohawa.agents.logbook import Logbook
from aabohawa.agents.report import is_due, write_report
from aabohawa.training.evaluate import SERVED_METRICS
from aabohawa.training.models import CONTEXT_HOURS

# Features needed: 24 hours to forecast from, and the history that the models look back on.
FEATURE_HOURS = CONTEXT_HOURS + 48
LEDGER_DAYS = 5
STATE_DAYS = 7


class AgentState(TypedDict, total=False):
    run_id: str
    now: pd.Timestamp  # the hour of this run
    features: pd.DataFrame
    observations: pd.DataFrame
    past_forecasts: pd.DataFrame
    models: dict[str, Any]
    previous: dict  # what the last run saved
    forecast: pd.DataFrame
    ledger: pd.DataFrame
    active_alerts: list[dict]
    new_alerts: list[dict]
    report: dict
    last_report: str | None
    drift: dict
    drift_rows: pd.DataFrame


@dataclass
class Services:
    """Everything outside the graph that the nodes use. Tests replace these."""

    store: Any
    registry: Any
    writer: Writer
    logbook: Logbook
    notify: Callable[[str], bool]
    request_training: Callable[[str], bool]
    save: bool = True


def guarded(name: str, fallback: str):
    """Let a node fail without stopping the run. Log the failure, and how long the node took."""

    def wrap(node):
        def run(state: AgentState, runtime: Runtime[Services]) -> dict:
            logbook, started = runtime.context.logbook, time.monotonic()
            try:
                return node(state, runtime.context)
            except Exception as exc:
                logbook.fail(name, type(exc).__name__, str(exc), fallback)
                logbook.decide(name, "stopped by an error", "", f"{type(exc).__name__}: {exc}")
                return {}
            finally:
                logbook.seconds[name] = round(time.monotonic() - started, 2)

        return run

    return wrap


def load_state(state: AgentState, runtime: Runtime[Services]) -> dict:
    """Read the features, the past forecasts and the last run's state. Load the models."""
    services, now = runtime.context, state["now"]
    store = services.store
    features = store.read_hours("features_hourly", now - pd.Timedelta(hours=FEATURE_HOURS), now)
    observations = store.read_hours("raw_observations", now - pd.Timedelta(days=LEDGER_DAYS), now)
    if features.empty:
        raise RuntimeError("no features in the last two weeks. Run the feature pipeline first")
    past = store.read_since(
        "forecast_ledger", "issued_unix_time", now - pd.Timedelta(days=STATE_DAYS)
    )

    previous = {}
    if not past.empty:
        saved = past[past["record"] == "state"].sort_values(["issued_unix_time", "event_time"])
        if not saved.empty:
            previous = json.loads(saved.iloc[-1]["state"])

    models = {}
    for metric in SERVED_METRICS:
        try:
            models[metric] = services.registry.current(metric)
        except Exception as exc:  # the baseline can always take over
            models[metric] = None
            services.logbook.fail(f"load_state/{metric}", type(exc).__name__, str(exc), "baseline")
    services.logbook.decide(
        "load_state",
        f"continue from run {previous['run_id']}" if previous else "first run, no saved state",
        f"{len(features)} feature hours, {len(past)} ledger rows",
        f"{sum(model is not None for model in models.values())} of {len(models)} models loaded",
    )
    return {
        "features": features,
        "observations": observations,
        "past_forecasts": past,
        "previous": previous,
        "models": models,
        "active_alerts": previous.get("active_alerts", []),
        "new_alerts": [],
        "last_report": previous.get("last_report"),
        "drift": previous.get("drift", {}),
    }


@guarded("forecast_agent", "no forecast in this run")
def forecast(state: AgentState, services: Services) -> dict:
    table, ledger = make_forecast(
        state["models"], state["features"], state["now"], services.logbook
    )
    return {"forecast": table, "ledger": ledger}


@guarded("alert_agent", "the alerts of the last run")
def alert(state: AgentState, services: Services) -> dict:
    active, new = run_alerts(
        state["forecast"],
        state["active_alerts"],
        state["now"],
        services.writer,
        services.logbook,
    )
    return {"active_alerts": active, "new_alerts": new}


def report_needed(state: AgentState, runtime: Runtime[Services]) -> str:
    """Write a report once a day and after a new alert. Otherwise go on to the drift check."""
    if "forecast" not in state:
        due, reason = False, "there is no forecast"
    else:
        due, reason = is_due(state["last_report"], state["new_alerts"], state["now"])
    if not due:
        runtime.context.logbook.decide("weather_report_agent", "no report", "", reason)
    return "weather_report" if due else "drift"


@guarded("weather_report_agent", "the last report")
def weather_report(state: AgentState, services: Services) -> dict:
    _, reason = is_due(state["last_report"], state["new_alerts"], state["now"])
    report = write_report(
        state["forecast"], state["active_alerts"], reason, services.writer, services.logbook
    )
    return {"report": report, "last_report": state["now"].isoformat()}


@guarded("drift_agent", "no drift check in this run")
def drift(state: AgentState, services: Services) -> dict:
    result, rows = run_drift(
        state["models"],
        state["features"],
        state["observations"],
        state["past_forecasts"],
        state["drift"],
        state["now"],
        services,
    )
    return {"drift": result, "drift_rows": rows}


def saved_state(state: AgentState, logbook: Logbook) -> dict:
    """What the next run needs, in a form that can be stored as text."""
    return {
        "run_id": state["run_id"],
        "run_time": state["now"].isoformat(),
        "latest_features": state["features"].index.max().isoformat(),
        "models": {
            metric: {"name": model.model.name, "version": model.version}
            for metric, model in state["models"].items()
            if model is not None
        },
        "active_alerts": state["active_alerts"],
        "last_report": state["last_report"],
        "drift": state["drift"],
        "errors": [failure.component for failure in logbook.failures],
        "seconds": logbook.seconds,
    }


def save_state(state: AgentState, runtime: Runtime[Services]) -> dict:
    """Store the forecasts, the logs and the state for the next run, all at once."""
    services, now = runtime.context, state["now"]
    services.logbook.decide(
        "save_state",
        "state saved" if services.save else "dry run, nothing saved",
        f"{len(services.logbook.failures)} failure(s) in this run",
        "the next run continues from here",
    )
    written = pd.Timestamp.now("UTC").floor("s")
    state_row = {"record": "state", "metric": "all", "target_time": now, "model": "none"}
    state_row |= {"model_version": 0, "forecast": float("nan"), "baseline": float("nan")}
    state_row["state"] = json.dumps(saved_state(state, services.logbook), ensure_ascii=False)
    parts = [pd.DataFrame([state_row])]
    if "ledger" in state:
        parts.insert(0, state["ledger"].assign(record="forecast", state=""))
    ledger = pd.concat(parts, ignore_index=True)
    ledger["target_unix_time"] = (
        ledger["target_time"] - pd.Timestamp(0, tz="UTC")
    ) // pd.Timedelta(seconds=1)
    tables = {
        "forecast_ledger": ledger.assign(
            run_id=state["run_id"], issued_unix_time=int(now.timestamp()), event_time=written
        ),
        **services.logbook.tables(),
    }
    if state["new_alerts"]:
        tables["alerts"] = alert_rows(state["new_alerts"], state["run_id"])
    if "report" in state:
        tables["reports"] = pd.DataFrame(
            [
                {
                    "report_id": f"{now:%Y%m%d%H}-{state['run_id']}",
                    "run_id": state["run_id"],
                    "event_time": written,
                    **state["report"],
                    "alert_ids": ",".join(item["id"] for item in state["active_alerts"]),
                }
            ]
        )
    if "drift_rows" in state and not state["drift_rows"].empty:
        tables["drift_log"] = state["drift_rows"].assign(run_id=state["run_id"], event_time=written)
    if services.save:
        services.store.write(tables)
    return {}


def build_graph():
    return (
        StateGraph(AgentState, context_schema=Services)
        .add_node("load_state", load_state)
        .add_node("forecast_agent", forecast)
        .add_node("alert_agent", alert)
        .add_node("weather_report", weather_report)
        .add_node("drift_agent", drift)
        .add_node("save_state", save_state)
        .add_edge(START, "load_state")
        .add_edge("load_state", "forecast_agent")
        .add_edge("forecast_agent", "alert_agent")
        .add_conditional_edges(
            "alert_agent",
            report_needed,
            {"weather_report": "weather_report", "drift": "drift_agent"},
        )
        .add_edge("weather_report", "drift_agent")
        .add_edge("drift_agent", "save_state")
        .add_edge("save_state", END)
        .compile()
    )
