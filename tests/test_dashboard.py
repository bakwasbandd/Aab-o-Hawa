"""The dashboard: its calculations, and every page with good, missing and old data."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import dial_view
import look
import metrics
import shape
import tables
from aabohawa.config import ROOT
from aabohawa.training.evaluate import SERVED_METRICS

DASHBOARD = ROOT / "dashboard"
NOW = pd.Timestamp.now("UTC")
HOUR = NOW.floor("h")
VALUES = {
    "aqi": 120.0,
    "temperature": 30.0,
    "precipitation": 0.4,
    "rain_probability": 0.6,
    "humidity": 70.0,
    "uv_index": 5.0,
    "wind_speed": 5.0,
    "wind_direction": 225.0,
}
UNSAFE = "<script>alert(1)</script>"


def alert(alert_id="poor_air-1", severity="advisory", ends_in=6):
    return {
        "id": alert_id,
        "hazard": "poor_air",
        "title": "Poor air quality",
        "severity": severity,
        "window_start": HOUR.isoformat(),
        "window_end": (HOUR + pd.Timedelta(hours=ends_in)).isoformat(),
        "peak_value": 120.0,
        "unit": "AQI",
        "rule": "aqi above 100",
        "messages": {
            "general_public": f"Public advice {UNSAFE}",
            "sensitive_groups": "Sensitive advice",
            "outdoor_workers": "Worker advice",
        },
        "written_by": "template",
    }


def ledger(run_id="run2", issued=HOUR, add=0.0):
    hours = pd.date_range(issued + shape.HOUR, periods=24, freq="h")
    parts = [
        pd.DataFrame(
            {
                "metric": metric,
                "target_time": hours,
                "forecast": value + add,
                "baseline": value,
                "model": "ridge",
                "model_version": 1,
                "record": "forecast",
                "state": "",
            }
        )
        for metric, value in VALUES.items()
    ]
    state = {
        "run_id": run_id,
        "models": {name: {"name": "ridge", "version": 1} for name in SERVED_METRICS},
        "active_alerts": [alert()],
        "seconds": {"forecast_agent": 1.5},
    }
    row = {"record": "state", "metric": "all", "target_time": issued, "state": json.dumps(state)}
    table = pd.concat([*parts, pd.DataFrame([row])], ignore_index=True)
    return table.assign(
        run_id=run_id,
        issued_unix_time=int(issued.timestamp()),
        event_time=issued + pd.Timedelta(minutes=20),
    )


def observations(days=12):
    hours = pd.date_range(end=HOUR, periods=24 * days, freq="h")
    frame = pd.DataFrame({"event_time": hours})
    rng = np.random.default_rng(0)
    for column in tables.OBSERVATION_COLUMNS[1:]:
        if column.endswith("_source"):
            frame[column] = "openmeteo"
        else:
            frame[column] = VALUES.get(column, 10.0) * rng.uniform(0.8, 1.2, len(hours))
    return frame


def good_tables() -> dict[str, pd.DataFrame]:
    run = {"run_id": "run2", "event_time": NOW}
    agents = ["load_state", "forecast_agent", "alert_agent", "drift_agent", "save_state"]
    scores = {"hours": 4320, "mae": 1.0, "r2": 0.5, "brier": 0.1, "angular_error": 20.0}
    models = {"ridge": 1.0, "random_forest": 1.1, "baseline": 2.0, "sarimax": 1.5, "lstm": 1.6}
    explained = [name for m in metrics.METRICS.values() for name in m.explained_as]
    return {
        "observations": observations(),
        "forecast_ledger": pd.concat(
            [ledger("run1", HOUR - pd.Timedelta(hours=30), add=1.0), ledger()], ignore_index=True
        ),
        "agent_decisions": pd.DataFrame(
            [
                {**run, "step": i, "agent": name, "decision": f"did {name}", "reason": UNSAFE}
                for i, name in enumerate(agents)
            ]
        ),
        "agent_calls": pd.DataFrame(
            [
                {**run, "step": i, "agent": "alert_agent", "model": "some-model"}
                | {"prompt": "p", "response": "r", "latency_seconds": 1.2, "status": status}
                for i, status in enumerate(["invalid: InvalidAnswer: headline is empty", "ok"])
            ]
        ),
        "alerts": pd.DataFrame(
            [
                {**run, "audience": name, "severity": "advisory", "message": text, "rule": "r"}
                for name, text in alert()["messages"].items()
            ]
        ),
        "reports": pd.DataFrame(
            [
                {**run, "headline": f"Headline {i}", "summary": UNSAFE, "outlook": "o"}
                | {"advice": "a", "written_by": "template"}
                for i in range(2)
            ]
        ),
        "drift_log": pd.DataFrame(
            [
                {**run, "metric": name, "drift_type": kind, "score": score, "threshold": 1.0}
                | {"is_drift": score > 1, "ks_statistic": 0.1, "action_taken": "none"}
                for name, kind, score in [("aqi", "data", 1.4), ("o3", "data", 0.2)]
                + [("aqi", "model", 0.5)]
            ]
        ),
        "failures": pd.DataFrame(
            [
                {**run, "component": "aqicn", "error_type": "ApiError", "message": text}
                | {"fallback_used": "stored values"}
                for text in ("TEST: made up", "HTTP 500")
            ]
        ),
        "model_metrics": pd.DataFrame(
            [
                {"run_id": training, "event_time": NOW - pd.Timedelta(days=age), **scores}
                | {"metric": metric, "model": model, "rmse": rmse, "in_use": model == "ridge"}
                | {"validation_start": NOW - pd.Timedelta(days=181), "validation_end": NOW}
                for training, age in (("t1", 1), ("t2", 0))
                for metric in SERVED_METRICS
                for model, rmse in models.items()
            ]
        ),
        "explanations": pd.DataFrame(
            [
                {**run, "metric": metric, "model": "ridge", "kind": kind, "target_unix_time": time}
                | {"importance_rank": rank, "feature": feature, "contribution": 2.0 - rank}
                | {"feature_value": 1.0}
                for metric in explained
                for kind, time in [("global", 0), ("forecast", int(HOUR.timestamp()))]
                for rank, feature in enumerate(["aqi_mean_6h", "hour_sin", "uv_index"], 1)
            ]
        ),
    }


# --- Calculations ---


def test_newest_forecast_uses_the_last_run_and_the_units_shown():
    table = shape.newest_forecast(good_tables()["forecast_ledger"])
    assert len(table) == 24
    assert table.attrs["run_id"] == "run2"
    assert table["rain_probability"].iloc[0] == pytest.approx(60)  # stored as 0.6
    assert table["wind_speed"].iloc[0] == pytest.approx(18)  # stored as 5 m/s
    assert table["heat_index"].iloc[0] > 30


def test_past_forecasts_use_the_first_forecast_of_each_hour():
    data = good_tables()
    past = shape.past_forecasts(
        data["forecast_ledger"], shape.observed(data["observations"]), "temperature"
    )
    # The first run was 30 hours ago, so all of its 24 hours have passed.
    assert len(past) == 24
    assert (past["forecast"] == 31).all()
    late = ledger("late", HOUR - pd.Timedelta(hours=20), add=9.0)
    both = pd.concat([data["forecast_ledger"], late])
    again = shape.past_forecasts(both, shape.observed(data["observations"]), "temperature")
    assert (again.loc[past.index, "forecast"] == 31).all()


def test_direction_errors_go_around_the_circle():
    table = pd.DataFrame({"forecast": [350.0], "baseline": [90.0], "observed": [10.0]})
    assert shape.average_errors(table, "wind_direction") == (20.0, 80.0)


def test_alerts_that_are_over_or_repeated_are_not_shown():
    old = alert("old", ends_in=-3)
    states = {"r": {"active_alerts": [old, alert("a"), alert("a"), alert("b", "warning")]}}
    assert [item["id"] for item in shape.active_alerts(states, NOW)] == ["b", "a"]


def test_a_failed_call_is_shown_as_a_fallback():
    data = good_tables()
    (run,) = shape.agent_runs(data["agent_decisions"], data["agent_calls"], data["forecast_ledger"])
    steps = {step["name"]: step for step in run["steps"]}
    assert [name for name, step in steps.items() if step["fallback"]] == ["Alert Agent"]
    assert steps["Forecast Agent"]["seconds"] == 1.5


def test_sun_height_in_karachi():
    # Noon is at about 12:30 local time. It is 88.6° high in June, and 41.7° in December.
    moments = pd.DatetimeIndex(["2026-06-21 07:33", "2026-12-21 07:30", "2026-12-21 19:30"])
    june, december, night = shape.sun_height(moments.tz_localize("UTC"), 24.86, 67.01)
    assert june == pytest.approx(88.6, abs=1)
    assert december == pytest.approx(41.7, abs=1)
    assert night < -80


def test_every_input_of_the_models_has_a_readable_name():
    assert metrics.input_label("aqi_mean_6h") == "AQI, average of 6 h"
    assert metrics.input_label("wind_u_change_24h") == "West–east wind, change in 24 h"
    assert metrics.input_label("hour_sin") == "Hour of the day (cycle)"
    assert metrics.input_label("pm2_5") == "PM2.5"
    assert metrics.input_label("precipitation 1 h before") == "Rain, 1 h earlier"


@pytest.mark.parametrize(
    ("value", "name"),
    [(50, "Good"), (50.6, "Moderate"), (101, "Unhealthy for sensitive groups"), (999, "Hazardous")],
)
def test_aqi_categories(value, name):
    assert metrics.aqi_category(value)[0] == name


def test_dial_marks_hours_that_have_passed():
    table = shape.newest_forecast(ledger(issued=HOUR - pd.Timedelta(hours=5)))
    data = dial_view.dial_data(table, NOW)
    assert [point["past"] for point in data["points"]] == [True] * 4 + [False] * 20
    assert data["start"] == 4
    assert data["startLabel"] == "now"
    assert sorted(point["hour"] for point in data["points"]) == list(range(24))
    json.dumps(data)  # it is sent to the browser as JSON


def test_status_says_when_the_forecast_is_old():
    assert not look.is_stale(NOW - pd.Timedelta(hours=1), NOW)
    assert look.is_stale(NOW - pd.Timedelta(hours=4), NOW)
    assert look.is_stale(None, NOW)


# --- Reading, and the last good copy ---


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_tables_are_read_again_only_when_they_are_old():
    clock, reads = Clock(), []
    source = tables.LastGood(object, {"a": lambda store: reads.append(1) or "x"}, 600, clock)
    source.get()
    source.get()
    assert len(reads) == 1
    clock.now = 601
    source.get()
    assert len(reads) == 2


def test_last_good_copy_is_kept_when_reading_fails():
    clock, broken = Clock(), []

    def read(store):
        if broken:
            raise ConnectionError("down")
        return pd.DataFrame({"value": [1]})

    source = tables.LastGood(object, {"a": read}, 600, clock)
    first = source.get()
    assert first.failed == []

    broken.append(True)
    clock.now = 601
    second = source.get()
    assert second.failed == ["a"]
    assert second.read_at == first.read_at
    pd.testing.assert_frame_equal(second["a"], first["a"])

    # It tries again after a minute, not after the usual ten.
    broken.clear()
    clock.now = 601 + tables.RETRY_SECONDS
    assert source.get().failed == []


def test_every_refresh_signs_in_again():
    clock, stores = Clock(), []
    source = tables.LastGood(lambda: stores.append(1), {"a": lambda store: 1}, 600, clock)
    source.get()
    clock.now = 601
    source.get()
    assert len(stores) == 2


def test_a_failed_sign_in_gives_empty_tables_and_no_error():
    def open_store():
        raise ConnectionError("down")

    source = tables.LastGood(open_store, tables.LIVE, 600)
    result = source.get()
    assert set(result.failed) == set(tables.LIVE)
    assert result["forecast_ledger"].empty


# --- Pages ---


class Ready:
    """Stands in for LastGood, with tables that are already there."""

    is_due = False

    def __init__(self, frames, failed=()):
        self.tables = tables.Tables(frames, NOW, list(failed))

    def get(self):
        return self.tables


def open_page(monkeypatch, name, frames, **values):
    monkeypatch.setattr(st, "page_link", lambda *args, **kwargs: None)  # needs the whole app
    page = AppTest.from_file(str(DASHBOARD / "views" / f"{name}.py"), default_timeout=30)
    ready = Ready(frames).get()
    page.session_state["tables"] = ready
    page.session_state["forecast"] = shape.newest_forecast(ready["forecast_ledger"])
    page.session_state["now"] = NOW
    page.session_state["history"] = Ready({"observations": ready["observations"]})
    return page.run()


PAGES = [path.stem for path in sorted((DASHBOARD / "views").glob("*.py"))]


@pytest.mark.parametrize("name", PAGES)
def test_page_opens_with_data(monkeypatch, name):
    page = open_page(monkeypatch, name, good_tables())
    assert not page.exception


@pytest.mark.parametrize("name", PAGES)
def test_page_opens_without_any_data(monkeypatch, name):
    page = open_page(monkeypatch, name, {})
    assert not page.exception


@pytest.mark.parametrize("name", ["forecast", "explorer", "models"])
def test_every_metric_can_be_chosen(monkeypatch, name):
    page = open_page(monkeypatch, name, good_tables())
    for metric in metrics.METRICS:
        page.selectbox[0].set_value(metric).run()
        assert not page.exception, metric


def test_whole_app_opens_and_says_that_old_data_is_shown(monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(tables, "live_tables", lambda: Ready(good_tables(), failed=["alerts"]))
    page = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=30).run()
    st.cache_resource.clear()
    assert not page.exception
    assert "last good data" in " ".join(item.proto.body for item in page.get("html"))


def test_texts_from_the_tables_are_escaped(monkeypatch):
    shown = []
    monkeypatch.setattr(st, "html", lambda body, **kwargs: shown.append(str(body)))
    look.alert_card(alert(), alert()["messages"]["general_public"])
    data = good_tables()
    look.newspaper(data["reports"].iloc[0].to_dict())
    look.timeline(
        shape.agent_runs(data["agent_decisions"], data["agent_calls"], data["forecast_ledger"])
    )
    assert len(shown) == 3
    for body in shown:
        assert "<script" not in body
        assert "&lt;script" in body


def test_visitors_cannot_start_training_or_llm_calls():
    """The dashboard must not even load the code that could do it."""
    for path in DASHBOARD.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            names += [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert not name.startswith(
                    ("aabohawa.agents", "aabohawa.drift", "aabohawa.store.model_registry")
                ), f"{path.name} loads {name}"
        assert ".write(" not in source.replace("st.write(", ""), path.name


def test_dashboard_versions_match_the_rest_of_the_project():
    def pins(path: Path) -> dict[str, str]:
        lines = path.read_text(encoding="utf-8").splitlines()
        return dict(line.split("==") for line in lines if "==" in line)

    project, dashboard = pins(ROOT / "requirements.txt"), pins(DASHBOARD / "requirements.txt")
    for name in dashboard.keys() & project.keys():
        assert dashboard[name] == project[name], name
