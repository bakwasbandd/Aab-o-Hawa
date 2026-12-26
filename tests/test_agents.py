import json

import numpy as np
import pandas as pd
import pytest
import requests

from aabohawa.agents import llm
from aabohawa.agents.alert import (
    AUDIENCES,
    HAZARDS,
    find_hazards,
    run_alerts,
    template_message,
    update_alerts,
)
from aabohawa.agents.forecast import FALLBACK, make_forecast
from aabohawa.agents.graph import Services, build_graph
from aabohawa.agents.llm import Writer, numbers_in
from aabohawa.agents.logbook import Logbook
from aabohawa.agents.report import (
    SECTIONS,
    check_report,
    is_due,
    make_facts,
    template_report,
)
from aabohawa.feature_pipeline import process_hours
from aabohawa.features.heat_index import heat_index
from aabohawa.store.model_registry import RegisteredModel
from aabohawa.training.evaluate import SERVED_METRICS
from aabohawa.training.models import Baseline

NOW = pd.Timestamp("2026-01-20 23:00", tz="UTC")
QUIET = {
    "aqi": 60.0,
    "temperature": 25.0,
    "precipitation": 0.0,
    "rain_probability": 5.0,
    "humidity": 50.0,
    "uv_index": 3.0,
    "wind_speed": 3.0,
    "wind_kmh": 11.0,
    "wind_direction": 270.0,
    "heat_index": 25.0,
}


def forecast_table(start=NOW, **changes):
    """24 quiet hours. A change is (first hour, last hour, value)."""
    hours = pd.date_range(start + pd.Timedelta(hours=1), periods=24, freq="h")
    table = pd.DataFrame(QUIET, index=hours)
    for column, (first, last, value) in changes.items():
        table.iloc[first : last + 1, table.columns.get_loc(column)] = value
    return table


def writer(enabled=False):
    logbook = Logbook("run")
    return Writer(logbook, enabled=enabled), logbook


# --- Alert rules ---


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("aqi", 100, None),
        ("aqi", 101, ("poor_air", "advisory")),
        ("aqi", 151, ("poor_air", "warning")),
        ("aqi", 201, ("poor_air", "severe")),
        ("temperature", 37.9, None),
        ("temperature", 38, ("heat", "advisory")),
        ("temperature", 42, ("heat", "warning")),
        ("temperature", 10, ("cold", "advisory")),
        ("rain_probability", 49, None),
        ("rain_probability", 50, ("rain", "advisory")),
        ("precipitation", 7.6, ("rain", "warning")),
        ("heat_index", 39.4, ("humid_heat", "advisory")),
        ("heat_index", 41, ("humid_heat", "warning")),
        ("humidity", 15, ("dry_air", "advisory")),
        ("uv_index", 6, ("strong_sun", "advisory")),
        ("uv_index", 8, ("strong_sun", "warning")),
        ("uv_index", 11, ("strong_sun", "severe")),
        ("wind_kmh", 40, ("strong_wind", "advisory")),
        ("wind_kmh", 60, ("strong_wind", "warning")),
    ],
)
def test_alert_rules(column, value, expected):
    alerts = find_hazards(forecast_table(**{column: (5, 7, value)}))
    found = [(alert["hazard"], alert["severity"]) for alert in alerts]
    assert found == ([expected] if expected else [])


def test_every_metric_can_raise_an_alert():
    hazards = {
        "aqi": 101, "temperature": 38, "rain_probability": 50, "humidity": 15,
        "uv_index": 6, "wind_kmh": 40,
    }  # fmt: skip
    metrics = set()
    for column, value in hazards.items():
        metrics |= {a["metric"] for a in find_hazards(forecast_table(**{column: (1, 2, value)}))}
    assert metrics == {
        "aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"
    }  # fmt: skip


def test_window_peak_and_highest_severity():
    table = forecast_table(aqi=(3, 8, 120.0))
    table.iloc[5, table.columns.get_loc("aqi")] = 160.4
    (alert,) = find_hazards(table)
    assert alert["severity"] == "warning"
    assert alert["peak_value"] == 160
    assert pd.Timestamp(alert["window_start"]) == table.index[3]
    assert pd.Timestamp(alert["window_end"]) == table.index[8]


def test_separate_windows_are_separate_alerts():
    table = forecast_table(aqi=(1, 3, 120.0))
    table.iloc[5, table.columns.get_loc("aqi")] = 120.0  # one quiet hour: the same alert
    table.iloc[15:17, table.columns.get_loc("aqi")] = 120.0
    assert len(find_hazards(table)) == 2


def test_the_same_alert_is_not_sent_again_but_a_worse_one_is():
    first = find_hazards(forecast_table(aqi=(5, 20, 120.0)))
    active, new, _ = update_alerts(first, [], NOW)
    assert len(new) == 1

    # An hour later the window has moved with the forecast.
    later = NOW + pd.Timedelta(hours=1)
    again = find_hazards(forecast_table(later, aqi=(4, 21, 125.0)))
    active, new, _ = update_alerts(again, active, later)
    assert new == []
    assert active[0]["id"] == first[0]["id"]

    worse = find_hazards(forecast_table(later, aqi=(4, 21, 155.0)))
    active, new, _ = update_alerts(worse, active, later)
    assert [alert["severity"] for alert in new] == ["warning"]


def test_an_alert_whose_window_splits_in_two_stays_one_alert():
    first = find_hazards(forecast_table(aqi=(5, 20, 120.0)))
    active, _, _ = update_alerts(first, [], NOW)
    table = forecast_table(aqi=(5, 20, 120.0))
    table.iloc[10:14, table.columns.get_loc("aqi")] = 95.0
    split = find_hazards(table)
    assert len(split) == 2

    active, new, withdrawn = update_alerts(split, active, NOW)
    assert (new, withdrawn) == ([], [])
    assert [alert["id"] for alert in active] == [first[0]["id"]]
    assert active[0]["window_end"] == split[1]["window_end"]


def test_alert_that_leaves_the_forecast_is_withdrawn():
    active, _, _ = update_alerts(find_hazards(forecast_table(aqi=(5, 20, 120.0))), [], NOW)
    active, new, withdrawn = update_alerts([], active, NOW)
    assert (active, new) == ([], [])
    assert len(withdrawn) == 1


def test_heat_index_matches_the_published_chart():
    # US National Weather Service chart: 90 °F with 70% humidity feels like 105-106 °F.
    result = heat_index(pd.Series([32.222]), pd.Series([70.0])).iloc[0]
    assert result * 9 / 5 + 32 == pytest.approx(105.9, abs=0.5)
    assert heat_index(pd.Series([20.0]), pd.Series([90.0])).iloc[0] == 20.0


# --- Text checks and fallbacks ---


def test_numbers_are_compared_by_value_and_names_are_ignored():
    assert numbers_in("AQI 120.0 at 18:00, PM2.5 and PM10 are high") == {"120", "18:00"}


FACTS = {"peak": "120 AQI", "when": "18:00 to 23:00"}
SCHEMA = llm.text_schema(["message"])


def use_llm(monkeypatch, *answers):
    """Answer the LLM calls with these texts or exceptions. Return the models that were asked."""
    asked = []

    def request(self, model, prompt, schema):
        answer = answers[len(asked)]
        asked.append(model)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps({"message": answer})

    monkeypatch.setattr(Writer, "_request", request)
    return asked


def write(writer):
    return writer.write(
        "agent",
        "Write.",
        FACTS,
        SCHEMA,
        lambda answer: llm.check_texts(answer, FACTS),
        lambda: {"message": "from the template"},
    )


def test_good_answer_is_used_and_logged(monkeypatch):
    use_llm(monkeypatch, "AQI reaches 120 from 18:00.")
    subject, logbook = writer(enabled=True)
    answer, author = write(subject)
    assert answer["message"] == "AQI reaches 120 from 18:00."
    assert author == "openai/gpt-oss-120b"
    (call,) = logbook.calls
    assert call["status"] == "ok"
    assert "120 AQI" in call["prompt"] and "18:00" in call["response"]
    assert call["latency_seconds"] >= 0
    assert logbook.failures == []


def test_second_model_is_used_after_two_failures(monkeypatch):
    asked = use_llm(monkeypatch, requests.Timeout("slow"), requests.Timeout("slow"), "Up to 120.")
    subject, logbook = writer(enabled=True)
    _, author = write(subject)
    assert asked == ["openai/gpt-oss-120b"] * 2 + ["openai/gpt-oss-20b"]
    assert author == "openai/gpt-oss-20b"
    # Failed calls are in both logs, and each has its own row.
    assert [call["status"].split(":")[0] for call in logbook.calls] == ["failed", "failed", "ok"]
    assert len({failure.component for failure in logbook.failures}) == 2


@pytest.mark.parametrize("bad", ["Up to 999.", "", "Starts at 6 pm."])
def test_answers_with_invented_numbers_or_no_text_are_rejected(monkeypatch, bad):
    use_llm(monkeypatch, bad, bad, bad)
    subject, logbook = writer(enabled=True)
    answer, author = write(subject)
    assert (answer["message"], author) == ("from the template", "template")
    assert all(call["status"].startswith("invalid") for call in logbook.calls)


def test_template_is_used_without_calls_when_the_llm_is_off(monkeypatch):
    asked = use_llm(monkeypatch)
    subject, logbook = writer(enabled=False)
    assert write(subject)[1] == "template"
    assert asked == [] and logbook.calls == [] and logbook.failures == []


def test_api_key_never_reaches_the_logs(monkeypatch):
    monkeypatch.setattr(llm, "get_secret", lambda name: "SECRET-KEY")

    def post(url, headers, **kwargs):
        raise requests.ConnectionError("no route to host")

    monkeypatch.setattr(llm.requests, "post", post)
    subject, logbook = writer(enabled=True)
    write(subject)
    assert len(logbook.calls) == 3
    assert "SECRET-KEY" not in str(logbook)


@pytest.mark.parametrize("hazard", HAZARDS)
def test_templates_pass_the_same_checks(hazard):
    bad = {
        "poor_air": ("aqi", 130.0), "heat": ("temperature", 39.0), "cold": ("temperature", 8.0),
        "rain": ("rain_probability", 80.0), "humid_heat": ("heat_index", 42.0),
        "dry_air": ("humidity", 9.0), "strong_sun": ("uv_index", 9.0),
        "strong_wind": ("wind_kmh", 45.0),
    }[hazard]  # fmt: skip
    table = forecast_table(**{bad[0]: (5, 9, bad[1])})
    (alert,) = find_hazards(table)
    for audience in AUDIENCES:
        message = template_message(alert, audience)
        assert alert["title"] in message
        assert f"{alert['peak_value']:g}" in message
    facts = make_facts(table, [alert])
    llm.check_texts(template_report(facts), facts)


def test_times_in_the_facts_always_have_their_day():
    facts = make_facts(forecast_table(), [])
    assert facts["temperature"]["lowest_at"].endswith(("Wednesday", "Thursday"))
    assert " on " in facts["period"] and " on " in facts["wind"]["at"]


def test_report_advice_must_say_who_it_is_for():
    table = forecast_table(aqi=(5, 9, 130.0))
    facts = make_facts(table, find_hazards(table))
    report = dict.fromkeys(SECTIONS, "Text.")
    with pytest.raises(llm.InvalidAnswer, match="sensitive groups and outdoor workers"):
        check_report({**report, "advice": "Stay indoors where possible."}, facts)
    named = "Sensitive groups should stay indoors. Outdoor workers should wear a mask."
    check_report({**report, "advice": named}, facts)
    check_report(report, make_facts(forecast_table(), []))  # nothing to name without an alert


def test_new_alerts_get_a_message_for_each_audience():
    subject, logbook = writer()
    active, new = run_alerts(forecast_table(aqi=(5, 20, 120.0)), [], NOW, subject, logbook)
    assert set(new[0]["messages"]) == set(AUDIENCES)
    assert all(new[0]["messages"].values())
    assert active == new
    assert logbook.decisions[0]["agent"] == "alert_agent"


# --- Report timing ---


def test_report_is_daily_and_after_new_alerts():
    morning = pd.Timestamp("2026-01-20 02:00", tz="UTC")  # 07:00 in Karachi
    yesterday = (morning - pd.Timedelta(hours=20)).isoformat()
    assert is_due(None, [], morning)[0]
    assert is_due(yesterday, [], morning)[0]
    assert not is_due(yesterday, [], morning - pd.Timedelta(hours=3))[0]  # 04:00: too early
    assert not is_due(morning.isoformat(), [], morning + pd.Timedelta(hours=5))[0]
    assert is_due(morning.isoformat(), [{"id": "x"}], morning + pd.Timedelta(hours=1))[0]


# --- Forecast Agent ---


@pytest.fixture
def stored(sources):
    nothing = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    observations, features = process_hours([sources], nothing, sources.index)
    return features, observations


def registered(model=None, version=3):
    metadata = {
        "training_end": "2026-01-10T00:00:00+00:00",
        "scores": {"mae": 1.0},
        "usual_error": {"mae": 1.0, "limit": 2.0},
    }
    return RegisteredModel(model or Baseline(), metadata, version, pd.DataFrame())


class Broken(Baseline):
    name = "broken"

    def predict(self, features, hours):
        raise ValueError("bad model")


def models(**changes):
    return {metric: registered() for metric in SERVED_METRICS} | changes


def test_forecast_covers_the_next_24_hours(stored):
    features, _ = stored
    table, ledger = make_forecast(models(), features, NOW, Logbook("run"))
    assert table.index[0] == NOW + pd.Timedelta(hours=1)
    assert table.index[-1] == NOW + pd.Timedelta(hours=24)
    assert len(ledger) == 24 * len(SERVED_METRICS)
    assert ledger["forecast"].notna().all()
    # The value for an hour comes from the same hour a day before.
    assert (
        table["temperature"].iloc[0]
        == features["temperature"].loc[table.index[0] - pd.Timedelta(days=1)]
    )


def test_broken_or_missing_model_falls_back_to_the_baseline(stored):
    features, _ = stored
    logbook = Logbook("run")
    changed = models(aqi=registered(Broken()), humidity=None)
    table, ledger = make_forecast(changed, features, NOW, logbook)
    used = ledger.groupby("metric")["model"].unique().map(list)
    assert used["aqi"] == used["humidity"] == [FALLBACK]
    assert used["temperature"] == ["baseline"]
    assert table["aqi"].notna().all()
    assert [failure.component for failure in logbook.failures] == ["forecast_agent/aqi"]


def test_old_data_uses_the_newest_day_available(stored):
    features, _ = stored
    later = NOW + pd.Timedelta(hours=5)
    table, ledger = make_forecast(models(), features, later, Logbook("run"))
    fallback = ledger[ledger["metric"] == "temperature"]["model"] == FALLBACK
    assert fallback.sum() == 5
    assert table["temperature"].notna().all()


# --- The whole graph ---


class FakeStore:
    def __init__(self, features, observations):
        self.tables = {"features_hourly": features, "raw_observations": observations}
        self.written = {}

    def read_hours(self, name, start, end=None):
        return self.tables[name].loc[start:end]

    def read_since(self, name, column, start):
        table = self.written.get(name, pd.DataFrame())
        return table if table.empty else table[table[column] >= start.timestamp()]

    def write(self, tables):
        for name, table in tables.items():
            old = self.written.get(name)
            self.written[name] = table if old is None else pd.concat([old, table])


class FakeRegistry:
    def current(self, metric):
        model = registered()
        rng = np.random.default_rng(0)
        hours = pd.date_range("2025-01-01", periods=5000, freq="h", tz="UTC")
        from aabohawa.drift.checks import INPUTS

        model.training_values = pd.DataFrame(
            rng.normal(20, 5, (5000, len(INPUTS))), index=hours, columns=INPUTS
        )
        return model


def run_graph(store, now=NOW, run_id="run1", registry=None, **changes):
    logbook = Logbook(run_id)
    services = Services(
        store=store,
        registry=registry or FakeRegistry(),
        writer=Writer(logbook, enabled=False),
        logbook=logbook,
        notify=lambda text: False,
        request_training=lambda reason: False,
        **changes,
    )
    return build_graph().invoke({"run_id": run_id, "now": now}, context=services), logbook


def test_graph_runs_without_the_llm_and_stores_everything(stored):
    store = FakeStore(*stored)
    result, _ = run_graph(store)
    assert set(result["report"]) == {*SECTIONS, "written_by"}
    ledger = store.written["forecast_ledger"]
    assert (ledger["record"] == "forecast").sum() == 24 * len(SERVED_METRICS)
    assert (ledger["record"] == "state").sum() == 1
    agents = set(store.written["agent_decisions"]["agent"])
    assert {"forecast_agent", "alert_agent", "weather_report_agent", "drift_agent"} <= agents
    key = ["run_id", "record", "metric", "target_unix_time"]
    assert not ledger.duplicated(key).any()


def test_next_run_continues_from_the_saved_state(stored):
    store = FakeStore(*stored)
    run_graph(store)
    result, logbook = run_graph(store, NOW, "run2")
    assert result["previous"]["run_id"] == "run1"
    assert result["new_alerts"] == []  # the alerts of the first run are not sent again
    assert "report" not in result
    reasons = [d["reason"] for d in logbook.decisions if d["agent"] == "weather_report_agent"]
    assert reasons == ["today's report is already written, and there is no new alert"]


def test_graph_survives_a_registry_that_is_down(stored):
    class Down:
        def current(self, metric):
            raise ConnectionError("registry is down")

    store = FakeStore(*stored)
    result, _ = run_graph(store, registry=Down())
    assert result["forecast"]["aqi"].notna().all()
    assert (store.written["forecast_ledger"]["model"].iloc[:-1] == FALLBACK).all()
    assert len(store.written["failures"]) == len(SERVED_METRICS)


def test_dry_run_stores_nothing(stored):
    store = FakeStore(*stored)
    run_graph(store, save=False)
    assert store.written == {}
