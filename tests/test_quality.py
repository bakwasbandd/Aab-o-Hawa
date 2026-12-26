import importlib.util

import pandas as pd
import pytest

from aabohawa.agents.quality import alert_days, observed_metrics
from aabohawa.config import ROOT
from aabohawa.drift.actions import ActionFailed

QUIET = {
    "aqi": 60.0,
    "temperature": 25.0,
    "precipitation": 0.0,
    "rain_probability": 0.0,
    "humidity": 50.0,
    "uv_index": 3.0,
    "wind_speed": 3.0,
}


def days(count, **bad_days):
    """Quiet days in local time. bad_days gives a metric its value at noon on some days."""
    hours = pd.date_range("2026-01-01", periods=24 * count, freq="h", tz="Asia/Karachi")
    table = pd.DataFrame(QUIET, index=hours)
    for metric, (value, which) in bad_days.items():
        for day in which:
            table.iloc[day * 24 + 12, table.columns.get_loc(metric)] = value
    return table.tz_convert("UTC")


def test_days_are_found_missed_or_false_alarms():
    forecast = days(5, aqi=(120.0, [0, 1, 2]))
    observed = days(5, aqi=(130.0, [0, 1, 4]))
    result = alert_days(forecast, observed).set_index("rule").loc["aqi above 100"]
    assert (result["found"], result["missed"], result["false_alarms"]) == (2, 1, 1)


def test_rain_is_judged_by_whether_it_rained():
    forecast = days(3, rain_probability=(0.8, [0, 1]))
    observed = observed_metrics(days(3, precipitation=(0.2, [0])))
    result = alert_days(forecast, observed).set_index("rule").loc["rain_probability at least 50"]
    assert (result["found"], result["missed"], result["false_alarms"]) == (1, 0, 1)


def test_unfinished_days_do_not_count():
    forecast = days(2, aqi=(120.0, [0, 1]))
    observed = days(2).iloc[: 24 + 15]  # the second day is still going on
    result = alert_days(forecast, observed).set_index("rule").loc["aqi above 100"]
    assert (result["found"], result["missed"], result["false_alarms"]) == (0, 0, 1)


@pytest.fixture
def script():
    path = ROOT / "pipelines" / "try_drift_actions.py"
    spec = importlib.util.spec_from_file_location("try_drift_actions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fails(text):
    raise ActionFailed("HTTP 403")


@pytest.mark.parametrize(
    ("notify", "request_training", "code"),
    [
        (lambda text: True, lambda text: True, 0),
        (lambda text: False, lambda text: True, 1),
        (lambda text: True, fails, 1),
    ],
)
def test_drift_test_fails_unless_both_actions_work(
    monkeypatch, script, notify, request_training, code
):
    monkeypatch.setattr(script, "notify_team", notify)
    monkeypatch.setattr(script, "request_training", request_training)
    assert script.main() == code
    assert script.TEXT.startswith("TEST")
