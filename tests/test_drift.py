from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from aabohawa.agents.drift import recent_errors, run_drift
from aabohawa.agents.logbook import Logbook
from aabohawa.drift import actions
from aabohawa.drift.checks import INPUTS, data_drift, model_drift, normal_limits, psi

NOW = pd.Timestamp("2026-06-01 00:00", tz="UTC")


@pytest.fixture(scope="module")
def training():
    hours = pd.date_range("2025-01-01", "2026-05-20", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(20, 5, (len(hours), len(INPUTS))), index=hours, columns=INPUTS)


def live(shift=None, columns=()):
    hours = pd.date_range(end=NOW, periods=24 * 9, freq="h")
    values = np.random.default_rng(1).normal(20, 5, (len(hours), len(INPUTS)))
    frame = pd.DataFrame(values, index=hours, columns=INPUTS)
    frame[list(columns)] += shift or 0
    return frame


def test_psi_is_zero_for_equal_data_and_grows_with_the_shift():
    values = np.random.default_rng(0).normal(0, 1, 5000)
    assert psi(values, values) == pytest.approx(0)
    assert 0 < psi(values, values + 0.3) < psi(values, values + 1)


def test_psi_works_when_nearly_all_values_are_zero():
    dry, wet = np.zeros(1000), np.r_[np.zeros(500), np.ones(500)]
    assert psi(dry, dry) == pytest.approx(0)
    assert psi(dry, wet) > 0.25


def test_ordinary_week_is_not_drift_and_a_shifted_input_is(training):
    assert not data_drift(training, live(), NOW)["is_drift"].any()
    result = data_drift(training, live(15, ["humidity"]), NOW).set_index("metric")
    assert result.index[result["is_drift"]].tolist() == ["humidity"]
    assert (result["threshold"] >= 0.25).all()


def test_limits_follow_the_normal_variation_of_each_input(training):
    noisy = training.copy()
    weeks = (noisy.index - noisy.index[0]) // pd.Timedelta(days=7)
    noisy["aqi"] += np.random.default_rng(2).normal(0, 10, weeks.max() + 1)[weeks]
    limits = normal_limits(noisy)
    assert limits["aqi"] > 3 * limits["humidity"]


USUAL = {"temperature": {"mae": 1.0, "limit": 1.2}, "precipitation": {"mae": 0.02, "limit": 0.05}}


@pytest.mark.parametrize(
    ("metric", "error", "drift"),
    [
        ("temperature", 1.4, False),
        ("temperature", 1.6, True),
        ("precipitation", 0.15, False),  # 7 times the usual error, but still tiny
        ("precipitation", 0.25, True),
    ],
)
def test_model_drift_thresholds(metric, error, drift):
    result = model_drift({metric: pd.Series([error] * 72)}, USUAL)
    assert result["is_drift"].tolist() == [drift]


def test_model_drift_uses_the_normal_limit_when_it_is_higher():
    usual = {"temperature": {"mae": 1.0, "limit": 2.5}}
    assert not model_drift({"temperature": pd.Series([2.0] * 72)}, usual)["is_drift"].any()


def test_model_drift_waits_for_enough_forecasts():
    assert model_drift({"temperature": pd.Series([9.0] * 23)}, USUAL).empty


def test_recent_errors_use_the_first_forecast_of_each_hour():
    target = NOW - pd.Timedelta(hours=2)
    row = {"record": "forecast", "metric": "temperature", "model": "ridge"}
    ledger = pd.DataFrame(
        [
            {**row, "target_unix_time": int(time.timestamp()), "forecast": value,
             "issued_unix_time": int((NOW - pd.Timedelta(hours=age)).timestamp())}
            for time, value, age in [
                (target, 25.0, 26),
                (target, 99.0, 10),  # a later forecast of the same hour
                (NOW + pd.Timedelta(hours=3), 50.0, 1),  # has not happened yet
            ]
        ]
    )  # fmt: skip
    observations = pd.DataFrame({"temperature": [22.0]}, index=[target])
    errors = recent_errors(ledger, observations.assign(precipitation=0.0), NOW)
    assert errors["temperature"].tolist() == [3.0]


def drift_run(training, features, previous=None, training_result=True, notify=None):
    sent, asked = [], []

    def request(reason):
        asked.append(reason)
        return training_result

    services = SimpleNamespace(
        logbook=Logbook("run"),
        notify=notify or (lambda text: bool(sent.append(text)) or True),
        request_training=request,
    )
    model = SimpleNamespace(
        training_values=training,
        metadata={"training_end": "2026-05-20", "scores": {"mae": 1.0}},
    )
    empty = pd.DataFrame()
    state, rows = run_drift(
        {"temperature": model}, features, empty, empty, previous or {}, NOW, services
    )
    return state, rows, sent, asked


def test_one_drifting_input_is_reported_but_does_not_start_training(training):
    state, rows, sent, asked = drift_run(training, live(15, ["humidity"]))
    assert state["active"] == ["data:humidity"]
    assert len(sent) == 1 and asked == []
    assert rows.set_index("metric").loc["humidity", "action_taken"] == "team alerted"


def test_several_drifting_inputs_start_training_once_a_day(training):
    features = live(15, ["humidity", "aqi", "pressure"])
    state, rows, sent, asked = drift_run(training, features)
    assert len(asked) == 1
    assert state["last_training_request"] == NOW.isoformat()
    assert "training requested" in rows.loc[rows["is_drift"], "action_taken"].iloc[0]

    state, _, sent, asked = drift_run(training, features, previous=state)
    assert asked == [] and sent == []  # already asked, and already reported

    old = {**state, "last_training_request": (NOW - pd.Timedelta(hours=25)).isoformat()}
    assert len(drift_run(training, features, previous=old)[3]) == 1


def test_a_request_that_was_not_sent_does_not_count(training):
    features = live(15, ["humidity", "aqi", "pressure"])
    state, *_ = drift_run(training, features, training_result=False)
    assert state["last_training_request"] is None


def test_quiet_checks_are_logged_once_a_day(training):
    state, rows, *_ = drift_run(training, live())
    assert len(rows) == len(INPUTS)
    assert (rows["action_taken"] == "none").all()
    assert drift_run(training, live(), previous=state)[1].empty


def test_webhook_address_is_never_in_an_error(monkeypatch):
    address = "https://discord.com/api/webhooks/SECRET"
    monkeypatch.setattr(actions, "get_secret", lambda name: address)

    def post(url, **kwargs):
        raise requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(actions.requests, "post", post)
    with pytest.raises(actions.ActionFailed) as error:
        actions.notify_team("hello")
    assert "SECRET" not in str(error.value)


def test_training_is_only_requested_on_github(monkeypatch):
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert actions.request_training("test") is False
