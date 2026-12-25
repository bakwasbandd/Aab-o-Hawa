from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from aabohawa.ingest import sources
from aabohawa.ingest.http import ApiError

LATEST = pd.Timestamp("2026-01-02 10:00", tz="UTC")


@pytest.fixture
def api(monkeypatch):
    """Replace the network with a fixed answer."""
    monkeypatch.setattr(sources, "require_secret", lambda name: "x")

    def answer(body):
        monkeypatch.setattr(sources, "get_json", lambda *args, **kwargs: body)

    return answer


def test_open_meteo_drops_hours_that_have_not_happened(api):
    times = pd.date_range("2026-01-02", periods=24, freq="h")
    names = ["temperature_2m", "relative_humidity_2m"]
    api(
        {"hourly": {"time": list(times.strftime("%Y-%m-%dT%H:%M")), **{n: [1] * 24 for n in names}}}
    )
    frame = sources.fetch_weather(LATEST - timedelta(hours=3), LATEST, historical=False)
    assert frame.index[-1] == LATEST
    assert len(frame) == 4
    assert "temperature_openmeteo" in frame


@pytest.mark.parametrize(
    ("minute_offset", "expected"),
    [(-5, LATEST), (17, LATEST), (50, LATEST), (-50, LATEST - timedelta(hours=1))],
)
def test_live_reading_goes_to_the_nearest_complete_hour(minute_offset, expected):
    observed = (LATEST + timedelta(minutes=minute_offset)).to_pydatetime()
    assert sources.single_reading({"a": 1}, observed, LATEST).index[0] == expected


def test_openweather_without_a_rain_field_means_no_rain(api):
    body = {
        "dt": int(LATEST.timestamp()),
        "main": {"temp": 20, "humidity": 50, "pressure": 1010},
        "wind": {"speed": 3, "deg": 90},
        "clouds": {"all": 0},
    }
    api(body)
    assert sources.fetch_openweather_weather(LATEST)["precipitation_openweather"].iloc[0] == 0
    api({**body, "rain": {"1h": 2.5}})
    assert sources.fetch_openweather_weather(LATEST)["precipitation_openweather"].iloc[0] == 2.5


def test_openweather_negative_values_are_missing(api):
    components = dict.fromkeys(sources.OPENWEATHER_POLLUTANTS, 5.0) | {"pm10": -9999}
    api({"list": [{"dt": int(LATEST.timestamp()), "components": components}]})
    frame = sources.fetch_openweather_pollution(LATEST, LATEST)
    assert frame["pm10_openweather"].isna().all()
    assert frame["pm2_5_openweather"].iloc[0] == 5


def aqicn_body(geo=(24.86, 67.01), age_hours=1):
    return {
        "status": "ok",
        "data": {
            "aqi": 120,
            "idx": 1,
            "city": {"name": "Test", "geo": list(geo)},
            "time": {"iso": (datetime.now(UTC) - timedelta(hours=age_hours)).isoformat()},
            "iaqi": {"pm25": {"v": 120}},
        },
    }


def test_aqicn_accepts_a_fresh_local_station(api):
    api(aqicn_body())
    assert sources.read_aqicn_station()["aqi"] == 120


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (aqicn_body(geo=(31.2, 121.4)), "too far"),
        (aqicn_body(age_hours=48), "stale"),
        ({"status": "error", "data": "Invalid key"}, "Invalid key"),
    ],
)
def test_aqicn_rejects_unusable_answers(api, body, reason):
    api(body)
    with pytest.raises(ApiError, match=reason):
        sources.read_aqicn_station()
