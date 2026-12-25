import numpy as np
import pandas as pd

from aabohawa.ingest.fuse import add_canonical, align, keep_stored_values, source_columns

HOURS = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")


def test_align_gives_one_row_per_hour_and_the_same_columns_when_a_source_fails():
    weather = pd.DataFrame({"temperature_openmeteo": [1.0, 3.0]}, index=HOURS[[0, 2]])
    aligned = align([weather], HOURS)
    assert aligned.index.equals(HOURS)
    assert list(aligned.columns) == source_columns()
    assert aligned["temperature_openmeteo"].isna().tolist() == [False, True, False]
    assert aligned["pm2_5_cams"].isna().all()


def test_next_source_is_used_and_recorded(sources):
    sources.loc[sources.index[5], "temperature_openmeteo"] = np.nan
    sources.loc[sources.index[6], ["uv_index_openmeteo", "uv_index_cams"]] = np.nan
    result = add_canonical(sources)
    assert result["temperature"].iloc[5] == sources["temperature_openweather"].iloc[5]
    assert result["temperature_source"].iloc[4:6].tolist() == ["openmeteo", "openweather"]
    assert np.isnan(result["uv_index"].iloc[6])
    assert result["uv_index_source"].iloc[6] == "none"


def test_wind_speed_and_direction_come_from_one_source(sources):
    sources.loc[sources.index[5], "wind_direction_openmeteo"] = np.nan
    row = add_canonical(sources).iloc[5]
    assert row["wind_speed_source"] == row["wind_direction_source"] == "openweather"
    assert row["wind_speed"] == sources["wind_speed_openweather"].iloc[5]


def test_aqicn_never_feeds_the_canonical_aqi(sources):
    changed = sources.assign(aqi_aqicn=499.0, us_aqi_cams=499.0)
    pd.testing.assert_series_equal(add_canonical(sources)["aqi"], add_canonical(changed)["aqi"])


def test_stored_live_readings_survive_a_later_run():
    stored = align([pd.DataFrame({"aqi_aqicn": [80.0, 90.0]}, index=HOURS[:2])], HOURS)
    new = align([pd.DataFrame({"aqi_aqicn": [95.0]}, index=HOURS[1:2])], HOURS)
    merged = keep_stored_values(new, stored)
    assert merged["aqi_aqicn"].tolist()[:2] == [80.0, 95.0]
    assert np.isnan(merged["aqi_aqicn"].iloc[2])


def test_nothing_stored_yet():
    new = align([], HOURS)
    empty = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    pd.testing.assert_frame_equal(keep_stored_values(new, empty), new)
