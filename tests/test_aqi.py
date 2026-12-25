import pandas as pd
import pytest

from aabohawa.features.aqi import PPB_PER_UGM3, sub_index, us_aqi


def index_of(value, name):
    return sub_index(pd.Series([value]), name).iloc[0]


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("pm2_5_24h", 0.0, 0),
        ("pm2_5_24h", 9.0, 50),
        ("pm2_5_24h", 9.09, 50),  # truncated to 9.0, not rounded to 9.1
        ("pm2_5_24h", 9.1, 51),
        ("pm2_5_24h", 35.4, 100),
        ("pm2_5_24h", 55.4, 150),
        ("pm2_5_24h", 125.4, 200),
        ("pm2_5_24h", 225.4, 300),
        ("pm2_5_24h", 325.4, 500),
        ("pm2_5_24h", 900.0, 500),
        ("pm10_24h", 154.9, 100),
        ("pm10_24h", 210, 128),
        ("o3_8h", 0.070, 100),
        ("o3_1h", 0.156, 140),
        ("co_8h", 9.4, 100),
        ("so2_1h", 75, 100),
        ("no2_1h", 100, 100),
    ],
)
def test_sub_index(name, value, expected):
    assert index_of(value, name) == expected


@pytest.mark.parametrize(("name", "value"), [("o3_1h", 0.124), ("so2_24h", 304)])
def test_sub_index_is_null_where_the_table_does_not_apply(name, value):
    assert pd.isna(index_of(value, name))


def constant_air(hours=48, **changes):
    values = {"pm2_5": 9.0, "pm10": 20.0, "o3": 20.0, "no2": 5.0, "so2": 5.0, "co": 200.0}
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({**values, **changes}, index=index)


def test_aqi_is_the_highest_sub_index():
    assert us_aqi(constant_air()).iloc[-1] == 50
    no2 = 100.5 / PPB_PER_UGM3["no2"]
    assert us_aqi(constant_air(no2=no2)).iloc[-1] == 100


def test_pm_uses_a_24_hour_average():
    air = constant_air()
    air.iloc[-1, air.columns.get_loc("pm2_5")] = 9.0 + 24 * 26.4  # average becomes 35.4
    assert us_aqi(air).iloc[-1] == 100


def test_aqi_needs_enough_hours_and_both_particle_sizes():
    aqi = us_aqi(constant_air())
    assert aqi.iloc[:17].isna().all()
    assert aqi.iloc[17:].notna().all()
    assert us_aqi(constant_air(pm2_5=float("nan"))).isna().all()
