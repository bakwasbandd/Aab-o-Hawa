import numpy as np
import pandas as pd

from aabohawa.features.impute import impute


def daily_cycle(days=10):
    """Each value is its hour of the day, so the same-hour median is easy to check."""
    index = pd.date_range("2026-01-01", periods=24 * days, freq="h", tz="UTC")
    return pd.DataFrame(
        {"temperature": index.hour.astype(float), "precipitation": 1.0}, index=index
    )


def test_long_gap_is_repeated_for_three_hours_then_uses_the_same_hour():
    data = daily_cycle()
    data.iloc[-6:, 0] = np.nan  # hours 18 to 23 of the last day
    values, flags = impute(data)
    assert values["temperature"].iloc[-6:].tolist() == [17, 17, 17, 21, 22, 23]
    assert flags["temperature_imputation_method"].iloc[-7:].tolist() == (
        ["none"] + ["forward_fill"] * 3 + ["same_hour_median"] * 3
    )
    assert flags["temperature_is_imputed"].sum() == 6


def test_precipitation_is_never_filled():
    data = daily_cycle()
    data.iloc[-2:, 1] = np.nan
    values, flags = impute(data)
    assert values["precipitation"].iloc[-2:].isna().all()
    assert flags["precipitation_imputation_method"].iloc[-1] == "missing"
    assert not flags["precipitation_is_imputed"].any()


def test_stays_null_without_enough_history():
    data = daily_cycle(days=2)
    data.iloc[-10:, 0] = np.nan
    values, flags = impute(data)
    assert values["temperature"].iloc[-1:].isna().all()
    assert flags["temperature_imputation_method"].iloc[-1] == "missing"
