import pandas as pd

from aabohawa.feature_pipeline import collect, process_hours
from aabohawa.ingest.http import ApiError
from aabohawa.store.hopsworks_store import from_table, to_table

NOTHING = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))


def test_one_failed_source_does_not_stop_the_run(sources):
    def broken():
        raise ApiError("HTTP 503")

    frames, failures = collect({"good": lambda: sources, "bad": broken})
    assert len(frames) == 1
    assert [(f.component, f.message) for f in failures] == [("bad", "HTTP 503")]


def test_run_completes_when_every_source_fails(sources):
    observations, features = process_hours([], NOTHING, sources.index)
    assert observations["temperature"].isna().all()
    assert len(features) == len(sources)


def test_observed_values_are_never_imputed(sources):
    sources.loc[sources.index[-2:], ["temperature_openmeteo", "temperature_openweather"]] = None
    observations, features = process_hours([sources], NOTHING, sources.index)
    assert observations["temperature"].iloc[-2:].isna().all()
    assert features["temperature"].iloc[-2:].notna().all()
    assert features["temperature_is_imputed"].iloc[-2:].all()


def test_table_key_is_the_same_on_every_run(sources):
    first, second = to_table(sources, "Karachi"), to_table(sources.iloc[-48:], "Karachi")
    keys = ["city", "unix_time"]
    assert not first.duplicated(keys).any()
    assert len(second.merge(first, on=keys)) == 48
    pd.testing.assert_frame_equal(from_table(first), sources, check_freq=False)
