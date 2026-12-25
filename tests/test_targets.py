import numpy as np
import pandas as pd
import pytest

from aabohawa.feature_pipeline import process_hours
from aabohawa.features.targets import HORIZON, build_targets, split_rows

NOTHING = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))


@pytest.fixture
def stored(sources):
    """Observations and features as they are stored."""
    return process_hours([sources], NOTHING, sources.index)


def test_target_is_the_value_observed_24_hours_later(stored):
    observations, _ = stored
    targets = build_targets(observations)
    for position in (0, 100, 455):
        assert (
            targets["target_humidity"].iloc[position]
            == (observations["humidity"].iloc[position + 24])
        )


def test_missing_rows_do_not_misalign_targets(stored):
    observations, _ = stored
    removed = observations.index[200:205]
    complete = build_targets(observations)
    gappy = build_targets(observations.drop(removed))
    # Hours whose future is missing have no target. Every other target is unchanged.
    no_future = removed - HORIZON
    assert gappy.loc[no_future].isna().all().all()
    unchanged = gappy.index.difference(no_future)
    pd.testing.assert_frame_equal(gappy.loc[unchanged], complete.loc[unchanged])


def test_a_missing_observation_gives_no_target_even_when_its_feature_is_imputed(sources):
    hour = sources.index[300]
    sources.loc[hour, ["temperature_openmeteo", "temperature_openweather"]] = np.nan
    observations, features = process_hours([sources], NOTHING, sources.index)
    assert features.loc[hour, "temperature_is_imputed"]
    assert np.isnan(build_targets(observations).loc[hour - HORIZON, "target_temperature"])


def test_newest_24_hours_are_for_forecasting_only(stored):
    observations, features = stored
    training, targets, forecasting = split_rows(features, observations)
    assert forecasting.index.equals(features.index[-24:])
    assert training.index.equals(features.index[:-24])
    assert targets.index.equals(training.index)
    assert targets.notna().all().all()
    assert targets.index[-1] + HORIZON == observations.index[-1]


def test_features_ignore_everything_after_their_hour(sources):
    """Changing the target period completely must not change the features."""
    cut = 400
    changed = sources.copy()
    changed.iloc[cut:] = 999.0
    _, before = process_hours([sources], NOTHING, sources.index)
    _, after = process_hours([changed], NOTHING, sources.index)
    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])


def test_no_feature_is_a_copy_of_a_target(stored):
    observations, features = stored
    training, targets, _ = split_rows(features, observations)
    numeric = training.select_dtypes("number").iloc[48:]
    # The rain flag is left out: it rains every hour in the test data.
    for name, target in targets.iloc[48:].drop(columns="target_rain").items():
        copies = [c for c in numeric if np.allclose(numeric[c], target, equal_nan=True)]
        assert copies == [], name


def test_rain_flag_starts_at_a_tenth_of_a_millimetre(sources):
    sources = sources.assign(precipitation_openmeteo=0.0)
    sources.iloc[24, sources.columns.get_loc("precipitation_openmeteo")] = 0.1
    observations, _ = process_hours([sources], NOTHING, sources.index)
    assert build_targets(observations)["target_rain"].iloc[:2].tolist() == [1.0, 0.0]
