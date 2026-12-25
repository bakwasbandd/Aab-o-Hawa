import numpy as np
import pandas as pd
import pytest

from aabohawa.config import load_config
from aabohawa.features.build import build_features, wind_components
from aabohawa.ingest.fuse import add_canonical


def make_features(sources):
    return build_features(add_canonical(sources))


@pytest.fixture
def sources_with_gaps(sources):
    rng = np.random.default_rng(1)
    gaps = sources.mask(rng.random(sources.shape) < 0.1)
    gaps.iloc[300:310] = np.nan
    return gaps


def test_features_do_not_use_the_future(sources_with_gaps):
    """Removing or changing later hours must not change a feature."""
    cut = 400
    complete = make_features(sources_with_gaps).iloc[:cut]
    truncated = make_features(sources_with_gaps.iloc[:cut])
    pd.testing.assert_frame_equal(complete, truncated)


def test_context_is_long_enough(sources_with_gaps):
    """The hourly run sees a short window, and must agree with the full history."""
    settings = load_config()["features"]
    window = settings["context_hours"] + settings["refresh_hours"]
    recent = make_features(sources_with_gaps.iloc[-window:]).iloc[-settings["refresh_hours"] :]
    full = make_features(sources_with_gaps).iloc[-settings["refresh_hours"] :]
    pd.testing.assert_frame_equal(recent, full, check_exact=False, atol=1e-6)


def test_lags_changes_and_rolling_values(sources):
    records = add_canonical(sources)
    features = make_features(sources)
    temperature = records["temperature"]
    last = features.iloc[-1]
    assert last["temperature_lag_24h"] == temperature.iloc[-25]
    assert last["temperature_change_3h"] == temperature.iloc[-1] - temperature.iloc[-4]
    assert last["temperature_max_6h"] == temperature.iloc[-6:].max()
    assert last["precipitation_sum_24h"] == pytest.approx(records["precipitation"].iloc[-24:].sum())


def test_missing_hours_are_rejected(sources):
    records = add_canonical(sources)
    with pytest.raises(ValueError, match="every hour"):
        build_features(records.drop(records.index[10]))


def test_wind_blows_from_its_direction():
    speed, direction = pd.Series([10.0, 10.0]), pd.Series([270.0, 0.0])
    u, v = wind_components(speed, direction)
    assert u.tolist() == pytest.approx([10, 0])
    assert v.tolist() == pytest.approx([0, -10])


def test_hour_is_local(sources):
    features = make_features(sources)
    assert features["hour"].iloc[0] == 5  # 00:00 UTC is 05:00 in Karachi
