import importlib.util

import pandas as pd
import pytest

from aabohawa.config import ROOT
from aabohawa.feature_pipeline import process_hours
from aabohawa.ingest.http import ApiError

spec = importlib.util.spec_from_file_location("backfill", ROOT / "pipelines" / "backfill.py")
backfill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backfill)


def day(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture
def history(sources, monkeypatch):
    """Serve the test data instead of calling the API."""

    def install(fetch=lambda start, end: sources.loc[start:end]):
        monkeypatch.setattr(
            backfill, "history_sources", lambda start, end: {"api": lambda: fetch(start, end)}
        )

    install()
    return install


def test_batches_cover_every_hour_once():
    batches = backfill.make_batches(day("2026-01-01"), day("2026-01-10"), days=4)
    joined = batches[0].append(list(batches[1:]))
    assert joined.equals(pd.date_range("2026-01-01", "2026-01-10 23:00", freq="h", tz="UTC"))
    assert [len(batch) for batch in batches] == [96, 96, 48]


def test_batches_give_the_same_features_as_one_long_run(sources, history):
    batches = backfill.make_batches(day("2026-01-11"), day("2026-01-20"), days=3)
    features = pd.concat([backfill.run_batch(batch, None, "x")[1] for batch in batches])
    _, expected = process_hours([sources], backfill.NOTHING_STORED, sources.index)
    pd.testing.assert_frame_equal(
        features, expected.loc[features.index], check_exact=False, atol=1e-6, check_freq=False
    )


def test_batch_is_not_stored_when_a_source_fails(history):
    def broken(start, end):
        raise ApiError("HTTP 503")

    class Store:
        def save(self, *args):
            raise AssertionError("must not be called")

    history(broken)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        backfill.run_batch(
            backfill.make_batches(day("2026-01-11"), day("2026-01-11"), 1)[0], Store(), "x"
        )


def test_stored_batches_are_skipped(monkeypatch):
    stored = pd.date_range("2026-01-01", "2026-01-04 23:00", freq="h", tz="UTC")

    class Store:
        def stored_hours(self, start, end):
            return stored

    done = []

    def run_batch(batch, store, run_id):
        done.append(batch[0])
        return pd.DataFrame(columns=["aqi", "temperature", "precipitation", "uv_index"]), None

    monkeypatch.setattr(backfill, "FeatureStore", Store)
    monkeypatch.setattr(backfill, "run_batch", run_batch)
    monkeypatch.setattr(backfill, "load_config", lambda: {"backfill": {"batch_days": 2}})
    monkeypatch.setattr("sys.argv", ["backfill.py", "--start", "2026-01-01", "--end", "2026-01-06"])
    assert backfill.main() == 0
    assert done == [day("2026-01-05")]
