import pandas as pd
import pytest

from aabohawa.store import hopsworks_store
from aabohawa.store.hopsworks_store import FeatureStore

HOURS = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
DATA = pd.DataFrame({"temperature": 1.0}, index=HOURS)


class FakeRun:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def await_termination(self, timeout):
        self.log.append(f"waited for {self.name}")


class FakeJob:
    """Refuses to start while an earlier run is active, like Hopsworks."""

    def __init__(self, log, name, busy_checks):
        self.log, self.name, self.busy_checks = log, name, busy_checks
        self.config = {"defaultArgs": "x"}

    def run(self, args, await_termination):
        if self.busy_checks:
            self.busy_checks -= 1
            return None
        self.log.append(f"started {self.name}")
        return FakeRun(self.log, self.name)


class FakeGroup:
    def __init__(self, log, name, busy_checks):
        self.log, self.name = log, name
        self.materialization_job = FakeJob(log, name, busy_checks)

    def insert(self, table, write_options):
        assert write_options == {"start_offline_materialization": False}
        self.log.append(f"sent {self.name}")


@pytest.fixture
def make_store(monkeypatch):
    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)

    def make(stored=HOURS, busy_checks=0):
        store = FeatureStore.__new__(FeatureStore)
        store._city, log = "Karachi", []
        names = ("raw_observations", "features_hourly")
        groups = {name: FakeGroup(log, name, busy_checks) for name in names}
        monkeypatch.setattr(store, "_group", groups.get)
        monkeypatch.setattr(store, "_hours_in", lambda name, start, end: stored)
        return store, log

    return make


def test_save_waits_for_the_runs_it_started(make_store):
    store, log = make_store(busy_checks=2)
    store.save(DATA, DATA, [], "x")
    assert log == [
        "sent raw_observations",
        "sent features_hourly",
        "started raw_observations",
        "started features_hourly",
        "waited for raw_observations",
        "waited for features_hourly",
    ]


def test_save_fails_when_rows_are_missing_afterwards(make_store):
    store, _ = make_store(stored=HOURS[:3])
    with pytest.raises(RuntimeError, match="2 of 5 hours were not stored"):
        store.save(DATA, DATA, [], "x")
