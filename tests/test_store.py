import pandas as pd
import pytest
from hopsworks.client.exceptions import FeatureStoreException, JobExecutionException

from aabohawa.store import hopsworks_store
from aabohawa.store.hopsworks_store import (
    FEATURE_GROUPS,
    JOBS_AT_ONCE,
    READ_ATTEMPTS,
    FeatureStore,
    read_table,
)

HOURS = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
DATA = pd.DataFrame({"temperature": 1.0}, index=HOURS)


class FakeRun:
    id = 1

    def __init__(self, log, name, fails, stuck):
        self.log, self.name, self.fails = log, name, fails
        self.success = None if stuck else not fails

    def stop(self):
        self.log.append(f"stopped {self.name}")

    def await_termination(self, timeout):
        self.log.append(f"waited for {self.name}")
        if self.fails:
            raise JobExecutionException("FAILED")


class FakeJob:
    """Refuses to start while an earlier run is active, like Hopsworks."""

    def __init__(self, log, name, busy_checks, failures, stuck):
        self.log, self.name = log, name
        self.busy_checks, self.failures, self.stuck = busy_checks, failures, stuck
        self.config = {"defaultArgs": "x"}

    def run(self, args, await_termination):
        if self.busy_checks:
            self.busy_checks -= 1
            return None
        self.log.append(f"started {self.name}")
        self.failures -= 1
        self.newest = FakeRun(self.log, self.name, self.failures >= 0, self.stuck)
        return self.newest

    def get_executions(self):
        return [self.newest]


class FakeGroup:
    def __init__(self, log, name, busy_checks, failures, stuck):
        self.log, self.name = log, name
        self.materialization_job = FakeJob(log, name, busy_checks, failures, stuck)

    def insert(self, table, write_options):
        assert write_options == {"start_offline_materialization": False}
        self.log.append(f"sent {self.name}")


@pytest.fixture
def make_store(monkeypatch):
    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)

    def make(stored=HOURS, busy_checks=0, failures=0, stuck=False):
        store = FeatureStore.__new__(FeatureStore)
        store._city, log = "Karachi", []
        groups = {
            name: FakeGroup(log, name, busy_checks, failures, stuck) for name in FEATURE_GROUPS
        }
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


def test_a_failed_write_job_is_started_once_more(make_store):
    store, log = make_store(failures=1)
    store.save(DATA, DATA, [], "x")
    assert log.count("started raw_observations") == log.count("started features_hourly") == 2


def test_save_fails_when_the_second_attempt_fails_too(make_store):
    store, log = make_store(failures=2)
    with pytest.raises(JobExecutionException):
        store.save(DATA, DATA, [], "x")
    assert log.count("started raw_observations") == 2


class FakeQuery:
    def __init__(self, failures):
        self.failures, self.reads = failures, 0

    def read(self):
        self.reads += 1
        if self.reads <= self.failures:
            raise FeatureStoreException("Could not read data using Hopsworks Query Service.")
        return DATA


def test_a_failed_read_is_tried_again(monkeypatch):
    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)
    query = FakeQuery(failures=READ_ATTEMPTS - 1)
    assert read_table(query) is DATA
    assert query.reads == READ_ATTEMPTS


def test_a_read_that_keeps_failing_is_an_error(monkeypatch):
    monkeypatch.setattr(hopsworks_store.time, "sleep", lambda seconds: None)
    query = FakeQuery(failures=READ_ATTEMPTS)
    with pytest.raises(FeatureStoreException):
        read_table(query)
    assert query.reads == READ_ATTEMPTS


def test_only_a_few_write_jobs_run_at_the_same_time(make_store):
    store, log = make_store()
    store.write({name: DATA for name in FEATURE_GROUPS})
    running = most = 0
    for line in log:
        running += line.startswith("started") - line.startswith("waited")
        most = max(most, running)
    assert most == JOBS_AT_ONCE
    assert sum(line.startswith("waited") for line in log) == len(FEATURE_GROUPS)


def test_a_write_job_that_never_ends_is_stopped_and_is_an_error(make_store):
    store, log = make_store(stuck=True)
    with pytest.raises(RuntimeError, match="did not finish in time"):
        store.save(DATA, DATA, [], "x")
    assert "stopped raw_observations" in log
