"""Read and write the Hopsworks Feature Store."""

import logging
import os
import time
from dataclasses import asdict

import pandas as pd

from aabohawa.config import load_config, require_secret

# Do not send usage statistics. Must be set before the import.
os.environ.setdefault("ENABLE_HOPSWORKS_USAGE", "false")

import hopsworks  # noqa: E402
from hopsworks.client.exceptions import JobExecutionException  # noqa: E402

from aabohawa.feature_pipeline import Failure  # noqa: E402

log = logging.getLogger(__name__)

VERSION = 1
JOB_TIMEOUT_SECONDS = 900
JOB_POLL_SECONDS = 10
HOURLY_KEY = ["city", "unix_time"]
FEATURE_GROUPS = {
    "raw_observations": {
        "primary_key": HOURLY_KEY,
        "description": "One row per hour: every source value, and one observed value per metric.",
    },
    "features_hourly": {
        "primary_key": HOURLY_KEY,
        "description": "One row per hour: imputed values, imputation flags and model features.",
    },
    "failures": {
        "primary_key": ["run_id", "component"],
        "description": "Failures in the pipelines and agents.",
    },
    "model_metrics": {
        "primary_key": ["run_id", "metric", "model"],
        "description": "Validation scores of every model in every training run.",
    },
    "explanations": {
        "primary_key": ["run_id", "metric", "kind", "target_unix_time", "importance_rank"],
        "description": "SHAP values: overall importance, and reasons for the newest forecasts.",
    },
}


def to_table(frame: pd.DataFrame, city: str) -> pd.DataFrame:
    """Turn a time-indexed frame into a table with key columns.

    The key is the city and the hour. Writing the same hour twice updates the row.
    """
    table = frame.reset_index(drop=True)
    table.insert(0, "city", city)
    seconds = (frame.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    table.insert(1, "unix_time", seconds.astype("int64"))
    table.insert(2, "event_time", frame.index.astype("datetime64[us, UTC]"))
    return table


def from_table(table: pd.DataFrame) -> pd.DataFrame:
    """Undo to_table."""
    frame = table.drop(columns=["city", "unix_time", "event_time"])
    frame.index = pd.to_datetime(table["unix_time"].to_numpy(), unit="s", utc=True)
    return frame.sort_index()


def connect():
    """Sign in and return the Hopsworks project."""
    return hopsworks.login(
        host=load_config()["hopsworks"]["host"],
        project=require_secret("HOPSWORKS_PROJECT"),
        api_key_value=require_secret("HOPSWORKS_API_KEY"),
    )


class FeatureStore:
    def __init__(self, project=None):
        self._store = (project or connect()).get_feature_store()
        self._city = load_config()["city"]["name"]

    def _group(self, name: str):
        """Return a feature group. It is created on the first insert."""
        return self._store.get_or_create_feature_group(
            name=name,
            version=VERSION,
            event_time="event_time",
            # Writable from Windows and Linux. Delta is not writable from Windows.
            time_travel_format="HUDI",
            statistics_config=False,
            **FEATURE_GROUPS[name],
        )

    def read_hours(
        self, name: str, start: pd.Timestamp, end: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        """Read the rows of an hourly group from a start time, up to an optional end time."""
        group = self._group(name)
        if group.id is None:  # not created yet
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
        condition = group.unix_time >= int(start.timestamp())
        if end is not None:
            condition = condition & (group.unix_time <= int(end.timestamp()))
        table = group.filter(condition).read()
        return from_table(table[table["city"] == self._city])

    def _hours_in(self, name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
        """Return which hours an hourly group has between two times."""
        group = self._group(name)
        if group.id is None:
            return pd.DatetimeIndex([], tz="UTC")
        table = (
            group.select(["city", "unix_time"])
            .filter(group.unix_time >= int(start.timestamp()))
            .filter(group.unix_time <= int(end.timestamp()))
            .read()
        )
        seconds = table.loc[table["city"] == self._city, "unix_time"].to_numpy()
        return pd.DatetimeIndex(pd.to_datetime(seconds, unit="s", utc=True))

    def stored_hours(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
        """Return the hours between two times that are in both hourly groups."""
        return self._hours_in("raw_observations", start, end).intersection(
            self._hours_in("features_hourly", start, end)
        )

    def save(
        self,
        observations: pd.DataFrame,
        features: pd.DataFrame,
        failures: list[Failure],
        run_id: str,
    ) -> None:
        """Upsert one run's results, and wait until they can be read back."""
        tables = {
            "raw_observations": to_table(observations, self._city),
            "features_hourly": to_table(features, self._city),
        }
        if failures:
            table = pd.DataFrame([asdict(failure) for failure in failures])
            table.insert(0, "run_id", run_id)
            table.insert(1, "event_time", pd.Timestamp.now("UTC").floor("s"))
            tables["failures"] = table

        self.write(tables)
        for name in ("raw_observations", "features_hourly"):
            self._check_stored(name, observations.index)

    def write(self, tables: dict[str, pd.DataFrame]) -> None:
        """Upsert rows into several feature groups, and wait until they are merged."""
        # Send all rows first, then merge them into the tables with one job per table.
        # The jobs of different tables run at the same time.
        for name, table in tables.items():
            self._group(name).insert(table, write_options={"start_offline_materialization": False})
        runs = {name: self._start_merge(name) for name in tables}
        for name, run in runs.items():
            self._finish_merge(name, run)
        for name, table in tables.items():
            log.info("%s: %d rows written", name, len(table))

    def _start_merge(self, name: str):
        """Start the job that merges sent rows into a table, and return that exact run.

        A table can only have one such job at a time. If one is already running, it may have
        started before our rows arrived, so wait for it to end and then start another.
        """
        job = self._group(name).materialization_job
        deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            run = job.run(args=job.config.get("defaultArgs"), await_termination=False)
            if run is not None:
                return run
            time.sleep(JOB_POLL_SECONDS)
        raise RuntimeError(f"The previous write to {name} did not finish in time")

    def _finish_merge(self, name: str, run) -> None:
        """Wait for a merge job. If it fails, start it once more.

        Hudi compacts its internal index after every 10 commits, and with the current server
        version the job that does this fails. The rows stay queued and the next job stores them.
        """
        try:
            run.await_termination(timeout=JOB_TIMEOUT_SECONDS)
        except JobExecutionException:
            log.warning("%s: the write job failed. Starting it again", name)
            self._start_merge(name).await_termination(timeout=JOB_TIMEOUT_SECONDS)

    def _check_stored(self, name: str, hours: pd.DatetimeIndex) -> None:
        """Read the hours back. A job can succeed without having merged every row."""
        missing = hours.difference(self._hours_in(name, hours[0], hours[-1]))
        if len(missing):
            raise RuntimeError(f"{name}: {len(missing)} of {len(hours)} hours were not stored")
