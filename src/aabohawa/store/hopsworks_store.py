"""Read and write the Hopsworks Feature Store."""

import logging
import os
from dataclasses import asdict

import pandas as pd

from aabohawa.config import load_config, require_secret

# Do not send usage statistics. Must be set before the import.
os.environ.setdefault("ENABLE_HOPSWORKS_USAGE", "false")

import hopsworks  # noqa: E402

from aabohawa.feature_pipeline import Failure  # noqa: E402

log = logging.getLogger(__name__)

VERSION = 1
JOB_TIMEOUT_SECONDS = 900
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


class FeatureStore:
    def __init__(self):
        project = hopsworks.login(
            host=load_config()["hopsworks"]["host"],
            project=require_secret("HOPSWORKS_PROJECT"),
            api_key_value=require_secret("HOPSWORKS_API_KEY"),
        )
        self._store = project.get_feature_store()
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

    def read_hours(self, name: str, start: pd.Timestamp) -> pd.DataFrame:
        """Read the rows of an hourly group from a start time on."""
        group = self._group(name)
        if group.id is None:  # not created yet
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
        table = group.filter(group.unix_time >= int(start.timestamp())).read()
        return from_table(table[table["city"] == self._city])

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

        # insert() sends the rows, then starts a job that merges them into the table.
        # Start every job before waiting, so that they run at the same time.
        jobs = {}
        for name, table in tables.items():
            jobs[name], _ = self._group(name).insert(table, write_options={"wait_for_job": False})
        for name, job in jobs.items():
            execution = max(job.get_executions(), key=lambda item: item.id)
            execution.await_termination(timeout=JOB_TIMEOUT_SECONDS)  # raises if the job fails
            log.info("%s: %d rows written", name, len(tables[name]))
