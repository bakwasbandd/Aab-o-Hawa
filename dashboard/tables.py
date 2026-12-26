"""Reads the tables that the dashboard shows, and keeps the last good copy of each.

The dashboard only reads. It has no key for the LLM, and nothing here starts a job.
"""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger(__name__)

LIVE_DAYS = 14
LIVE_SECONDS = 10 * 60
HISTORY_SECONDS = 6 * 60 * 60
RETRY_SECONDS = 60
READS_AT_ONCE = 4
# The Hopsworks client has one connection for the whole program, and signing in replaces it.
ONE_AT_A_TIME = threading.Lock()
RETRIES = {"attempts": 2, "wait_seconds": 2}

METRIC_COLUMNS = [
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
    "aqi",
]
OBSERVATION_COLUMNS = [
    "event_time",
    *METRIC_COLUMNS,
    *(f"{name}_source" for name in METRIC_COLUMNS),
    "pm2_5",
    "pm10",
    "o3",
    "no2",
    "pressure",
    "dew_point",
    "cloud_cover",
]


@dataclass
class Tables:
    frames: dict[str, pd.DataFrame]
    read_at: pd.Timestamp | None = None  # the last time that everything could be read
    failed: list[str] = field(default_factory=list)  # tables that show older data, or none

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.frames.get(name, pd.DataFrame())


class LastGood:
    """Reads tables again when they are old. If that fails, it keeps the ones it has."""

    def __init__(
        self,
        open_store: Callable,
        read: dict[str, Callable],
        max_age_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._open_store, self._read = open_store, read
        self._max_age, self._clock = max_age_seconds, clock
        self._tables = Tables({})
        self._due = float("-inf")
        # Visitors share one copy, so only one of them waits for a new read.
        self._lock = threading.Lock()

    @property
    def is_due(self) -> bool:
        return self._clock() >= self._due

    def get(self) -> Tables:
        with self._lock:
            if self.is_due:
                with ONE_AT_A_TIME:
                    self._refresh()
            return self._tables

    def _refresh(self) -> None:
        frames, failed = dict(self._tables.frames), []
        try:
            # A new sign-in each time. A connection that was not used for some minutes can be
            # dead without anyone noticing, and then every read runs into its time limit.
            store = self._open_store()
        except Exception as exc:
            log.warning("could not sign in: %s", type(exc).__name__)
            failed = list(self._read)
        else:
            with ThreadPoolExecutor(READS_AT_ONCE) as pool:
                jobs = {name: pool.submit(read, store) for name, read in self._read.items()}
            for name, job in jobs.items():
                if job.exception() is None:
                    frames[name] = job.result()
                else:
                    log.warning("could not read %s: %s", name, type(job.exception()).__name__)
                    failed.append(name)
        read_at = self._tables.read_at if failed else pd.Timestamp.now("UTC")
        self._tables = Tables(frames, read_at, failed)
        self._due = self._clock() + (RETRY_SECONDS if failed else self._max_age)


def _recent(name: str, columns: list[str] | None = None) -> Callable:
    def read(store) -> pd.DataFrame:
        since = pd.Timestamp.now("UTC") - pd.Timedelta(days=LIVE_DAYS)
        return store.read_columns(name, columns, since, **RETRIES)

    return read


def _everything(name: str, columns: list[str] | None = None) -> Callable:
    return lambda store: store.read_columns(name, columns, **RETRIES)


LIVE = {
    "observations": _recent("raw_observations", OBSERVATION_COLUMNS),
    "forecast_ledger": _recent("forecast_ledger"),
    "agent_decisions": _recent("agent_decisions"),
    "agent_calls": _recent("agent_calls"),
    "alerts": _recent("alerts"),
    "reports": _recent("reports"),
    "drift_log": _recent("drift_log"),
    "failures": _recent("failures"),
    "model_metrics": _everything("model_metrics"),
    "explanations": _recent("explanations"),
}
HISTORY = {"observations": _everything("raw_observations", OBSERVATION_COLUMNS)}


def open_store():
    from aabohawa.store.hopsworks_store import FeatureStore

    return FeatureStore()


def live_tables() -> LastGood:
    return LastGood(open_store, LIVE, LIVE_SECONDS)


def history_tables() -> LastGood:
    return LastGood(open_store, HISTORY, HISTORY_SECONDS)
