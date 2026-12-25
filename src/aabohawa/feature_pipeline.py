"""The steps shared by the hourly run and the backfill: collect, fuse, build features."""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from aabohawa.config import MissingSecret
from aabohawa.features.build import build_features
from aabohawa.ingest.fuse import add_canonical, align, keep_stored_values
from aabohawa.ingest.http import ApiError

log = logging.getLogger(__name__)


@dataclass
class Failure:
    component: str
    error_type: str
    message: str
    fallback_used: str


def collect(
    sources: dict[str, Callable[[], pd.DataFrame]],
) -> tuple[list[pd.DataFrame], list[Failure]]:
    """Fetch every source in parallel. A source that fails is recorded and skipped."""
    frames, failures = [], []
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futures = {name: pool.submit(fetch) for name, fetch in sources.items()}
    for name, future in futures.items():
        try:
            frame = future.result()
        except (ApiError, MissingSecret, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("%s failed: %s", name, exc)
            failures.append(
                Failure(name, type(exc).__name__, str(exc), "next source, or stored values")
            )
        else:
            log.info("%s: %d rows", name, len(frame))
            frames.append(frame)
    return frames, failures


def process_hours(
    frames: list[pd.DataFrame], stored: pd.DataFrame, hours: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the raw observations and the features for the given hours."""
    observations = add_canonical(keep_stored_values(align(frames, hours), stored))
    return observations, build_features(observations)
