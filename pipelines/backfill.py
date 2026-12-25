"""Load past dates into Hopsworks with the same steps as the hourly run.

Usage: python pipelines/backfill.py [--start 2024-12-25] [--end 2026-12-24] [--dry-run]

Dates are UTC days, and both are included. Work is split into batches. A batch that is
already stored is skipped, so an interrupted backfill continues when it is run again.
"""

import argparse
import logging
import sys
import uuid

import pandas as pd

from aabohawa.config import load_config
from aabohawa.feature_pipeline import collect, process_hours
from aabohawa.ingest import sources
from aabohawa.store.hopsworks_store import FeatureStore

log = logging.getLogger("backfill")

DAY = pd.Timedelta(days=1)
NOTHING_STORED = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))


def make_batches(start: pd.Timestamp, end: pd.Timestamp, days: int) -> list[pd.DatetimeIndex]:
    """Split whole days from start to end into groups of consecutive hours."""
    hours = pd.date_range(start, end + DAY, freq="h", inclusive="left")
    size = days * 24
    return [hours[i : i + size] for i in range(0, len(hours), size)]


def history_sources(start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Open-Meteo only. AQICN has no history, and OpenWeather's is unreliable."""
    return {
        "open_meteo_weather": lambda: sources.fetch_weather(start, end, historical=True),
        "open_meteo_air_quality": lambda: sources.fetch_air_quality(start, end),
    }


def run_batch(
    batch: pd.DatetimeIndex, store: FeatureStore | None, run_id: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one batch, including the earlier hours that its features depend on."""
    context = pd.Timedelta(hours=load_config()["features"]["context_hours"])
    hours = pd.date_range(batch[0] - context, batch[-1], freq="h")
    frames, failures = collect(history_sources(hours[0], hours[-1]))
    if failures:
        # Storing a batch with a source missing would mark it as done.
        raise RuntimeError(f"{failures[0].component} failed: {failures[0].message}")

    stored = store.read_hours("raw_observations", hours[0], hours[-1]) if store else NOTHING_STORED
    observations, features = process_hours(frames, stored, hours)
    observations, features = observations.loc[batch], features.loc[batch]
    if store:
        store.save(observations, features, [], run_id)
    return observations, features


def main() -> int:
    yesterday = pd.Timestamp.now("UTC").normalize() - DAY
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", help="first day (default: 24 months ago)")
    parser.add_argument("--end", help="last day (default: yesterday)")
    parser.add_argument("--dry-run", action="store_true", help="do not use Hopsworks")
    parser.add_argument("--force", action="store_true", help="also rewrite stored batches")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    start = pd.Timestamp(args.start, tz="UTC") if args.start else yesterday - pd.DateOffset(years=2)
    end = pd.Timestamp(args.end, tz="UTC") if args.end else yesterday
    if not start <= end <= yesterday:
        parser.error("dates must be in order, and end no later than yesterday")

    run_id = uuid.uuid4().hex[:12]
    store = None if args.dry_run else FeatureStore()
    stored_hours = store.stored_hours(start, end + DAY) if store else NOTHING_STORED.index
    batches = make_batches(start, end, load_config()["backfill"]["batch_days"])
    log.info("run %s: %s to %s in %d batches", run_id, start.date(), end.date(), len(batches))

    for number, batch in enumerate(batches, start=1):
        label = f"batch {number}/{len(batches)} ({batch[0].date()} to {batch[-1].date()})"
        if not args.force and batch.isin(stored_hours).all():
            log.info("%s: already stored", label)
            continue
        try:
            observations, _ = run_batch(batch, store, run_id)
        except Exception:
            log.exception("%s failed. Run the same command again to continue", label)
            return 1
        missing = observations[["aqi", "temperature", "precipitation", "uv_index"]].isna().sum()
        log.info("%s: %d hours done, missing values: %d", label, len(batch), missing.sum())
    return 0


if __name__ == "__main__":
    sys.exit(main())
