"""Hourly run: fetch all sources, build features and store both in Hopsworks.

Usage: python pipelines/feature_pipeline.py [--dry-run]
Safe to run again at any time: rows are matched by hour, so they are updated, not repeated.
"""

import argparse
import logging
import uuid
from datetime import UTC, datetime

import pandas as pd

from aabohawa.config import load_config
from aabohawa.feature_pipeline import collect, process_hours
from aabohawa.features.build import MAIN_METRICS
from aabohawa.ingest import sources
from aabohawa.store.hopsworks_store import FeatureStore

log = logging.getLogger("feature_pipeline")

# The OpenWeather history endpoint is only reliable for recent days.
OPENWEATHER_HISTORY_HOURS = 72
NOTHING_STORED = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))


def live_sources(start: pd.Timestamp, latest: pd.Timestamp) -> dict:
    openweather_start = max(start, latest - pd.Timedelta(hours=OPENWEATHER_HISTORY_HOURS))
    return {
        "open_meteo_weather": lambda: sources.fetch_weather(start, latest, historical=False),
        "open_meteo_air_quality": lambda: sources.fetch_air_quality(start, latest),
        "openweather_weather": lambda: sources.fetch_openweather_weather(latest),
        "openweather_pollution": lambda: sources.fetch_openweather_pollution(
            openweather_start, latest
        ),
        "aqicn": lambda: sources.fetch_aqicn(latest),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="do not use Hopsworks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = load_config()["features"]
    run_id = uuid.uuid4().hex[:12]
    latest = pd.Timestamp(datetime.now(UTC)).floor("h")
    refresh = pd.date_range(end=latest, periods=settings["refresh_hours"], freq="h")
    start = refresh[0] - pd.Timedelta(hours=settings["context_hours"])
    hours = pd.date_range(start, latest, freq="h")
    log.info("run %s: %s to %s", run_id, refresh[0], latest)

    store = None if args.dry_run else FeatureStore()
    stored = store.read_hours("raw_observations", hours[0]) if store else NOTHING_STORED
    log.info("hours not stored yet: %d of %d", len(refresh.difference(stored.index)), len(refresh))

    frames, failures = collect(live_sources(hours[0], latest))
    observations, features = process_hours(frames, stored, hours)

    newest = observations.loc[latest]
    for metric in (m for m in MAIN_METRICS if m in observations):
        log.info("%s at %s: %s (%s)", metric, latest, newest[metric], newest[f"{metric}_source"])

    if store:
        store.save(observations.loc[refresh], features.loc[refresh], failures, run_id)
        log.info("stored %d hours", len(refresh))
    else:
        log.info("dry run: %d hours, %d features, not stored", len(refresh), features.shape[1])


if __name__ == "__main__":
    main()
