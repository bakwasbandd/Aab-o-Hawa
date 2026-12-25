"""Combine the sources into one record per hour."""

import pandas as pd

from aabohawa.config import load_config
from aabohawa.features.aqi import us_aqi

POLLUTANTS = ("pm2_5", "pm10", "o3", "no2", "so2", "co")
# Columns kept for comparison, which never feed a canonical column.
COMPARISON_COLUMNS = ("us_aqi_cams", "aqi_aqicn", "pm2_5_index_aqicn", "pm10_index_aqicn")


def source_columns() -> list[str]:
    """Every column read from a source. Keeps the table the same when a source fails."""
    priority = load_config()["source_priority"]
    columns = [f"{m}_{s}" for m, sources in priority.items() if m != "aqi" for s in sources]
    return columns + list(COMPARISON_COLUMNS)


def align(frames: list[pd.DataFrame], hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Put every source on the same hourly index, with nulls where a source has no value."""
    aligned = pd.DataFrame(index=hours, columns=source_columns(), dtype=float)
    for frame in frames:
        shared = frame.columns.intersection(aligned.columns)
        aligned[shared] = frame[shared].reindex(hours).astype(float)
    return aligned


def keep_stored_values(new: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps in the new values from values stored by earlier runs.

    Some sources only give the current reading, so a later run cannot fetch it again.
    """
    columns = [column for column in new.columns if column in stored.columns]
    result = new.copy()
    result[columns] = new[columns].combine_first(stored[columns].reindex(new.index).astype(float))
    return result


def add_canonical(sources: pd.DataFrame) -> pd.DataFrame:
    """Add one column per metric, and <metric>_source to say where each value came from.

    These columns hold observed values only. Nothing is imputed here, so forecast
    targets taken from them are never imputed either.
    """
    result = sources.copy()
    priority = load_config()["source_priority"]
    for source in priority["aqi"]:
        concentrations = sources[[f"{p}_{source}" for p in POLLUTANTS]]
        concentrations.columns = POLLUTANTS
        result[f"aqi_{source}"] = us_aqi(concentrations)

    # Wind speed and direction must come from the same source in any one hour.
    for source in priority["wind_speed"]:
        pair = [f"wind_speed_{source}", f"wind_direction_{source}"]
        result[pair] = result[pair].where(result[pair].notna().all(axis=1))

    for metric, names in priority.items():
        value = pd.Series(float("nan"), index=result.index)
        origin = pd.Series("none", index=result.index, dtype=object)
        for source in names:
            candidate = result[f"{metric}_{source}"]
            use = value.isna() & candidate.notna()
            value = value.where(~use, candidate)
            origin = origin.where(~use, source)
        result[metric] = value
        result[f"{metric}_source"] = origin
    return result
