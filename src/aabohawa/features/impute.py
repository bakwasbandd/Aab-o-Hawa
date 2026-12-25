"""Fill gaps using past data only.

By the time this runs, fusion has already tried every source in priority order.
For each hour that is still missing:
1. Up to 3 hours after the last observed value: repeat that value.
2. Later than that: the median of the same hour on the previous 7 days.
3. Otherwise: leave it null.

How long a gap will last cannot be known while it is happening. So the first 3 hours of
a long gap are also filled by rule 1, which is the same in the backfill as it is live.
Precipitation is never filled, because rain does not persist or repeat daily.
"""

import pandas as pd

from aabohawa.config import load_config

NEVER_FILLED = ("precipitation",)


def impute(observed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the filled values, and <metric>_is_imputed and <metric>_imputation_method.

    The index must be hourly with no missing hours.
    """
    settings = load_config()["imputation"]
    values, flags = {}, {}
    for metric in observed.columns:
        series = observed[metric]
        method = pd.Series("none", index=series.index, dtype=object)
        filled = series
        if metric not in NEVER_FILLED:
            repeated = series.ffill(limit=settings["forward_fill_hours"])
            days = range(1, settings["same_hour_days"] + 1)
            same_hour = pd.concat([series.shift(24 * day) for day in days], axis=1)
            median = same_hour.median(axis=1).where(
                same_hour.notna().sum(axis=1) >= settings["same_hour_min_days"]
            )
            method = method.mask(series.isna() & repeated.notna(), "forward_fill")
            method = method.mask(repeated.isna() & median.notna(), "same_hour_median")
            filled = repeated.fillna(median)
        method = method.mask(filled.isna(), "missing")
        values[metric] = filled
        flags[f"{metric}_is_imputed"] = method.isin(["forward_fill", "same_hour_median"])
        flags[f"{metric}_imputation_method"] = method
    return pd.DataFrame(values), pd.DataFrame(flags)
