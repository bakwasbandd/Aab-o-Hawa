"""US EPA Air Quality Index from pollutant concentrations.

Breakpoints and truncation: 40 CFR Part 58, Appendix G (89 FR 16403, March 2024).

The regulation defines a daily index. Here it is calculated every hour from trailing
averages: 24 hours for PM2.5 and PM10, 8 hours for ozone and CO, and 1 hour for NO2,
SO2 and high ozone. SO2 above 304 ppb uses its 24-hour average, as the regulation says.
"""

import numpy as np
import pandas as pd

# µg/m³ to ppb at 25 °C and 1 atm: multiply by 24.45 / molecular weight.
PPB_PER_UGM3 = {"o3": 24.45 / 48.00, "no2": 24.45 / 46.01, "so2": 24.45 / 64.07}
PPM_PER_UGM3_CO = 24.45 / 28.01 / 1000

# An average needs at least this share of its hours.
MIN_COMPLETENESS = 0.75

# (decimal places kept, [(low, high, index low, index high), ...])
BREAKPOINTS = {
    "pm2_5_24h": (
        1,
        [
            (0.0, 9.0, 0, 50),
            (9.1, 35.4, 51, 100),
            (35.5, 55.4, 101, 150),
            (55.5, 125.4, 151, 200),
            (125.5, 225.4, 201, 300),
            (225.5, 325.4, 301, 500),
        ],
    ),
    "pm10_24h": (
        0,
        [
            (0, 54, 0, 50),
            (55, 154, 51, 100),
            (155, 254, 101, 150),
            (255, 354, 151, 200),
            (355, 424, 201, 300),
            (425, 604, 301, 500),
        ],
    ),
    "o3_8h": (  # ppm
        3,
        [
            (0.000, 0.054, 0, 50),
            (0.055, 0.070, 51, 100),
            (0.071, 0.085, 101, 150),
            (0.086, 0.105, 151, 200),
            (0.106, 0.200, 201, 300),
        ],
    ),
    "o3_1h": (  # ppm; not defined below 0.125
        3,
        [
            (0.125, 0.164, 101, 150),
            (0.165, 0.204, 151, 200),
            (0.205, 0.404, 201, 300),
            (0.405, 0.604, 301, 500),
        ],
    ),
    "co_8h": (  # ppm
        1,
        [
            (0.0, 4.4, 0, 50),
            (4.5, 9.4, 51, 100),
            (9.5, 12.4, 101, 150),
            (12.5, 15.4, 151, 200),
            (15.5, 30.4, 201, 300),
            (30.5, 50.4, 301, 500),
        ],
    ),
    "so2_1h": (  # ppb
        0,
        [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200)],
    ),
    "so2_24h": (0, [(305, 604, 201, 300), (605, 1004, 301, 500)]),  # ppb
    "no2_1h": (  # ppb
        0,
        [
            (0, 53, 0, 50),
            (54, 100, 51, 100),
            (101, 360, 101, 150),
            (361, 649, 151, 200),
            (650, 1249, 201, 300),
            (1250, 2049, 301, 500),
        ],
    ),
}


def sub_index(concentration: pd.Series, name: str) -> pd.Series:
    """Convert one averaged pollutant to its index. Null below the table, capped above it."""
    decimals, rows = BREAKPOINTS[name]
    low, high, index_low, index_high = (np.array(c, dtype=float) for c in zip(*rows, strict=True))

    factor = 10**decimals
    # Truncate, not round. The small constant absorbs floating-point error.
    value = np.floor(concentration.to_numpy(dtype=float) * factor + 1e-6) / factor
    row = np.clip(np.searchsorted(high, value - 1e-9), 0, len(rows) - 1)
    share = (np.minimum(value, high[-1]) - low[row]) / (high[row] - low[row])
    index = np.round(index_low[row] + share * (index_high[row] - index_low[row]))
    index = np.where(value < low[0] - 1e-9, np.nan, index)
    return pd.Series(index, index=concentration.index)


def trailing_mean(series: pd.Series, hours: int) -> pd.Series:
    """Average of the last hours, including the current one."""
    return series.rolling(hours, min_periods=int(hours * MIN_COMPLETENESS)).mean()


def sub_indices(concentrations: pd.DataFrame) -> pd.DataFrame:
    """Return the index of each pollutant. Input: a gap-free hourly index and µg/m³ columns."""
    o3 = concentrations["o3"] * PPB_PER_UGM3["o3"] / 1000
    so2 = concentrations["so2"] * PPB_PER_UGM3["so2"]
    return pd.DataFrame(
        {
            "pm2_5": sub_index(trailing_mean(concentrations["pm2_5"], 24), "pm2_5_24h"),
            "pm10": sub_index(trailing_mean(concentrations["pm10"], 24), "pm10_24h"),
            "o3_8h": sub_index(trailing_mean(o3, 8), "o3_8h"),
            "o3_1h": sub_index(o3, "o3_1h"),
            "co": sub_index(trailing_mean(concentrations["co"] * PPM_PER_UGM3_CO, 8), "co_8h"),
            "so2_1h": sub_index(so2, "so2_1h"),
            "so2_24h": sub_index(trailing_mean(so2, 24), "so2_24h"),
            "no2": sub_index(concentrations["no2"] * PPB_PER_UGM3["no2"], "no2_1h"),
        }
    )


def us_aqi(concentrations: pd.DataFrame) -> pd.Series:
    """Return the hourly AQI: the highest of the pollutant indices.

    Null unless both PM2.5 and PM10 are available, because they usually set the AQI and
    leaving them out would make the air look cleaner than it is.
    """
    parts = sub_indices(concentrations)
    return parts.max(axis=1).where(parts[["pm2_5", "pm10"]].notna().all(axis=1))
