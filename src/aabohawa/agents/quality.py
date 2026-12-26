"""How good are the alerts? Compares the days that were forecast with the days that came."""

import pandas as pd

from aabohawa.agents.alert import COMPARISONS
from aabohawa.config import load_config
from aabohawa.features.heat_index import heat_index
from aabohawa.features.targets import RAIN_THRESHOLD_MM

# A day with fewer compared hours says too little, such as the day that is still going on.
MIN_HOURS_PER_DAY = 20


def rule_values(table: pd.DataFrame) -> pd.DataFrame:
    """The values that the alert rules look at, from metrics in the units that are stored."""
    return table.assign(
        rain_probability=table["rain_probability"] * 100,
        wind_kmh=table["wind_speed"] * 3.6,
        heat_index=heat_index(table["temperature"], table["humidity"]),
    )


def observed_metrics(observations: pd.DataFrame) -> pd.DataFrame:
    """Observations with a rain probability: 1 in an hour with rain, and 0 without."""
    rain = observations["precipitation"]
    return observations.assign(
        rain_probability=(rain >= RAIN_THRESHOLD_MM).astype(float).where(rain.notna())
    )


def alert_days(forecast: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """For every alert rule, count the local days that were found, missed, and false alarms.

    Only hours with both a forecast and an observation count, and only days that have nearly all
    of them.
    """
    hours = forecast.index.intersection(observed.index)
    days = pd.Series(hours.tz_convert(load_config()["city"]["timezone"]).date, index=hours)
    hours = hours[days.map(days.value_counts()) >= MIN_HOURS_PER_DAY]
    days = days.loc[hours]
    forecast, observed = rule_values(forecast.loc[hours]), rule_values(observed.loc[hours])
    rows = []
    for rule in load_config()["alerts"]["rules"]:
        kind = next(name for name in COMPARISONS if name in rule)
        compare, words = COMPARISONS[kind]
        said, happened = (
            compare(table[rule["value"]], rule[kind]).groupby(days).any()
            for table in (forecast, observed)
        )
        rows.append(
            {
                "rule": f"{rule['value']} {words} {rule[kind]}",
                "severity": rule["severity"],
                "found": int((said & happened).sum()),
                "missed": int((~said & happened).sum()),
                "false_alarms": int((said & ~happened).sum()),
            }
        )
    return pd.DataFrame(rows)
