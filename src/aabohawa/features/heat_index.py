"""How hot it feels when humidity is taken into account."""

import pandas as pd


def heat_index(temperature: pd.Series, humidity: pd.Series) -> pd.Series:
    """Heat index in °C, with the regression of the US National Weather Service.

    It is meant for warm conditions, so below 80 °F (26.7 °C) this returns the temperature.
    """
    t, h = temperature * 9 / 5 + 32, humidity
    index = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * h
        - 0.22475541 * t * h
        - 0.00683783 * t * t
        - 0.05481717 * h * h
        + 0.00122874 * t * t * h
        + 0.00085282 * t * h * h
        - 0.00000199 * t * t * h * h
    )
    return ((index - 32) * 5 / 9).where(t >= 80, temperature)
