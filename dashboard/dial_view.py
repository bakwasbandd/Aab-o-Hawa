"""The sky dial: prepares the 24 hours for the component in dashboard/dial."""

from functools import cache
from pathlib import Path

import pandas as pd
import streamlit as st

from aabohawa.config import load_config
from look import local
from metrics import METRICS, aqi_category, compass, uv_category
from shape import HOUR, sun_height

FOLDER = Path(__file__).parent / "dial"


@cache
def _files() -> dict[str, str]:
    return {
        kind: (FOLDER / f"dial.{kind}").read_text(encoding="utf-8")
        for kind in ("html", "css", "js")
    }


def sky_phase(sun: float) -> str:
    if sun < -6:
        return "Night"
    if sun < 3:
        return "Twilight"
    return "Low sun" if sun < 20 else "Daylight"


def dial_data(forecast: pd.DataFrame, now: pd.Timestamp) -> dict:
    """One entry per hour, with the texts already written."""
    city = load_config()["city"]
    heights = sun_height(forecast.index, city["latitude"], city["longitude"])
    points = []
    for (moment, row), sun in zip(forecast.iterrows(), heights, strict=True):
        when = local(moment)
        name, colour, _ = aqi_category(row["aqi"])
        wind_from = compass(row["wind_direction"])
        rain = row["precipitation"]
        point = {
            "time": f"{when:%H:%M}",
            "day": f"{when:%A}",
            "hour": when.hour,
            "sun": round(float(sun), 1),
            "phase": sky_phase(sun),
            "past": bool(moment + HOUR <= now),
            "aqi_colour": colour,
            "aqi_note": name,
            "temperature_note": f"Feels like {row['heat_index']:.0f} °C",
            "humidity_note": "Relative humidity",
            "rain_probability_note": f"{rain:.1f} mm expected",
            "uv_index_note": uv_category(row["uv_index"]),
            "wind_speed_note": f"From the {wind_from}, {row['wind_direction']:.0f}°",
        }
        for metric in ("temperature", "humidity", "rain_probability", "uv_index", "wind_speed"):
            point[metric] = round(float(row[metric]), 2)
        point["wind_direction"] = round(float(row["wind_direction"]))
        for metric in ("aqi", "temperature", "humidity", "rain_probability", "uv_index"):
            point[f"{metric}_text"] = METRICS[metric].text(row[metric])
        point["wind_speed_text"] = METRICS["wind_speed"].text(row["wind_speed"])
        points.append(point)
    ahead = [i for i, point in enumerate(points) if not point["past"]]
    start = ahead[0] if ahead else 0
    running = forecast.index[start] <= now
    return {"points": points, "start": start, "startLabel": "now" if running else "next"}


def sky_dial(forecast: pd.DataFrame, now: pd.Timestamp) -> None:
    component = st.components.v2.component("sky_dial", **_files())
    component(data=dial_data(forecast, now), key="sky_dial")
