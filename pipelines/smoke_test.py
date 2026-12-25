"""Call every external API and report which variables exist, and for which dates.

Usage: python pipelines/smoke_test.py [--output reports/data_availability.md]
Exits with status 1 if any required check fails or is skipped.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from aabohawa.config import ROOT, MissingSecret, load_config, require_secret
from aabohawa.ingest.http import ApiError, get_json
from aabohawa.ingest.sources import read_aqicn_station

CONFIG = load_config()
CITY = CONFIG["city"]
NOW = datetime.now(UTC)
# How far back to sample the historical endpoints.
HISTORY_DAYS = {"12 months ago": 365, "24 months ago": 730, "36 months ago": 1095}


@dataclass
class Result:
    name: str
    status: str  # OK, FAIL or SKIP
    details: list[str] = field(default_factory=list)
    required: bool = True


def coverage(hourly: dict) -> tuple[int, dict[str, int]]:
    """Return the number of hours and the non-null count of each variable."""
    counts = {
        name: sum(value is not None for value in values)
        for name, values in hourly.items()
        if name != "time"
    }
    return len(hourly["time"]), counts


def describe_coverage(label: str, hourly: dict) -> str:
    hours, counts = coverage(hourly)
    complete = [name for name, count in counts.items() if count == hours]
    partial = [f"{name} ({count}/{hours})" for name, count in counts.items() if 0 < count < hours]
    missing = [name for name, count in counts.items() if count == 0]
    parts = [f"complete: {', '.join(complete) or 'none'}"]
    if partial:
        parts.append(f"partial: {', '.join(partial)}")
    if missing:
        parts.append(f"NOT AVAILABLE: {', '.join(missing)}")
    return f"{label}: {'; '.join(parts)}"


# --- Open-Meteo (no key) ---


def open_meteo(url: str, variables: dict, **params) -> dict:
    query = {
        "latitude": CITY["latitude"],
        "longitude": CITY["longitude"],
        "timezone": "UTC",
        "hourly": ",".join(variables),
        **params,
    }
    return get_json(url, query)["hourly"]


def check_open_meteo_live() -> list[str]:
    settings = CONFIG["open_meteo"]
    window = {"past_days": 2, "forecast_days": 2}
    weather = open_meteo(settings["forecast_url"], settings["weather_variables"], **window)
    air = open_meteo(settings["air_quality_url"], settings["air_quality_variables"], **window)
    return [
        describe_coverage("weather, last 2 days to tomorrow", weather),
        describe_coverage("air quality, last 2 days to tomorrow", air),
    ]


def check_open_meteo_history(url_key: str, variables_key: str) -> list[str]:
    settings = CONFIG["open_meteo"]
    lines = []
    for label, days in HISTORY_DAYS.items():
        day = (NOW - timedelta(days=days)).date()
        hourly = open_meteo(
            settings[url_key],
            settings[variables_key],
            start_date=day.isoformat(),
            end_date=(day + timedelta(days=2)).isoformat(),
        )
        lines.append(describe_coverage(f"{label} (3 days from {day})", hourly))
    return lines


# --- OpenWeather ---


def openweather(path: str, **params) -> dict:
    query = {
        "lat": CITY["latitude"],
        "lon": CITY["longitude"],
        "appid": require_secret("OPENWEATHER_API_KEY"),
        **params,
    }
    return get_json(f"{CONFIG['openweather']['base_url']}{path}", query)


def check_openweather_weather() -> list[str]:
    data = openweather("/data/2.5/weather", units="metric")
    observed = datetime.fromtimestamp(data["dt"], UTC)
    return [
        f"observed at {observed:%Y-%m-%d %H:%M} UTC",
        f"main: {', '.join(data['main'])}",
        f"wind: {', '.join(data['wind'])}",
        f"rain field present: {'rain' in data} (only sent when it is raining)",
        f"uv present: {'uvi' in data}",
    ]


def check_openweather_pollution() -> list[str]:
    current = openweather("/data/2.5/air_pollution")["list"][0]
    return [f"live pollutants (µg/m³): {', '.join(current['components'])}"]


def check_openweather_pollution_history() -> list[str]:
    lines = []
    for label, days in HISTORY_DAYS.items():
        start = NOW - timedelta(days=days)
        history = openweather(
            "/data/2.5/air_pollution/history",
            start=int(start.timestamp()),
            end=int((start + timedelta(days=3)).timestamp()),
        )["list"]
        lines.append(f"{label} (3 days from {start:%Y-%m-%d}): {len(history)} of about 72 hours")
        if not history:
            raise ApiError(f"No pollutant history {label}")
    return lines


def check_openweather_onecall() -> list[str]:
    data = openweather("/data/3.0/onecall", exclude="minutely,daily,alerts")
    return [f"current: {', '.join(data['current'])}", f"hourly rows: {len(data['hourly'])}"]


# --- AQICN ---


def check_aqicn() -> list[str]:
    reading = read_aqicn_station()
    return [
        f"station: {reading['station']}, {reading['distance_km']:.0f} km from the city",
        f"reading: AQI {reading['aqi']}, {reading['age_hours']:.1f} hours old",
        f"fields (sub-indices for pollutants): {', '.join(reading['sub_indices'])}",
    ]


# --- Hopsworks and Groq ---


def check_hopsworks() -> list[str]:
    key, project = require_secret("HOPSWORKS_API_KEY"), require_secret("HOPSWORKS_PROJECT")
    host = CONFIG["hopsworks"]["host"]
    get_json(
        f"https://{host}/hopsworks-api/api/project/getProjectInfo/{project}",
        headers={"Authorization": f"ApiKey {key}"},
    )
    return [f"signed in to {host}; the project exists"]


def check_groq() -> list[str]:
    settings = CONFIG["groq"]
    body = get_json(
        f"{settings['base_url']}/models",
        headers={"Authorization": f"Bearer {require_secret('GROQ_API_KEY')}"},
    )
    available = {model["id"] for model in body["data"]}
    wanted = [settings["primary_model"], settings["fallback_model"]]
    missing = [model for model in wanted if model not in available]
    if missing:
        raise ApiError(f"Configured models not available: {', '.join(missing)}")
    return [f"configured models available: {', '.join(wanted)}"]


CHECKS = [
    # name, function, required
    ("Open-Meteo live", check_open_meteo_live, True),
    (
        "Open-Meteo weather history (historical forecast)",
        lambda: check_open_meteo_history("historical_forecast_url", "weather_variables"),
        True,
    ),
    (
        "Open-Meteo weather history (archive, for comparison)",
        lambda: check_open_meteo_history("archive_url", "weather_variables"),
        False,
    ),
    (
        "Open-Meteo air quality history",
        lambda: check_open_meteo_history("air_quality_url", "air_quality_variables"),
        True,
    ),
    ("OpenWeather current weather", check_openweather_weather, True),
    ("OpenWeather air pollution live", check_openweather_pollution, True),
    ("OpenWeather air pollution history", check_openweather_pollution_history, True),
    ("OpenWeather One Call 3.0 (separate subscription)", check_openweather_onecall, False),
    ("AQICN station", check_aqicn, True),
    ("Hopsworks", check_hopsworks, True),
    ("Groq", check_groq, True),
]


def run_check(name: str, function, required: bool) -> Result:
    try:
        return Result(name, "OK", function(), required)
    except MissingSecret as exc:
        return Result(name, "SKIP", [str(exc)], required)
    except ApiError as exc:
        return Result(name, "FAIL", [str(exc)], required)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return Result(name, "FAIL", [f"Unexpected response: {type(exc).__name__}: {exc}"], required)


def to_markdown(results: list[Result]) -> str:
    lines = [
        "# Data availability",
        "",
        f"Written by `pipelines/smoke_test.py` on {NOW:%Y-%m-%d %H:%M} UTC "
        f"for {CITY['name']} ({CITY['latitude']}, {CITY['longitude']}).",
    ]
    for result in results:
        optional = "" if result.required else " (optional)"
        lines += ["", f"## {result.name}{optional}: {result.status}", ""]
        lines += [f"- {detail}" for detail in result.details]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", help="also write the results to this Markdown file")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda check: run_check(*check), CHECKS))

    for result in results:
        print(f"[{result.status}] {result.name}{'' if result.required else ' (optional)'}")
        for detail in result.details:
            print(f"    {detail}")
    if args.output:
        (ROOT / args.output).write_text(to_markdown(results), encoding="utf-8", newline="\n")

    pending = [result.name for result in results if result.required and result.status != "OK"]
    print(f"\nRequired checks not passing: {', '.join(pending) or 'none'}")
    return 1 if pending else 0


if __name__ == "__main__":
    sys.exit(main())
