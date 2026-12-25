"""One function per data source.

Each returns hourly rows indexed by UTC time, with columns named <metric>_<source>.
Units: °C, %, mm, m/s, degrees, hPa and µg/m³.
"""

import math
from datetime import UTC, datetime

import pandas as pd

from aabohawa.config import load_config, require_secret
from aabohawa.ingest.http import ApiError, get_json

OPENWEATHER_POLLUTANTS = ("pm2_5", "pm10", "o3", "no2", "so2", "co")


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((phi2 - phi1) / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(a))


def single_reading(values: dict, observed_at: datetime, latest_hour: pd.Timestamp) -> pd.DataFrame:
    """Place a live reading on the nearest hour, but never after the latest complete hour."""
    hour = min(pd.Timestamp(observed_at).round("h"), latest_hour)
    return pd.DataFrame([values], index=[hour])


# --- Open-Meteo ---


def _open_meteo(url: str, variables: dict, source: str, start, end) -> pd.DataFrame:
    city = load_config()["city"]
    body = get_json(
        url,
        {
            "latitude": city["latitude"],
            "longitude": city["longitude"],
            "timezone": "UTC",
            "wind_speed_unit": "ms",
            "start_date": f"{start:%Y-%m-%d}",
            "end_date": f"{end:%Y-%m-%d}",
            "hourly": ",".join(variables),
        },
    )
    frame = pd.DataFrame(body["hourly"])
    frame.index = pd.to_datetime(frame.pop("time"), utc=True)
    frame = frame.rename(columns={api: f"{name}_{source}" for api, name in variables.items()})
    # The API returns whole days, including hours that have not happened yet.
    return frame.astype(float).loc[start:end]


def fetch_weather(start: pd.Timestamp, end: pd.Timestamp, historical: bool) -> pd.DataFrame:
    """Hourly weather. Use historical=True for dates more than about 3 months ago."""
    settings = load_config()["open_meteo"]
    url = settings["historical_forecast_url" if historical else "forecast_url"]
    return _open_meteo(url, settings["weather_variables"], "openmeteo", start, end)


def fetch_air_quality(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly pollutant concentrations."""
    settings = load_config()["open_meteo"]
    return _open_meteo(
        settings["air_quality_url"], settings["air_quality_variables"], "cams", start, end
    )


# --- OpenWeather ---


def _openweather(path: str, **params) -> dict:
    config = load_config()
    query = {
        "lat": config["city"]["latitude"],
        "lon": config["city"]["longitude"],
        "appid": require_secret("OPENWEATHER_API_KEY"),
        **params,
    }
    return get_json(f"{config['openweather']['base_url']}{path}", query)


def fetch_openweather_weather(latest_hour: pd.Timestamp) -> pd.DataFrame:
    """The current weather, as one row."""
    data = _openweather("/data/2.5/weather", units="metric")
    values = {
        "temperature_openweather": data["main"]["temp"],
        "humidity_openweather": data["main"]["humidity"],
        # "pressure" is at sea level, like the Open-Meteo value.
        "pressure_openweather": data["main"]["pressure"],
        "wind_speed_openweather": data["wind"]["speed"],
        "wind_direction_openweather": data["wind"].get("deg"),
        "cloud_cover_openweather": data["clouds"]["all"],
        # The rain field is only sent when it is raining.
        "precipitation_openweather": data.get("rain", {}).get("1h", 0.0),
    }
    return single_reading(values, datetime.fromtimestamp(data["dt"], UTC), latest_hour)


def fetch_openweather_pollution(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly pollutant concentrations between two times."""
    body = _openweather(
        "/data/2.5/air_pollution/history", start=int(start.timestamp()), end=int(end.timestamp())
    )
    if not body["list"]:
        raise ApiError("OpenWeather returned no pollutant history")
    frame = pd.DataFrame([item["components"] for item in body["list"]])
    frame.index = pd.to_datetime([item["dt"] for item in body["list"]], unit="s", utc=True)
    frame = frame[list(OPENWEATHER_POLLUTANTS)].astype(float).add_suffix("_openweather")
    # OpenWeather marks missing values with large negative numbers.
    return frame.where(frame >= 0).groupby(frame.index.floor("h")).first()


# --- AQICN ---


def read_aqicn_station() -> dict:
    """Return the configured station's reading, after checking that it is usable."""
    config = load_config()
    settings, city = config["aqicn"], config["city"]
    body = get_json(
        f"{settings['base_url']}/feed/{settings['station']}/",
        {"token": require_secret("AQICN_TOKEN")},
    )
    # AQICN reports errors in the body, with HTTP status 200.
    if body.get("status") != "ok":
        raise ApiError(f"AQICN error: {body.get('data')}")

    data = body["data"]
    observed_at = datetime.fromisoformat(data["time"]["iso"])
    distance = distance_km(city["latitude"], city["longitude"], *data["city"]["geo"][:2])
    age_hours = (datetime.now(UTC) - observed_at).total_seconds() / 3600
    station = f"{data['city']['name'].strip()} (id {data['idx']})"
    if distance > settings["max_distance_km"]:
        raise ApiError(f"AQICN station is too far from the city: {station}, {distance:.0f} km")
    if age_hours > settings["max_age_hours"]:
        raise ApiError(f"AQICN reading is stale: {station}, {age_hours:.0f} hours old")
    return {
        "station": station,
        "distance_km": distance,
        "age_hours": age_hours,
        "observed_at": observed_at,
        "aqi": data["aqi"],
        "sub_indices": {name: item["v"] for name, item in data["iaqi"].items()},
    }


def fetch_aqicn(latest_hour: pd.Timestamp) -> pd.DataFrame:
    """The station's current AQI and pollutant sub-indices, as one row."""
    reading = read_aqicn_station()
    values = {
        "aqi_aqicn": pd.to_numeric(reading["aqi"], errors="coerce"),  # "-" when unavailable
        "pm2_5_index_aqicn": reading["sub_indices"].get("pm25"),
        "pm10_index_aqicn": reading["sub_indices"].get("pm10"),
    }
    return single_reading(values, reading["observed_at"], latest_hour)
