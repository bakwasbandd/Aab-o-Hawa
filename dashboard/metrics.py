"""Names, units and scales of everything the dashboard shows."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    decimals: int
    explained_as: tuple[str, ...]  # its names in the explanations table
    scale: float = 1.0  # stored value to shown value

    def text(self, value: float) -> str:
        if value != value:  # not a number
            return "no data"
        space = "" if self.unit in ("%", "°", "") else " "
        return f"{value:.{self.decimals}f}{space}{self.unit}"


METRICS = {
    "aqi": Metric("Air quality (AQI)", "", 0, ("aqi",)),
    "temperature": Metric("Temperature", "°C", 1, ("temperature",)),
    "rain_probability": Metric("Chance of rain", "%", 0, ("rain_probability",), 100.0),
    "precipitation": Metric("Rain amount", "mm", 1, ("precipitation",)),
    "humidity": Metric("Humidity", "%", 0, ("humidity",)),
    "uv_index": Metric("UV index", "", 1, ("uv_index",)),
    "wind_speed": Metric("Wind speed", "km/h", 0, ("wind_speed",), 3.6),
    "wind_direction": Metric("Wind direction", "°", 0, ("wind_u", "wind_v")),
}

MODELS = {
    "baseline": "Same as yesterday (baseline)",
    "sarimax": "SARIMAX",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
}

# US AQI categories with their official colours, and the text colour to use on each.
AQI_CATEGORIES = [
    (50, "Good", "#00E400", "#10394C"),
    (100, "Moderate", "#FFFF00", "#10394C"),
    (150, "Unhealthy for sensitive groups", "#FF7E00", "#10394C"),
    (200, "Unhealthy", "#FF0000", "#FFFFFF"),
    (300, "Very unhealthy", "#8F3F97", "#FFFFFF"),
    (float("inf"), "Hazardous", "#7E0023", "#FFFFFF"),
]
UV_CATEGORIES = [
    (3, "Low"),
    (6, "Moderate"),
    (8, "High"),
    (11, "Very high"),
    (float("inf"), "Extreme"),
]
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def aqi_category(value: float) -> tuple[str, str, str]:
    """The name, colour and text colour of an AQI value."""
    return next((n, c, t) for limit, n, c, t in AQI_CATEGORIES if round(value) <= limit)


def uv_category(value: float) -> str:
    return next(name for limit, name in UV_CATEGORIES if round(value) < limit)


def compass(degrees: float) -> str:
    return COMPASS[round(degrees / 45) % 8]


INPUT_NAMES = {
    "aqi": "AQI",
    "temperature": "temperature",
    "precipitation": "rain",
    "rain": "rain",
    "humidity": "humidity",
    "uv_index": "UV index",
    "wind_speed": "wind speed",
    "wind_u": "west–east wind",
    "wind_v": "south–north wind",
    "pressure": "air pressure",
    "dew_point": "dew point",
    "cloud_cover": "cloud cover",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "o3": "ozone",
    "no2": "NO₂",
    "so2": "SO₂",
    "co": "CO",
    "day_of_year": "day of the year",
    "day_of_week": "day of the week",
    "hour": "hour of the day",
    "month": "month",
}
STATISTICS = {
    "mean": "average",
    "min": "lowest",
    "max": "highest",
    "std": "variation",
    "sum": "total",
}


def input_label(name: str) -> str:
    """Turn a feature name into words: "aqi_mean_6h" is "AQI, average of 6 h"."""
    if name in INPUT_NAMES:
        return _capital(INPUT_NAMES[name])
    if name.endswith(" h before"):  # SARIMAX coefficients
        subject, _, hours = name.removesuffix(" h before").rpartition(" ")
        return _capital(f"{INPUT_NAMES.get(subject, subject)}, {hours} h earlier")
    for wave in ("_sin", "_cos"):
        if name.endswith(wave):
            return _capital(f"{INPUT_NAMES[name.removesuffix(wave)]} (cycle)")
    for subject in sorted(INPUT_NAMES, key=len, reverse=True):
        if name.startswith(f"{subject}_"):
            kind, _, hours = name.removeprefix(f"{subject}_").partition("_")
            hours = hours.removesuffix("h")
            words = INPUT_NAMES[subject]
            if kind == "lag":
                return _capital(f"{words}, {hours} h earlier")
            if kind == "change":
                return _capital(f"{words}, change in {hours} h")
            if kind in STATISTICS:
                return _capital(f"{words}, {STATISTICS[kind]} of {hours} h")
    return name


def _capital(text: str) -> str:
    return text[0].upper() + text[1:]
