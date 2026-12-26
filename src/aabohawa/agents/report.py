"""Weather Report Agent: one news-style report from the forecasts and alerts."""

import pandas as pd

from aabohawa.agents.alert import ADVICE, COMPASS, describe_window, local_time
from aabohawa.agents.llm import InvalidAnswer, Writer, check_texts, text_schema
from aabohawa.agents.logbook import Logbook
from aabohawa.config import load_config

AGENT = "weather_report_agent"
SECTIONS = ["headline", "summary", "outlook", "advice"]
# With an alert, the advice must name these groups, so that nobody follows advice for others.
GROUPS = ["sensitive groups", "outdoor workers"]

INSTRUCTIONS = """You are the weather editor of a city newspaper. Write today's weather report from
the facts.
- headline: at most 12 words.
- summary: two or three sentences with the main story.
- outlook: one paragraph on the next 24 hours. Cover air quality, temperature, rain, humidity,
  UV and wind.
- advice: two to four sentences. If there are alerts, reword their advice. Say who each piece of
  advice is for: everyone, "sensitive groups" or "outdoor workers", in these words. Do not make it
  stricter or weaker, and do not add other advice. If there are none, say that no alerts are active.
Rules:
- Everything in the facts is a forecast for later. Never write that it has already happened.
- Use only the facts. Do not add places, causes, history, comparisons with other days or other
  hazards.
- Copy every number and time exactly as it is written in the facts. Do not round, convert or
  calculate. Do not use any other number.
- If the list of alerts is empty, do not suggest that there is a warning.
- Plain English, no emojis and no Markdown."""


def is_due(last_report: str | None, new_alerts: list[dict], now: pd.Timestamp) -> tuple[bool, str]:
    """Reports are written once a day, and after every new alert."""
    if new_alerts:
        return True, f"{len(new_alerts)} new alert(s)"
    today = local_time(now)
    if last_report is None:
        return True, "no report yet"
    if (
        local_time(last_report).date() < today.date()
        and today.hour >= load_config()["report"]["daily_hour"]
    ):
        return True, "daily report"
    return False, "today's report is already written, and there is no new alert"


def make_facts(table: pd.DataFrame, alerts: list[dict]) -> dict:
    """The only information the writer gets. Values are already rounded for the reader."""
    zone = load_config()["city"]["timezone"]
    # Each time has its day, because the 24 hours cross midnight.
    time = [f"{moment:%H:%M on %A}" for moment in table.index.tz_convert(zone)]

    def at(column: str, highest: bool) -> str:
        values = table[column].reset_index(drop=True)
        return time[int(values.idxmax() if highest else values.idxmin())]

    def extremes(column: str, unit: str) -> dict:
        return {
            "lowest": f"{table[column].min():.0f}{unit}",
            "lowest_at": at(column, False),
            "highest": f"{table[column].max():.0f}{unit}",
            "highest_at": at(column, True),
        }

    aqi = table["aqi"].max()
    categories = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups")]
    categories += [(200, "unhealthy"), (300, "very unhealthy"), (float("inf"), "hazardous")]
    strongest = int(table["wind_kmh"].reset_index(drop=True).idxmax())
    return {
        "city": load_config()["city"]["name"],
        "date": f"{local_time(table.index[0]):%A, %d %B %Y}",
        "period": f"the next 24 hours, from {time[0]}",
        "air_quality": {
            **extremes("aqi", ""),
            "scale": "US AQI",
            "worst_category": next(name for limit, name in categories if round(aqi) <= limit),
        },
        "temperature": extremes("temperature", " °C"),
        "rain": {
            "highest_chance": f"{table['rain_probability'].max():.0f}%",
            "highest_chance_at": at("rain_probability", True),
            "total": f"{table['precipitation'].sum():.1f} mm",
        },
        "humidity": extremes("humidity", "%"),
        "uv_index": {"highest": f"{table['uv_index'].max():.0f}", "at": at("uv_index", True)},
        "wind": {
            "strongest": f"{table['wind_kmh'].max():.0f} km/h",
            "at": time[strongest],
            "from": COMPASS[round(table["wind_direction"].iloc[strongest] / 45) % 8],
        },
        "alerts": [
            {
                "hazard": alert["title"],
                "severity": alert["severity"],
                "when": describe_window(alert),
                "peak": f"{alert['peak_value']:g} {alert['unit']}",
                "advice": ADVICE[alert["hazard"]],
            }
            for alert in alerts
        ],
    }


def template_report(facts: dict) -> dict:
    air, heat, rain = facts["air_quality"], facts["temperature"], facts["rain"]
    alerts = facts["alerts"]
    if alerts:
        names = " and ".join(dict.fromkeys(f"{a['hazard']} {a['severity']}" for a in alerts))
        headline = f"{names} in {facts['city']}"
        advice = " ".join(
            f"{a['hazard']} {a['severity']}: {a['when']}, peak {a['peak']}." for a in alerts
        )
        advice += " Follow the advice in each alert."
    else:
        headline = f"{facts['city']}: {heat['lowest']} to {heat['highest']}, no alerts"
        advice = "No alerts are active. Plan your day as usual."
    return {
        "headline": headline,
        "summary": f"Temperatures range from {heat['lowest']} to {heat['highest']}. "
        f"Air quality reaches AQI {air['highest']}, which is {air['worst_category']}.",
        "outlook": f"The temperature is lowest at {heat['lowest_at']} and highest at "
        f"{heat['highest_at']}. The chance of rain is at most {rain['highest_chance']}, with "
        f"{rain['total']} expected. Humidity is between {facts['humidity']['lowest']} and "
        f"{facts['humidity']['highest']}. The UV index peaks at {facts['uv_index']['highest']}. "
        f"The wind reaches {facts['wind']['strongest']} from the {facts['wind']['from']} at "
        f"{facts['wind']['at']}.",
        "advice": advice,
    }


def check_report(answer: dict, facts: dict) -> None:
    """Raise InvalidAnswer if the report cannot be used."""
    check_texts({name: answer[name] for name in SECTIONS}, facts)
    unnamed = [group for group in GROUPS if group not in answer["advice"].lower()]
    if facts["alerts"] and unnamed:
        raise InvalidAnswer(f"advice does not say what is for {' and '.join(unnamed)}")


def write_report(
    table: pd.DataFrame, alerts: list[dict], reason: str, writer: Writer, logbook: Logbook
) -> dict:
    facts = make_facts(table, alerts)
    answer, author = writer.write(
        AGENT,
        INSTRUCTIONS,
        facts,
        text_schema(SECTIONS),
        lambda answer: check_report(answer, facts),
        lambda: template_report(facts),
    )
    logbook.decide(
        AGENT,
        "report written",
        f"24 hourly forecasts and {len(alerts)} active alert(s)",
        f"{reason}. Text by {author}",
    )
    return {**{name: answer[name].strip() for name in SECTIONS}, "written_by": author}
