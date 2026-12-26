"""Alert Agent: fixed rules find the hazards, and an LLM or a template words the messages."""

import operator

import pandas as pd

from aabohawa.agents.llm import InvalidAnswer, Writer, check_texts, text_schema
from aabohawa.agents.logbook import Logbook
from aabohawa.config import load_config

AGENT = "alert_agent"
AUDIENCES = {
    "general_public": "the general public",
    "sensitive_groups": "sensitive groups: children, older people, pregnant women, and people "
    "with heart or lung disease",
    "outdoor_workers": "people who work outdoors",
}
SEVERITIES = ["advisory", "warning", "severe"]
COMPARISONS = {
    "above": (operator.gt, "above"),
    "at_least": (operator.ge, "at least"),
    "at_most": (operator.le, "at most"),
}
# For each hazard: its name, the column shown as the peak, its unit, and decimals.
HAZARDS = {
    "poor_air": ("Poor air quality", "aqi", "AQI", 0),
    "heat": ("High temperature", "temperature", "°C", 0),
    "cold": ("Low temperature", "temperature", "°C", 0),
    "rain": ("Rain", "rain_probability", "% chance of rain", 0),
    "humid_heat": ("Humid heat", "heat_index", "°C heat index", 0),
    "dry_air": ("Very dry air", "humidity", "% humidity", 0),
    "strong_sun": ("Strong sun", "uv_index", "UV index", 0),
    "strong_wind": ("Strong wind", "wind_kmh", "km/h", 0),
}
LOW_IS_BAD = {"cold", "dry_air"}
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# The approved advice. The LLM may only reword it, and the template uses it as it is.
ADVICE = {
    "poor_air": {
        "general_public": "Cut down on long or hard activity outdoors.",
        "sensitive_groups": "Stay indoors where possible and keep your medicine close.",
        "outdoor_workers": "Wear a well-fitting mask and take breaks indoors.",
    },
    "heat": {
        "general_public": "Drink water often and avoid the midday sun.",
        "sensitive_groups": "Stay in a cool place and have someone check on you.",
        "outdoor_workers": "Move heavy work to cooler hours and rest in the shade.",
    },
    "cold": {
        "general_public": "Dress in warm layers, especially at night.",
        "sensitive_groups": "Keep your home warm and avoid going out in the coldest hours.",
        "outdoor_workers": "Wear layers and take breaks somewhere warm.",
    },
    "rain": {
        "general_public": "Carry an umbrella and allow extra time to travel.",
        "sensitive_groups": "Avoid going out in the rain and watch for slippery ground.",
        "outdoor_workers": "Protect equipment and keep away from exposed electrical wires.",
    },
    "humid_heat": {
        "general_public": "It feels hotter than the thermometer shows. Drink water and slow down.",
        "sensitive_groups": "Stay in a cool, airy place and watch for dizziness.",
        "outdoor_workers": "Take frequent breaks in the shade and drink water often.",
    },
    "dry_air": {
        "general_public": "Drink water and be careful with open flames.",
        "sensitive_groups": "Dry air can irritate the lungs. Drink water often.",
        "outdoor_workers": "Drink water often and protect your eyes from dust.",
    },
    "strong_sun": {
        "general_public": "Use shade, a hat and sunscreen around midday.",
        "sensitive_groups": "Stay out of the sun around midday.",
        "outdoor_workers": "Cover your skin, wear a hat and take breaks in the shade.",
    },
    "strong_wind": {
        "general_public": "Secure loose items outside and keep away from billboards.",
        "sensitive_groups": "Stay indoors while the wind is strong, as it can carry dust.",
        "outdoor_workers": "Stop work at height and secure loose material.",
    },
}

INSTRUCTIONS = """You write short weather alerts for people in a city.
For each alert in the facts, write one message for each audience. Each message has one or two
sentences: what to expect and when, and what that audience should do.
Rules:
- For what to do, reword the advice given for that audience. Do not make it stricter or weaker,
  and do not add other advice.
- Everything in the facts is a forecast for later. Never write that it has already happened.
- Use only the facts. Do not add places, causes, history or other hazards.
- Copy every number and time exactly as it is written in the facts. Do not round, convert or
  calculate. Do not use any other number.
- Do not change how serious an alert is.
- Plain English, no emojis."""


def local_time(moment: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(moment).tz_convert(load_config()["city"]["timezone"])


def describe_window(alert: dict) -> str:
    start, end = local_time(alert["window_start"]), local_time(alert["window_end"])
    if start == end:
        return f"around {start:%H:%M} on {start:%A}"
    if start.date() == end.date():
        return f"{start:%H:%M} to {end:%H:%M} on {start:%A}"
    return f"{start:%H:%M} on {start:%A} to {end:%H:%M} on {end:%A}"


def find_hazards(table: pd.DataFrame) -> list[dict]:
    """Apply the rules. Return one alert per hazard and time window."""
    settings = load_config()["alerts"]
    gap = pd.Timedelta(hours=settings["merge_gap_hours"])
    levels: dict[str, pd.DataFrame] = {}
    for rule in settings["rules"]:
        kind = next(name for name in COMPARISONS if name in rule)
        compare, words = COMPARISONS[kind]
        met = compare(table[rule["value"]], rule[kind])
        rows = pd.DataFrame(
            {
                "level": SEVERITIES.index(rule["severity"]),
                "metric": rule["metric"],
                "rule": f"{rule['value']} {words} {rule[kind]}",
            },
            index=table.index[met],
        )
        previous = levels.get(rule["hazard"])
        levels[rule["hazard"]] = rows if previous is None else pd.concat([previous, rows])

    alerts = []
    for hazard, rows in levels.items():
        # The most serious rule wins in each hour.
        hourly = rows.sort_values("level").groupby(level=0).last()
        if hourly.empty:
            continue
        window = (hourly.index.to_series().diff() > gap).cumsum()
        for _, part in hourly.groupby(window.to_numpy()):
            alerts.append(_make_alert(hazard, part, table))
    return alerts


def _make_alert(hazard: str, hours: pd.DataFrame, table: pd.DataFrame) -> dict:
    title, column, unit, decimals = HAZARDS[hazard]
    values = table.loc[hours.index[0] : hours.index[-1], column]
    peak_time = values.idxmin() if hazard in LOW_IS_BAD else values.idxmax()
    top = hours[hours["level"] == hours["level"].max()].iloc[0]
    severity = SEVERITIES[int(top["level"])]
    alert = {
        "id": f"{hazard}-{hours.index[0]:%Y%m%d%H}-{severity}",
        "metric": top["metric"],
        "hazard": hazard,
        "title": title,
        "severity": severity,
        "window_start": hours.index[0].isoformat(),
        "window_end": hours.index[-1].isoformat(),
        "peak_value": round(float(values[peak_time]), decimals or None),
        "peak_time": peak_time.isoformat(),
        "unit": unit,
        "rule": top["rule"],
    }
    if hazard == "strong_wind":
        degrees = table.loc[peak_time, "wind_direction"]
        alert["wind_from"] = COMPASS[round(degrees / 45) % 8]
    if hazard == "rain":
        total = table.loc[hours.index[0] : hours.index[-1], "precipitation"].sum()
        alert["rain_mm"] = round(float(total), 1)
    return alert


def update_alerts(
    found: list[dict], active: list[dict], now: pd.Timestamp
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compare with the alerts already active. Return (active now, new, withdrawn).

    An alert is new when no active alert has the same hazard at an overlapping time, or when
    it has become more serious. Anything else is the same alert, and is not sent again.
    """
    gap = pd.Timedelta(hours=load_config()["alerts"]["merge_gap_hours"])
    current, new, matched, kept = [], [], set(), {}
    for alert in found:
        same = [
            old
            for old in active
            if old["hazard"] == alert["hazard"]
            and pd.Timestamp(old["window_start"]) <= pd.Timestamp(alert["window_end"]) + gap
            and pd.Timestamp(alert["window_start"]) <= pd.Timestamp(old["window_end"]) + gap
        ]
        matched.update(old["id"] for old in same)
        known = max(same, key=lambda old: SEVERITIES.index(old["severity"]), default=None)
        if known and SEVERITIES.index(alert["severity"]) <= SEVERITIES.index(known["severity"]):
            # Keep the text that was sent, and follow the window as it moves. The window can
            # also split in two, when the forecast drops below the limit for a few hours. That is
            # still one alert.
            if known["id"] not in kept:
                kept[known["id"]] = dict(known)
                current.append(kept[known["id"]])
            kept[known["id"]]["window_end"] = alert["window_end"]
        else:
            current.append(alert)
            new.append(alert)
    withdrawn = [
        old for old in active if old["id"] not in matched and pd.Timestamp(old["window_end"]) > now
    ]
    return current, new, withdrawn


def _facts(alert: dict) -> dict:
    facts = {
        "id": alert["id"],
        "hazard": alert["title"],
        "severity": alert["severity"],
        "when": describe_window(alert),
        "peak": f"{alert['peak_value']:g} {alert['unit']}",
        "peak_at": f"{local_time(alert['peak_time']):%H:%M on %A}",
        "advice": ADVICE[alert["hazard"]],
    }
    if "wind_from" in alert:
        facts["wind_from"] = alert["wind_from"]
    if "rain_mm" in alert:
        facts["expected_rain"] = f"{alert['rain_mm']:g} mm"
    return facts


def template_message(alert: dict, audience: str) -> str:
    wind = f" from the {alert['wind_from']}" if "wind_from" in alert else ""
    return (
        f"{alert['title']} {alert['severity']}, {describe_window(alert)}: up to "
        f"{alert['peak_value']:g} {alert['unit']}{wind}. {ADVICE[alert['hazard']][audience]}"
        if alert["hazard"] not in LOW_IS_BAD
        else f"{alert['title']} {alert['severity']}, {describe_window(alert)}: down to "
        f"{alert['peak_value']:g} {alert['unit']}. {ADVICE[alert['hazard']][audience]}"
    )


def write_messages(alerts: list[dict], writer: Writer) -> str:
    """Add a message per audience to each alert. Return who wrote them."""
    facts = {
        "city": load_config()["city"]["name"],
        "audiences": AUDIENCES,
        "alerts": [_facts(alert) for alert in alerts],
    }
    schema = {
        "type": "object",
        "properties": {
            "alerts": {"type": "array", "items": text_schema(["id", *AUDIENCES])},
        },
        "required": ["alerts"],
        "additionalProperties": False,
    }

    def check(answer: dict) -> None:
        written = {item["id"]: item for item in answer["alerts"]}
        if set(written) != {alert["id"] for alert in alerts}:
            raise InvalidAnswer("the answer does not cover exactly the given alerts")
        for one in facts["alerts"]:
            texts = {name: written[one["id"]][name] for name in AUDIENCES}
            check_texts(texts, {k: v for k, v in one.items() if k != "id"})

    def template() -> dict:
        return {
            "alerts": [
                {"id": alert["id"], **{name: template_message(alert, name) for name in AUDIENCES}}
                for alert in alerts
            ]
        }

    answer, author = writer.write(AGENT, INSTRUCTIONS, facts, schema, check, template)
    written = {item["id"]: item for item in answer["alerts"]}
    for alert in alerts:
        alert["messages"] = {name: written[alert["id"]][name].strip() for name in AUDIENCES}
        alert["written_by"] = author
    return author


def run_alerts(
    table: pd.DataFrame, active: list[dict], now: pd.Timestamp, writer: Writer, logbook: Logbook
) -> tuple[list[dict], list[dict]]:
    """Return the alerts active now, and the new ones among them."""
    found = find_hazards(table)
    current, new, withdrawn = update_alerts(found, active, now)
    inputs = f"24 hourly forecasts from {table.index[0]:%Y-%m-%d %H:%M} UTC, {len(active)} active"
    if new:
        author = write_messages(new, writer)
        for alert in new:
            logbook.decide(
                AGENT,
                f"new {alert['severity']}: {alert['title'].lower()}",
                inputs,
                f"{alert['rule']}, peak {alert['peak_value']:g} {alert['unit']}, "
                f"{describe_window(alert)}. Text by {author}",
            )
    for alert in withdrawn:
        logbook.decide(
            AGENT, f"withdrawn: {alert['title'].lower()}", inputs, "no longer in the forecast"
        )
    if not new:
        reason = f"{len(current)} still active, already sent" if current else "no rule was met"
        logbook.decide(AGENT, "no new alert", inputs, reason)
    return current, new


def alert_rows(alerts: list[dict], run_id: str) -> pd.DataFrame:
    """Rows for the alerts table: one per alert and audience."""
    now = pd.Timestamp.now("UTC").floor("s")
    return pd.DataFrame(
        [
            {
                "alert_id": alert["id"],
                "audience": audience,
                "run_id": run_id,
                "event_time": now,
                "metric": alert["metric"],
                "hazard": alert["hazard"],
                "severity": alert["severity"],
                "window_start": pd.Timestamp(alert["window_start"]),
                "window_end": pd.Timestamp(alert["window_end"]),
                "peak_value": float(alert["peak_value"]),
                "unit": alert["unit"],
                "rule": alert["rule"],
                "message": message,
                "written_by": alert["written_by"],
            }
            for alert in alerts
            for audience, message in alert["messages"].items()
        ]
    )
