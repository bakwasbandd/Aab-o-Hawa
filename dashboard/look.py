"""Shared pieces of the page: styles, header, and small blocks of HTML.

Everything that comes from the tables goes through escape(), because some of it was written
by an LLM.
"""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from aabohawa.config import load_config

ZONE = load_config()["city"]["timezone"]
STALE_HOURS = 3

STYLE = Path(__file__).parent / "style.css"

LEVELS = {"advisory": "Advisory", "warning": "Warning", "severe": "Severe"}


def local(moment) -> pd.Timestamp:
    return pd.Timestamp(moment).tz_convert(ZONE)


def ago(moment: pd.Timestamp, now: pd.Timestamp) -> str:
    minutes = int((now - moment).total_seconds() // 60)
    if minutes < 2:
        return "just now"
    if minutes < 90:
        return f"{minutes} minutes ago"
    hours = round(minutes / 60)
    return f"{hours} hours ago" if hours < 48 else f"{round(hours / 24)} days ago"


def is_stale(issued: pd.Timestamp | None, now: pd.Timestamp) -> bool:
    return issued is None or now - issued > pd.Timedelta(hours=STALE_HOURS)


def masthead(issued: pd.Timestamp | None, failed: list[str], now: pd.Timestamp) -> None:
    city = load_config()["city"]
    if issued is None:
        status = "<span class='stale'>No forecast could be read yet</span>"
    else:
        status = f"Last forecast {local(issued):%A %H:%M}, {ago(issued, now)}"
        if is_stale(issued, now):
            status = f"<span class='stale'>{status}</span>"
    if failed and issued is not None:
        status += (
            "<br><span class='stale'>The data store is down. Showing the last good data</span>"
        )
    place = f"{escape(city['name'])}, {escape(city['country'])}"
    st.html(STYLE)
    st.html(
        f"""<header class="masthead"><span class="name">Aab-o-Hawa</span>
        <span class="urdu" lang="ur" dir="rtl">آب و ہوا</span>
        <span class="place">{place}<br>{status}</span></header>"""
    )


def empty(text: str) -> None:
    st.html(f"<div class='empty'>{escape(text)}</div>")


def window(alert: dict) -> str:
    start, end = local(alert["window_start"]), local(alert["window_end"])
    if start == end:
        return f"around {start:%H:%M} on {start:%A}"
    if start.date() == end.date():
        return f"{start:%H:%M} to {end:%H:%M} on {start:%A}"
    return f"{start:%H:%M} on {start:%A} to {end:%H:%M} on {end:%A}"


def alert_card(alert: dict, message: str) -> None:
    """An alert. Its level is shown by shape and by word, not only by colour."""
    level = alert["severity"]
    peak = f"Peak {alert['peak_value']:g} {alert['unit']}"
    st.html(
        f"""<article class="alert {escape(level)}"><span class="shape" aria-hidden="true">!</span>
        <div><span class="level">{LEVELS[level]}</span>
        <span class="title">{escape(alert["title"])}</span><p>{escape(message)}</p>
        <p class="detail">{escape(window(alert))}. {escape(peak)}.
        Rule: {escape(alert["rule"])}. Text by {escape(alert["written_by"])}.</p></div></article>"""
    )


def newspaper(report: dict) -> None:
    when = local(report["event_time"])
    st.html(
        f"""<article class="paper"><div class="dateline"><span>Karachi, {when:%A, %d %B %Y}</span>
        <span>Issued {when:%H:%M}</span></div><h2>{escape(report["headline"])}</h2>
        <p class="lead">{escape(report["summary"])}</p><div class="columns">
        <h3>The next 24 hours</h3><p>{escape(report["outlook"])}</p>
        <h3>What to do</h3><p>{escape(report["advice"])}</p></div></article>"""
    )


def timeline(runs: list[dict]) -> None:
    """Agent runs, newest first. The newest one is open."""
    parts = []
    for number, run in enumerate(runs):
        marks = sum(step["fallback"] for step in run["steps"])
        calls = sum(len(step["calls"]) for step in run["steps"])
        summary = f"{len(run['steps'])} steps, {calls} LLM call{'' if calls == 1 else 's'}, " + (
            f"<span class='mark'>fallback used in {marks}</span>" if marks else "no fallback"
        )
        steps = "".join(_step(step) for step in run["steps"])
        parts.append(
            f"<details class='run' {'open' if number == 0 else ''}><summary>"
            f"<b>{local(run['time']):%a %d %b, %H:%M}</b><span class='meta'>{summary}</span>"
            f"</summary><ol>{steps}</ol></details>"
        )
    st.html("".join(parts))


def _step(step: dict) -> str:
    decisions = step["decisions"]
    first = f"{escape(decisions[0][0])}<div class='meta'>{escape(decisions[0][1])}</div>"
    if len(decisions) > 1:
        rows = "".join(f"<div>{escape(what)}: {escape(why)}</div>" for what, why in decisions)
        first = f"<details><summary>{len(decisions)} decisions</summary>{rows}</details>"
    facts = [] if step["seconds"] is None else [f"took {step['seconds']:.1f} s"]
    for call in step["calls"]:
        result = "answered" if call["status"] == "ok" else "rejected or failed"
        facts.append(f"{escape(call['model'])} {result} in {call['latency_seconds']:.1f} s")
    mark = "<span class='mark'> Fallback used</span>" if step["fallback"] else ""
    return (
        f"<li class='{'fallback' if step['fallback'] else ''}'><b>{escape(step['name'])}</b>{mark}"
        f"<div>{first}</div><div class='meta'>{'. '.join(facts)}</div></li>"
    )
