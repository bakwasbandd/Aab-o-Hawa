"""The next 24 hours at a glance."""

import streamlit as st

from dial_view import sky_dial
from look import alert_card, empty, local
from metrics import METRICS, compass
from shape import HOUR, active_alerts, saved_states

tables, forecast, now = (st.session_state[name] for name in ("tables", "forecast", "now"))

if forecast is None:
    empty("There is no forecast to show. The page tries again every minute.")
    st.stop()

ahead = forecast[forecast.index + HOUR > now]
if ahead.empty:
    st.warning("The last forecast is more than a day old, so all of its hours have passed.")
elif len(ahead) < len(forecast) - 2:
    st.info(
        f"{len(ahead)} of the 24 hours are still ahead. The next run adds the missing ones. "
        "Passed hours are faded on the dial."
    )
sky_dial(forecast, now)

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Alerts")
    alerts = active_alerts(saved_states(tables["forecast_ledger"]), now)
    for alert in alerts:
        alert_card(alert, alert["messages"]["general_public"])
    if not alerts:
        empty("No alerts are active.")
    st.page_link("views/alerts.py", label="Advice for sensitive groups and outdoor workers")
with right:
    st.subheader("Today's report")
    reports = tables["reports"]
    if reports.empty:
        empty("No report has been written in the last two weeks.")
    else:
        report = reports.sort_values("event_time").iloc[-1]
        st.markdown(f"**{report['headline'].replace('$', chr(92) + '$')}**")
        st.write(report["summary"].replace("$", "\\$"))
        st.page_link("views/alerts.py", label="Read the full report")

with st.expander("All 24 hours as a table"):
    shown = forecast[list(METRICS)].copy()
    shown.attrs.clear()
    shown["wind_direction"] = [
        f"{compass(value)} ({value:.0f}°)" for value in shown["wind_direction"]
    ]
    shown.index = [f"{local(moment):%a %H:%M}" for moment in shown.index]
    shown.index.name = "Time"
    st.dataframe(
        shown,
        column_config={
            name: st.column_config.Column(m.label)
            if name == "wind_direction"
            else st.column_config.NumberColumn(
                m.label + (f" ({m.unit})" if m.unit else ""), format=f"%.{m.decimals}f"
            )
            for name, m in METRICS.items()
        },
    )
