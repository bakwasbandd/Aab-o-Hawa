"""Alerts for three audiences, the news-style report, and what the agents did."""

import streamlit as st

from look import alert_card, empty, local, newspaper, timeline
from shape import active_alerts, agent_runs, saved_states

AUDIENCES = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups",
    "outdoor_workers": "Outdoor workers",
}
tables, now = st.session_state["tables"], st.session_state["now"]
ledger, reports, history = tables["forecast_ledger"], tables["reports"], tables["alerts"]

st.header("Alerts")
audience = st.segmented_control(
    "Advice for",
    AUDIENCES,
    default="general_public",
    required=True,
    format_func=AUDIENCES.get,
    help="Sensitive groups are children, older people, pregnant women, and people with heart "
    "or lung disease.",
)
alerts = active_alerts(saved_states(ledger), now)
for alert in alerts:
    alert_card(alert, alert["messages"][audience])
if not alerts:
    empty("No alerts are active. All six metrics are checked every time the agents run.")

if not history.empty:
    with st.expander("Alerts of the last two weeks"):
        rows = history[history["audience"] == audience].sort_values("event_time", ascending=False)
        st.dataframe(
            {
                "Sent": [f"{local(moment):%a %d %b %H:%M}" for moment in rows["event_time"]],
                "Level": rows["severity"].str.capitalize().tolist(),
                "Message": rows["message"].tolist(),
                "Rule": rows["rule"].tolist(),
            }
        )

st.header("Weather report")
if reports.empty:
    empty("No report has been written in the last two weeks.")
else:
    reports = reports.sort_values("event_time", ascending=False)
    numbers = dict(enumerate(reports["event_time"]))
    chosen = 0
    if len(reports) > 1:
        chosen = st.selectbox(
            "Edition", numbers, format_func=lambda n: f"{local(numbers[n]):%A %d %B, %H:%M}"
        )
    report = reports.iloc[chosen]
    newspaper(report.to_dict())
    st.caption(
        f"Written by {report['written_by']} from the forecasts and alerts. Every number is "
        "checked against them before the report is accepted."
    )

st.header("Agent activity")
runs = agent_runs(tables["agent_decisions"], tables["agent_calls"], ledger)
if runs:
    st.write("The newest runs of the agents. Open one to see what each agent decided, and why.")
    timeline(runs)
else:
    empty("The agents have not run in the last two weeks.")
