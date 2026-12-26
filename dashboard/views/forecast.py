"""One metric at a time: the next 24 hours, and how earlier forecasts turned out."""

import pandas as pd
import streamlit as st

import charts
from aabohawa.config import load_config
from look import empty, local
from metrics import METRICS, MODELS
from shape import FALLBACK, average_errors, observed, past_forecasts

tables, forecast, now = (st.session_state[name] for name in ("tables", "forecast", "now"))
actual = observed(tables["observations"])


def alert_limits(metric: str) -> list[tuple[float, str]]:
    """The alert limits on this metric, from the same settings that the Alert Agent uses."""
    names = {"wind_kmh": "wind_speed"}
    limits = []
    for rule in load_config()["alerts"]["rules"]:
        if names.get(rule["value"], rule["value"]) == metric:
            value = next(rule[kind] for kind in ("above", "at_least", "at_most") if kind in rule)
            limits.append((value, f"{rule['severity'].capitalize()} {METRICS[metric].text(value)}"))
    return limits


st.header("Forecast")
metric = st.selectbox("Metric", METRICS, format_func=lambda name: METRICS[name].label)
details = METRICS[metric]

if forecast is None:
    empty("There is no forecast to show. The page tries again every minute.")
    st.stop()

days = st.segmented_control(
    "Observed days to show before the forecast",
    [1, 2, 7],
    default=2,
    format_func=lambda count: "1 day" if count == 1 else f"{count} days",
)
recent = actual[metric][actual.index > forecast.index[0] - pd.Timedelta(days=days or 2)]
limits = alert_limits(metric)
st.plotly_chart(
    charts.forecast_chart(metric, forecast, recent, limits),
    config=charts.CONFIG,
    theme=None,
    alt=f"Line chart of {details.label}: observed values, the forecast and the baseline",
)
used = forecast[f"{metric}_model"].value_counts()
words = [
    f"{MODELS['baseline'] if name == FALLBACK else MODELS.get(name, name)} for {count} hours"
    for name, count in used.items()
]
note = f"Made by {', '.join(words)}."
if limits:
    note += " Alerts start at: " + ", ".join(text for _, text in limits) + "."
if metric == "rain_probability":
    note += " Observed is 100% in an hour with at least 0.1 mm of rain, and 0% otherwise."
st.caption(note)

st.subheader("Forecast against what happened")
past = past_forecasts(tables["forecast_ledger"], actual, metric)
if past.empty:
    empty("No forecast hour has passed yet. This chart fills up as the hourly runs go on.")
    st.stop()
first, last = local(past.index[0]).date(), local(past.index[-1]).date()
if first < last:
    chosen = st.date_input("Dates", (first, last), min_value=first, max_value=last)
    if len(chosen) == 2:
        dates = pd.Series(past.index.tz_convert(charts.ZONE).date, index=past.index)
        past = past[(dates >= chosen[0]) & (dates <= chosen[1])]
if past.empty:
    empty("There are no finished forecasts on these dates.")
    st.stop()
error, baseline_error = average_errors(past, metric)
one, two, three = st.columns(3)
one.metric("Hours compared", len(past))
two.metric("Average error, forecast", details.text(error))
three.metric("Average error, same as yesterday", details.text(baseline_error))
if len(past) < 72:
    st.caption("Fewer than 72 hours: too few to say how good the forecasts are.")
st.plotly_chart(
    charts.compare_chart(metric, past),
    config=charts.CONFIG,
    theme=None,
    alt=f"Line chart of past forecasts of {details.label} next to observed values",
)
with st.expander("As a table"):
    table = past.sort_index(ascending=False).round(details.decimals)
    table.index = [f"{local(moment):%a %d %b %H:%M}" for moment in table.index]
    st.dataframe(
        table.rename(
            columns={
                "forecast": "Forecast",
                "baseline": "Same as yesterday",
                "observed": "Observed",
            }
        )
    )
