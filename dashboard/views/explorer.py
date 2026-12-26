"""Two years of observations: the data analysis, to explore."""

import pandas as pd
import streamlit as st

import charts
from look import empty, local
from metrics import METRICS
from shape import missing_hours, observed

FINDINGS = {
    "aqi": [
        "The air is rarely clean. About three quarters of all hours are Moderate, and almost a "
        "quarter are above 100.",
        "Winter is the polluted season. December averages about 111, and September about 76.",
        "There is little daily pattern, because the index uses a 24-hour average. The exception is "
        "late afternoon in spring and autumn, when ozone sets the index.",
    ],
    "temperature": [
        "May and June are the hottest months, at about 30 °C on average. January is the "
        "coldest, at about 19 °C.",
        "In the monsoon, clouds and sea air keep days and nights close together.",
        "Yesterday's value is already very close, which makes the baseline hard to beat.",
    ],
    "rain_probability": [
        "It is dry 93% of the time.",
        "Rain is concentrated in June to September.",
        "Rain 24 hours before makes rain several times more likely.",
    ],
    "precipitation": [
        "Most wet hours are drizzle. The median is 0.1 mm.",
        "The two years are very different: 2025 had about three times the rain of 2026.",
        "The amount says almost nothing about the amount a day later.",
    ],
    "humidity": [
        "The monsoon is humid and steady, around 77%. Winter is dry and changeable, around 50%.",
        "Nights are about 30 points more humid than afternoons.",
    ],
    "uv_index": [
        "UV follows the sun, so it is the most regular metric.",
        "Clouds in the monsoon are the main disturbance.",
        "The two sources disagree. We use CAMS, because the other one never passes 7.85, while "
        "published values for Karachi reach 11 to 12.",
    ],
    "wind_speed": [
        "The sea breeze shows clearly: wind peaks in the afternoon, and is strongest in June.",
        "The highest hourly value in two years is 27 km/h. Gusts do not appear in this data.",
    ],
    "wind_direction": [
        "In spring and the monsoon the wind comes mostly from the west and southwest.",
        "In winter it turns to the north and northeast, and brings dry inland air. That is also "
        "the season of high AQI.",
    ],
}

source = st.session_state["history"]
st.header("Data explorer")
if source.is_due:
    with st.spinner("Reading two years of data. The first time takes about 15 seconds."):
        history = observed(source.get()["observations"])
else:
    history = observed(source.get()["observations"])
if history.empty:
    empty("The history could not be read. The page tries again every minute.")
    st.stop()

first, last = local(history.index[0]).date(), local(history.index[-1]).date()
left, right = st.columns(2)
metric = left.selectbox("Metric", METRICS, format_func=lambda name: METRICS[name].label)
dates = right.date_input("Dates", (first, last), min_value=first, max_value=last)
if len(dates) != 2:
    st.info("Choose the last day too.")
    st.stop()
start = pd.Timestamp(dates[0], tz=charts.ZONE)
end = pd.Timestamp(dates[1], tz=charts.ZONE) + pd.Timedelta(days=1)
chosen = history[(history.index >= start) & (history.index < end)]
series, details = chosen[metric].dropna(), METRICS[metric]
if series.empty:
    empty("There is no data on these dates.")
    st.stop()


def show(figure, alt: str) -> None:
    st.plotly_chart(figure, config=charts.CONFIG, theme=None, alt=alt)


if metric == "wind_direction":
    st.subheader("Where the wind comes from")
    show(charts.wind_rose(chosen["wind_speed"], chosen["wind_direction"]), "Wind rose")
else:
    cells = st.columns(4)
    cells[0].metric("Average", details.text(series.mean()))
    cells[1].metric("Lowest", details.text(series.min()))
    cells[2].metric("Highest", details.text(series.max()))
    cells[3].metric("Hours without a value", int(chosen[metric].isna().sum()))
    st.subheader("Over time")
    if metric == "rain_probability":
        st.caption("The share of hours with at least 0.1 mm of rain.")
    show(charts.series_chart(series, details.unit), f"{details.label} over time")
    one, two = st.columns(2)
    with one:
        st.subheader("By month and hour")
        show(charts.month_hour_heatmap(series, details.unit), "Average by month and hour")
    with two:
        st.subheader("How often each value occurs")
        show(charts.histogram(series, details.unit), f"Histogram of {details.label}")

st.subheader("What we found in two years of data")
st.markdown("\n".join(f"- {text}" for text in FINDINGS[metric]))
st.caption(
    "From the full analysis of 24 December 2024 to 24 December 2026, in notebooks/eda.ipynb. "
    '"Observed" values come from weather and air-quality models for the city, not from '
    "instruments on the ground."
)

st.subheader("How the metrics move together")
related = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed"]
related += ["pressure", "cloud_cover"]
if len(chosen) >= 48:
    show(charts.correlations(chosen[related]), "Correlation between metrics")
    st.caption(
        "1 means that two metrics rise and fall together, −1 that one falls when the other "
        "rises, and 0 that they are not related. AQI is highest in still, dry winter air."
    )
else:
    empty("Choose at least two days to compare metrics.")

st.subheader("Data quality")
sources = chosen[f"{'precipitation' if metric == 'rain_probability' else metric}_source"]
counts = sources.value_counts()
names = {"openmeteo": "Open-Meteo", "cams": "CAMS (Open-Meteo)", "openweather": "OpenWeather"}
st.write(
    f"{len(chosen):,} hours, {missing_hours(chosen)} hours missing in between. Source: "
    + ", ".join(f"{names.get(name, name)} for {count:,} hours" for name, count in counts.items())
    + "."
)
