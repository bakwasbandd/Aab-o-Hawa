"""The public dashboard. Run it with: streamlit run dashboard/app.py"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
# The host installs only dashboard/requirements.txt, so the package is used from its folder.
if str(HERE.parent / "src") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "src"))

import look  # noqa: E402
import tables  # noqa: E402
from shape import newest_forecast  # noqa: E402

st.set_page_config(page_title="Aab-o-Hawa: Karachi, next 24 hours", page_icon="🌤️", layout="wide")


# One copy for all visitors.
@st.cache_resource(show_spinner=False)
def live() -> tables.LastGood:
    return tables.live_tables()


@st.cache_resource(show_spinner=False)
def history() -> tables.LastGood:
    return tables.history_tables()


pages = [
    st.Page(HERE / "views" / f"{name}.py", title=title, icon=icon, default=name == "now")
    for name, title, icon in [
        ("now", "Now", ":material/schedule:"),
        ("forecast", "Forecast", ":material/show_chart:"),
        ("alerts", "Alerts and report", ":material/campaign:"),
        ("explorer", "Data explorer", ":material/query_stats:"),
        ("models", "Model lab", ":material/science:"),
        ("health", "System health", ":material/monitor_heart:"),
    ]
]
page = st.navigation(pages, position="top")

source = live()
if source.is_due:
    with st.spinner("Reading the newest data. The first time takes about 20 seconds."):
        newest = source.get()
else:
    newest = source.get()

now = pd.Timestamp.now("UTC")
forecast = newest_forecast(newest["forecast_ledger"])
st.session_state.update(tables=newest, forecast=forecast, now=now, history=history())
look.masthead(None if forecast is None else forecast.attrs["issued"], newest.failed, now)
page.run()

st.caption(
    "Forecasts by this project's own models. Not an official warning service. Data: "
    "[Open-Meteo](https://open-meteo.com/) (CC BY 4.0), [OpenWeather](https://openweathermap.org/) "
    "and the [World Air Quality Index Project](https://aqicn.org/)."
)
