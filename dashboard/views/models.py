"""How the models compare, and why a forecast is what it is."""

import pandas as pd
import streamlit as st

import charts
from aabohawa.training.evaluate import deciding_score
from look import empty, local
from metrics import METRICS, MODELS
from shape import model_scores, newest_run

SCORES = {"rmse": "RMSE", "brier": "Brier score", "angular_error": "Average angle error (°)"}
PARTS = {"wind_u": "West–east part", "wind_v": "South–north part"}

tables = st.session_state["tables"]
metrics, explanations = tables["model_metrics"], tables["explanations"]

st.header("Model lab")
metric = st.selectbox("Metric", METRICS, format_func=lambda name: METRICS[name].label)
scores = model_scores(metrics, metric)
if scores.empty:
    empty("No training run could be read.")
    st.stop()

decided_by = SCORES[deciding_score(metric)]
best, used = scores.iloc[0], scores[scores["in_use"]].iloc[0]
st.subheader("Which model is best?")
st.markdown(
    f"**{best['name']}** has the lowest error, {best['better_by']:.0f}% below the baseline. "
    + (
        "It is the model in use."
        if used["model"] == best["model"]
        else f"The model in use is **{used['name']}**, because the new one did not beat it."
    )
)
st.plotly_chart(
    charts.model_bars(scores, f"{decided_by}, lower is better"),
    config=charts.CONFIG,
    theme=None,
    alt=f"Bar chart of the {decided_by} of each model",
)
st.caption(
    f"Trained {local(best['event_time']):%d %B %Y, %H:%M}. Scored on "
    f"{best['hours']:,} hours that no model was trained on, from "
    f"{local(best['validation_start']):%d %B %Y} to {local(best['validation_end']):%d %B %Y}. "
    + (
        "Scores are in the stored units (m/s), not km/h."
        if metric in ("wind_speed", "wind_direction")
        else ""
    )
)
columns = {"name": "Model", "rmse": "RMSE", "mae": "MAE", "r2": "R²", "brier": "Brier score"}
columns |= {"angular_error": "Angle error (°)", "better_by": "Better than baseline (%)"}
table = scores[list(columns)].dropna(axis=1, how="all").rename(columns=columns)
number = st.column_config.NumberColumn
st.dataframe(
    table,
    hide_index=True,
    column_config={
        name: number(format="%.1f" if "%" in name else "%.3g") for name in table.columns[1:]
    },
)

runs = metrics[metrics["metric"] == metric].copy()
if runs["run_id"].nunique() > 1:
    st.subheader("Over all training runs")
    runs["score"] = runs[deciding_score(metric)]
    st.plotly_chart(
        charts.score_history(runs, decided_by),
        config=charts.CONFIG,
        theme=None,
        alt=f"Line chart of the {decided_by} of each model in every training run",
    )

st.subheader("What the model looks at")
rows = newest_run(explanations)
names = METRICS[metric].explained_as
if rows.empty or not rows["metric"].isin(names).any():
    empty("There are no explanations for this model. The baseline has nothing to explain.")
    st.stop()
name = names[0]
if len(names) > 1:
    st.caption("The model predicts the wind in two parts, and the direction follows from them.")
    name = st.segmented_control(
        "Part", names, default=names[0], required=True, format_func=PARTS.get
    )
rows = rows[rows["metric"] == name]
model = rows["model"].iloc[0]
overall = rows[rows["kind"] == "global"].sort_values("importance_rank").head(10)
if model == "sarimax":
    st.write(
        "SARIMAX only uses the past of the metric itself. These are its coefficients: the larger "
        "the bar, the more that part of the past counts."
    )
    unit = "Size of the coefficient"
else:
    st.write("The ten inputs that change this model's forecasts the most, by SHAP value.")
    unit = "Average effect on the forecast"
st.plotly_chart(
    charts.importance_bars(overall, unit),
    config=charts.CONFIG,
    theme=None,
    alt="Bar chart of the most important inputs",
)

local_rows = rows[rows["kind"] == "forecast"]
st.subheader("Why this forecast?")
if local_rows.empty:
    empty(f"{MODELS[model]} has no separate reasons for each hour.")
    st.stop()
hours = sorted(local_rows["target_unix_time"].unique())
hour = st.select_slider(
    "Forecast for",
    hours,
    format_func=lambda seconds: f"{local(pd.Timestamp(seconds, unit='s', tz='UTC')):%a %H:%M}",
)
st.plotly_chart(
    charts.reason_bars(
        local_rows[local_rows["target_unix_time"] == hour].sort_values("importance_rank"),
        "Effect on the forecast",
    ),
    config=charts.CONFIG,
    theme=None,
    alt="Bar chart of what pushed this forecast up or down",
)
st.caption(
    "Green bars pushed the forecast up and red bars pushed it down. Each label shows the input's "
    "value 24 hours before the forecast hour. Reasons are calculated once a day, when the models "
    f"are trained, for the 24 hours after that: {local(rows['event_time'].iloc[0]):%d %B, %H:%M}."
)
