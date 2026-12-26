"""Plotly charts. Each function returns a figure. Times are shown in local time."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from look import ZONE
from metrics import METRICS, MODELS, input_label

INK, SOFT, GRID, PAPER = "#10394C", "#4B6C7A", "#DCE7E9", "#FFFFFF"
TEAL, SAFFRON, INDIGO, HIBISCUS, GREY = "#00918A", "#D0741A", "#3F5BA9", "#C8385A", "#8798A0"
# A model keeps its colour in every chart. Checked for colour-blind readers.
MODEL_COLOURS = {
    "baseline": GREY,
    "random_forest": TEAL,
    "ridge": SAFFRON,
    "sarimax": INDIGO,
    "lstm": HIBISCUS,
}
SEQUENTIAL = ["#E6F3F2", "#9BD0CC", "#4FAAA5", "#0C7F7A", "#0B4F56", "#0B2F3D"]
DIVERGING = [HIBISCUS, "#E6A3B1", "#EEF1F1", "#8FC9C5", "#00756F"]
CONFIG = {"displayModeBar": False, "responsive": True}


def plain(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Local time without a zone, so that every browser shows Karachi time."""
    return index.tz_convert(ZONE).tz_localize(None)


def figure(height: int = 340, unit: str = "", legend: bool = False) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 40 if legend else 16, "b": 8},
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font={"family": "Hanken Grotesk, sans-serif", "size": 14, "color": INK},
        hovermode="x unified",
        hoverlabel={"bgcolor": PAPER, "bordercolor": GRID, "font": {"color": INK, "size": 14}},
        showlegend=legend,
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None},
        bargap=0.3,
        dragmode=False,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, tickfont={"color": SOFT})
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        automargin=True,
        tickfont={"color": SOFT},
        title={"text": unit, "font": {"color": SOFT, "size": 13}},
    )
    return fig


def _line(fig: go.Figure, series: pd.Series, name: str, colour: str, unit: str, width=2, **more):
    fig.add_scatter(
        x=plain(series.index),
        y=series.to_numpy(),
        name=name,
        mode=more.pop("mode", "lines"),
        line={"color": colour, "width": width},
        hovertemplate=f"<b>%{{y:.1f}}</b> {unit}",
        **more,
    )


def limit(fig: go.Figure, hours: pd.DatetimeIndex, value: float, text: str) -> None:
    """A dashed line for an alert limit. Its name and number are in the legend."""
    fig.add_scatter(
        x=plain(hours[[0, -1]]),
        y=[value, value],
        name=text,
        mode="lines",
        line={"color": SOFT, "width": 1.5, "dash": "6px,4px"},
        hoverinfo="skip",
    )


def forecast_chart(
    metric: str, forecast: pd.DataFrame, actual: pd.Series, limits: list[tuple[float, str]]
) -> go.Figure:
    unit = METRICS[metric].unit
    fig = figure(380, METRICS[metric].label + (f" ({unit})" if unit else ""), legend=True)
    # Directions jump from 359° to 0°, so they are points and not a line.
    mode = "markers" if metric == "wind_direction" else "lines"
    size = {"size": 8}
    _line(fig, actual, "Observed", INK, unit, mode=mode, marker=size)
    baseline = forecast[f"{metric}_baseline"]
    _line(fig, baseline, "Same as yesterday", GREY, unit, mode=mode, marker=size)
    _line(fig, forecast[metric], "Forecast", TEAL, unit, 3, mode=mode, marker=size)
    if metric == "wind_direction":
        fig.update_yaxes(range=[0, 360], tickvals=[0, 90, 180, 270, 360])
        fig.update_yaxes(ticktext=["N", "E", "S", "W", "N"])
    values = pd.concat([forecast[metric], baseline, actual]).dropna()
    for value, text in limits:
        # A limit far away from the data would squash the chart. The page names it instead.
        if values.min() * 0.75 <= value <= values.max() * 1.25:
            limit(fig, actual.index.union(forecast.index), value, text)
    fig.update_xaxes(tickformat="%H:%M\n%a %d")
    return fig


def compare_chart(metric: str, table: pd.DataFrame) -> go.Figure:
    unit = METRICS[metric].unit
    fig = figure(340, unit, legend=True)
    options = {"mode": "lines+markers", "marker": {"size": 8}}
    if metric == "wind_direction":
        options["mode"] = "markers"
    _line(fig, table["observed"], "Observed", INK, unit, **options)
    _line(fig, table["baseline"], "Same as yesterday", GREY, unit, **options)
    _line(fig, table["forecast"], "Forecast", TEAL, unit, **options)
    fig.update_xaxes(tickformat="%H:%M\n%a %d")
    return fig


def bars(
    names: list[str], values: list[float], colours, texts: list[str], unit: str, height=None
) -> go.Figure:
    """Horizontal bars, first one on top, each with its value at the end."""
    fig = figure(height or 60 + 34 * len(names), "")
    fig.add_bar(
        x=values,
        y=names,
        orientation="h",
        width=0.62,
        marker={"color": colours, "cornerradius": 4},
        text=texts,
        textposition="outside",
        cliponaxis=False,
        textfont={"color": INK},
        hovertemplate="%{y}: <b>%{text}</b><extra></extra>",
    )
    low, high = min([0, *values]), max([0, *values])
    room = 0.16 * (high - low or 1)
    fig.update_xaxes(
        title={"text": unit, "font": {"color": SOFT, "size": 13}},
        range=[low - (room if low < 0 else 0), high + room],
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, title=None, ticksuffix="  ")
    fig.update_yaxes(tickfont={"color": INK})
    fig.update_layout(hovermode="closest")
    return fig


def model_bars(scores: pd.DataFrame, unit: str) -> go.Figure:
    return bars(
        [MODELS[model] for model in scores["model"]],
        scores["score"].tolist(),
        [MODEL_COLOURS[model] for model in scores["model"]],
        [f"{value:.3g}" for value in scores["score"]],
        unit,
    )


def score_history(table: pd.DataFrame, unit: str) -> go.Figure:
    """The deciding score of every model in every training run."""
    fig = figure(320, unit, legend=True)
    for model, part in table.groupby("model"):
        part = part.sort_values("event_time")
        fig.add_scatter(
            x=plain(pd.DatetimeIndex(part["event_time"])),
            y=part["score"],
            name=MODELS[model],
            mode="lines+markers",
            line={"color": MODEL_COLOURS[model], "width": 2},
            marker={"size": 8},
            hovertemplate="<b>%{y:.3g}</b>",
        )
    fig.update_xaxes(tickformat="%H:%M\n%d %b")
    return fig


def importance_bars(rows: pd.DataFrame, unit: str) -> go.Figure:
    names = [input_label(name) for name in rows["feature"]]
    texts = [f"{value:.2g}" for value in rows["contribution"]]
    return bars(names, rows["contribution"].tolist(), TEAL, texts, unit)


def reason_bars(rows: pd.DataFrame, unit: str) -> go.Figure:
    """What pushed one forecast up or down."""
    names = [
        f"{input_label(name)} = {value:.3g}"
        for name, value in zip(rows["feature"], rows["feature_value"], strict=True)
    ]
    colours = [TEAL if value >= 0 else HIBISCUS for value in rows["contribution"]]
    texts = [f"{value:+.2g}" for value in rows["contribution"]]
    return bars(names, rows["contribution"].tolist(), colours, texts, unit)


def series_chart(series: pd.Series, unit: str) -> go.Figure:
    """Hourly values, or daily averages with their range when there are too many."""
    if len(series) <= 24 * 45:
        fig = figure(340, unit)
        _line(fig, series, "Hourly value", TEAL, unit)
        return fig
    days = series.tz_convert(ZONE).resample("D").agg(["mean", "min", "max"]).dropna()
    fig = figure(340, unit, legend=True)
    dates = days.index.tz_localize(None)
    fig.add_scatter(
        x=[*dates, *dates[::-1]],
        y=[*days["max"], *days["min"][::-1]],
        fill="toself",
        fillcolor="rgba(0,145,138,0.16)",
        line={"width": 0},
        name="Lowest to highest of the day",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=dates,
        y=days["mean"],
        name="Average of the day",
        line={"color": TEAL, "width": 2},
        customdata=days[["min", "max"]].to_numpy(),
        hovertemplate=f"<b>%{{y:.1f}}</b> {unit} "
        "(%{customdata[0]:.1f} to %{customdata[1]:.1f})",
    )
    return fig


def histogram(series: pd.Series, unit: str) -> go.Figure:
    counts, edges = np.histogram(series.dropna(), bins=36)
    fig = figure(300, "Share of hours (%)")
    centres = (edges[:-1] + edges[1:]) / 2
    fig.add_bar(
        x=centres,
        y=100 * counts / max(counts.sum(), 1),
        width=np.diff(edges) * 0.92,
        marker={"color": TEAL},
        customdata=np.column_stack([edges[:-1], edges[1:]]),
        hovertemplate="%{customdata[0]:.1f} to %{customdata[1]:.1f}: "
        "<b>%{y:.1f}%</b> of hours<extra></extra>",
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title={"text": unit, "font": {"color": SOFT, "size": 13}})
    return fig


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_hour_heatmap(series: pd.Series, unit: str) -> go.Figure:
    when = series.index.tz_convert(ZONE)
    table = series.groupby([when.month, when.hour]).mean().unstack()
    table = table.reindex(index=range(1, 13), columns=range(24))
    fig = figure(360, "")
    fig.add_heatmap(
        z=table.to_numpy(),
        x=list(range(24)),
        y=MONTHS,
        colorscale=SEQUENTIAL,
        xgap=1,
        ygap=1,
        colorbar={"title": {"text": unit}, "thickness": 12, "outlinewidth": 0},
        hovertemplate=f"%{{y}}, %{{x}}:00: <b>%{{z:.1f}}</b> {unit}<extra></extra>",
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), showgrid=False)
    fig.update_xaxes(title={"text": "Hour of the day", "font": {"color": SOFT, "size": 13}})
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def correlations(table: pd.DataFrame) -> go.Figure:
    values = table.corr()
    names = [input_label(name) for name in values]
    fig = figure(460, "")
    fig.add_heatmap(
        z=values.to_numpy(),
        x=names,
        y=names,
        zmin=-1,
        zmax=1,
        colorscale=DIVERGING,
        xgap=2,
        ygap=2,
        text=values.round(1).to_numpy(),
        texttemplate="%{text}",
        colorbar={"thickness": 12, "outlinewidth": 0},
        hovertemplate="%{x} and %{y}: <b>%{z:.2f}</b><extra></extra>",
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-40)
    return fig


SPEEDS = [(0, 7), (7, 14), (14, 21), (21, np.inf)]
DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE"]
DIRECTIONS += ["S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def wind_rose(speed: pd.Series, direction: pd.Series) -> go.Figure:
    """How often the wind comes from each direction, split by speed in km/h."""
    known = speed.notna() & direction.notna()
    speed, sector = speed[known], ((direction[known] / 22.5).round() % 16).astype(int)
    fig = figure(420, legend=True)
    for (low, high), colour in zip(SPEEDS, SEQUENTIAL[1:5], strict=True):
        part = sector[(speed >= low) & (speed < high)].value_counts().reindex(range(16)).fillna(0)
        name = f"{low} to {high} km/h" if np.isfinite(high) else f"Over {low} km/h"
        fig.add_barpolar(
            r=100 * part / max(len(sector), 1),
            theta=DIRECTIONS,
            name=name,
            marker={"color": colour, "line": {"color": PAPER, "width": 1}},
            hovertemplate="%{theta}: <b>%{r:.1f}%</b> of hours",
        )
    fig.update_layout(
        hovermode="closest",
        margin={"l": 30, "r": 30, "t": 60, "b": 30},
        polar={
            "bgcolor": PAPER,
            "angularaxis": {"direction": "clockwise", "gridcolor": GRID},
            "radialaxis": {"ticksuffix": "%", "gridcolor": GRID, "angle": 45},
        },
    )
    return fig


def drift_bars(rows: pd.DataFrame) -> go.Figure:
    """Each score as a share of its own limit, so that all can be read on one scale."""
    share = 100 * rows["score"] / rows["threshold"]
    colours = [HIBISCUS if drifted else TEAL for drifted in rows["is_drift"]]
    names = [input_label(name) for name in rows["metric"]]
    fig = bars(names, share.tolist(), colours, [f"{v:.0f}%" for v in share], "Share of its limit")
    fig.add_vline(x=100, line={"color": SOFT, "width": 1.5, "dash": "6px,4px"})
    fig.add_annotation(
        x=100, y=1, yref="paper", yanchor="bottom", text="limit, 100%", showarrow=False
    )
    fig.update_xaxes(range=[0, max(115, share.max() * 1.15)])
    fig.update_layout(margin={"t": 30})
    return fig
