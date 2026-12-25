"""Data loading, charts and tables for the EDA notebook."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from aabohawa.config import ROOT, load_config

TIMEZONE = load_config()["city"]["timezone"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASONS = {
    "Winter (Dec-Feb)": (12, 1, 2),
    "Spring (Mar-May)": (3, 4, 5),
    "Monsoon (Jun-Sep)": (6, 7, 8, 9),
    "Autumn (Oct-Nov)": (10, 11),
}

# The project palette, adjusted until it passed contrast and colour-blindness checks.
TEAL, AMBER, HIBISCUS = "#009490", "#C97A12", "#C8385A"
STEPS = ["#5FB5B1", "#2E9591", "#0B7370", "#0A4A50"]
INK, MUTED, GRID = "#10394C", "#5B6B73", "#E3E8EA"
SEQUENTIAL = LinearSegmentedColormap.from_list("teal", ["#EEF6F6", "#5FB5B1", "#0B7370", "#083B40"])
DIVERGING = LinearSegmentedColormap.from_list("polarity", [HIBISCUS, "#F0F0EE", TEAL])


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "figure.facecolor": "white",
            "figure.constrained_layout.use": True,
            "font.size": 9,
            "text.color": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def load_table(name: str) -> pd.DataFrame:
    """Read a feature group from the local copy, or from Hopsworks if there is none.

    Delete the data/ folder to fetch the newest rows.
    """
    path = Path(ROOT) / "data" / f"{name}.parquet"
    if not path.exists():
        from aabohawa.store.hopsworks_store import FeatureStore

        path.parent.mkdir(exist_ok=True)
        FeatureStore().read_hours(name, pd.Timestamp("2020-01-01", tz="UTC")).to_parquet(path)
    return pd.read_parquet(path)


def local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(TIMEZONE)


def season_of(index: pd.DatetimeIndex) -> pd.Series:
    names = {month: name for name, months in SEASONS.items() for month in months}
    season = pd.Series(local(index).month.map(names), index=index)
    return season.astype(pd.CategoricalDtype(list(SEASONS), ordered=True))


def whole_days(data):
    """Group by local day, without the partial first and last days."""
    days = local(data.index).date
    complete = pd.Series(days, index=data.index).map(pd.Series(days).value_counts()) == 24
    return data[complete].groupby(days[complete])


def reference_line(ax, value: float, label: str) -> None:
    """A dashed line with its name and number, for a limit or an average."""
    ax.axhline(value, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(
        label,
        (1, value),
        xycoords=("axes fraction", "data"),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=MUTED,
    )


def month_hour_heatmap(ax, series: pd.Series, label: str) -> None:
    time = local(series.index)
    table = series.groupby([time.hour, time.month]).mean().unstack()
    image = ax.imshow(table, aspect="auto", origin="lower", cmap=SEQUENTIAL)
    ax.set_xticks(range(12), [month[0] for month in MONTHS])
    ax.set_yticks(range(0, 24, 6), ["00:00", "06:00", "12:00", "18:00"])
    ax.grid(False)
    ax.figure.colorbar(image, ax=ax, shrink=0.9, label=label).outline.set_visible(False)


def correlation_bars(ax, values: np.ndarray, count: int) -> None:
    """ACF or PACF. Bars inside the shaded band are not different from zero (95%)."""
    limit = 1.96 / np.sqrt(count)
    ax.axhspan(-limit, limit, color=GRID, zorder=0)
    ax.vlines(range(1, len(values)), 0, values[1:], color=TEAL, linewidth=1.3)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(0, len(values), 24 if len(values) > 50 else 6))
    ax.set_xlabel("Lag (hours)")


def metric_overview(series: pd.Series, name: str, unit: str, limits: dict | None = None):
    """The standard set of charts, so that every metric can be read the same way."""
    time = local(series.index)
    figure = plt.figure(figsize=(12, 9.5))
    grid = figure.add_gridspec(3, 6)

    ax = figure.add_subplot(grid[0, :])
    daily = whole_days(series).agg(["min", "mean", "max"])
    ax.fill_between(daily.index, daily["min"], daily["max"], color=TEAL, alpha=0.18, linewidth=0)
    ax.plot(daily.index, daily["mean"], color=TEAL, linewidth=1.4)
    for label, value in (limits or {}).items():
        reference_line(ax, value, f"{label} {value:g}")
    ax.set_title(f"{name}: daily mean (line) and daily range (band)")
    ax.set_ylabel(unit)
    ax.margins(x=0.01)

    ax = figure.add_subplot(grid[1, :2])
    ax.hist(series, bins=40, color=TEAL, edgecolor="white", linewidth=0.6)
    ax.set_title("Distribution of hourly values")
    ax.set_xlabel(unit)
    ax.set_ylabel("Hours")

    ax = figure.add_subplot(grid[1, 2:4])
    boxes = [series[time.month == month] for month in range(1, 13)]
    ax.boxplot(
        boxes,
        widths=0.55,
        patch_artist=True,
        boxprops={"facecolor": TEAL, "alpha": 0.35, "edgecolor": TEAL},
        medianprops={"color": INK, "linewidth": 1.6},
        whiskerprops={"color": TEAL},
        capprops={"color": TEAL},
        flierprops={"marker": ".", "markersize": 2, "markeredgecolor": MUTED, "alpha": 0.4},
    )
    ax.set_xticks(range(1, 13), [month[0] for month in MONTHS])
    ax.set_title("By month (dots are outliers)")
    ax.set_ylabel(unit)

    ax = figure.add_subplot(grid[1, 4:])
    month_hour_heatmap(ax, series, unit)
    ax.set_title("Mean by month and local hour")

    ax = figure.add_subplot(grid[2, :3])
    correlation_bars(ax, acf(series, nlags=96), len(series))
    ax.set_title("Autocorrelation, up to 4 days")
    ax = figure.add_subplot(grid[2, 3:])
    correlation_bars(ax, pacf(series, nlags=30), len(series))
    ax.set_title("Partial autocorrelation")
    plt.show()


def rain_overview(rain: pd.Series, threshold: float):
    """Rain needs its own charts: nearly every hour is dry."""
    time = local(rain.index)
    wet = rain >= threshold
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.6))

    ax = axes[0, 0]
    totals = rain.groupby([time.month, time.year]).sum().unstack()[[2025, 2026]]
    for offset, (year, colour) in enumerate(zip(totals, (TEAL, AMBER), strict=True)):
        ax.bar(totals.index + (offset - 0.5) * 0.4, totals[year], 0.36, color=colour, label=year)
    ax.set_xticks(range(1, 13), [month[0] for month in MONTHS])
    ax.set_title("Monthly total")
    ax.set_ylabel("mm")
    ax.legend()

    ax = axes[0, 1]
    amounts = rain[wet]
    labels = ["0.1", "0.2", "0.3-0.5", "0.6-1", "1.1-5", "over 5"]
    groups = pd.cut(amounts.round(1), [0, 0.1, 0.2, 0.5, 1, 5, np.inf], labels=labels)
    bars = ax.bar(labels, groups.value_counts(sort=False), 0.6, color=TEAL)
    ax.bar_label(bars, padding=2, color=INK, fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_title("Amount in wet hours")
    ax.set_xlabel("mm in the hour")
    ax.set_ylabel("Hours")

    ax = axes[0, 2]
    month_hour_heatmap(ax, wet * 100.0, "% of hours with rain")
    ax.set_title("How often it rains")

    ax = axes[1, 0]
    largest = amounts.sort_values(ascending=False).cumsum() / amounts.sum() * 100
    ax.plot(np.arange(1, len(largest) + 1) / len(largest) * 100, largest, color=TEAL)
    ax.set_title("Share of all rain from the wettest hours")
    ax.set_xlabel("Wettest % of wet hours")
    ax.set_ylabel("% of all rain")

    correlation_bars(axes[1, 1], acf(rain, nlags=96), len(rain))
    axes[1, 1].set_title("Autocorrelation: amount")
    correlation_bars(axes[1, 2], acf(wet.astype(float), nlags=96), len(rain))
    axes[1, 2].set_title("Autocorrelation: rain or no rain")
    plt.show()


def wind_roses(speed: pd.Series, direction: pd.Series):
    """Where the wind blows from in each season, split by speed."""
    edges = [0, 2, 4, 6, np.inf]
    labels = ["under 2 m/s", "2-4 m/s", "4-6 m/s", "over 6 m/s"]
    sector = (np.floor((direction + 11.25) / 22.5) % 16).astype(int)
    band = pd.cut(speed, edges, labels=labels, right=False)
    season = season_of(speed.index)
    tables = {
        name: pd.crosstab(sector[season == name], band[season == name], dropna=False)
        .reindex(range(16), fill_value=0)
        .reindex(columns=labels, fill_value=0)
        / (season == name).sum()
        * 100
        for name in SEASONS
    }
    top = max(table.sum(axis=1).max() for table in tables.values())
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.9), subplot_kw={"projection": "polar"})
    for ax, (name, table) in zip(axes, tables.items(), strict=True):
        base = np.zeros(16)
        for label, colour in zip(labels, STEPS, strict=True):
            ax.bar(
                np.deg2rad(np.arange(16) * 22.5),
                table[label],
                np.deg2rad(20),
                base,
                color=colour,
                edgecolor="white",
                linewidth=0.5,
                label=label,
            )
            base += table[label].to_numpy()
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(np.deg2rad(range(0, 360, 45)), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        ax.set_ylim(0, top)
        ax.set_yticks([10, 20, 30], ["10%", "20%", "30%"], fontsize=7)
        ax.set_rlabel_position(135)
        ax.set_title(name, loc="center")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    plt.show()


def correlation_heatmap(data: pd.DataFrame):
    table = data.corr("spearman")
    figure, ax = plt.subplots(figsize=(10, 7.2))
    image = ax.imshow(table, cmap=DIVERGING, vmin=-1, vmax=1)
    names = [name.replace("pm2_5", "pm2.5").replace("_", " ") for name in table]
    ax.set_xticks(range(len(table)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(table)), names)
    ax.grid(False)
    for row, column in np.ndindex(table.shape):
        value = table.iloc[row, column]
        colour = "white" if abs(value) > 0.75 else INK
        ax.text(
            column,
            row,
            f"{round(value, 1) + 0:.1f}",
            ha="center",
            va="center",
            fontsize=7,
            color=colour,
        )
    figure.colorbar(image, ax=ax, shrink=0.8, label="Spearman correlation").outline.set_visible(
        False
    )
    ax.set_title("Correlation between metrics in the same hour")
    plt.show()


def uv_sources(observations: pd.DataFrame):
    """The two UV sources side by side: by month and by hour of the day."""
    names = {"uv_index_openmeteo": "Open-Meteo weather", "uv_index_cams": "CAMS"}
    data = observations[list(names)].rename(columns=names)
    time = local(data.index)
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    highest = whole_days(data).max()
    monthly = highest.groupby(pd.DatetimeIndex(highest.index).month).mean()
    hourly = data[time.month.isin([4, 5])].groupby(time.hour[time.month.isin([4, 5])]).mean()
    for name, colour in zip(names.values(), (TEAL, AMBER), strict=True):
        axes[0].plot(monthly.index, monthly[name], color=colour, marker="o", label=name)
        axes[1].plot(hourly.index, hourly[name], color=colour, label=name)
    reference_line(axes[0], 8, "Warning level 8")
    axes[0].set_ylim(0, 11)
    axes[0].set_xticks(range(1, 13), [month[0] for month in MONTHS])
    axes[0].set_title("Highest UV of the day, monthly mean")
    axes[0].set_ylabel("UV index")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].set_title("Average day in April and May")
    axes[1].set_xlabel("Local hour")
    axes[0].legend(loc="lower center")
    plt.show()


def baseline_difficulty(data: dict[str, tuple[pd.Series, str]]):
    """How much each metric changes in 24 hours, which is the naive baseline's error."""
    figure, axes = plt.subplots(2, 3, figsize=(12, 4.8))
    for ax, (name, (series, unit)) in zip(axes.flat, data.items(), strict=True):
        change = (series - series.shift(24)).abs()
        by_season = change.groupby(season_of(series.index), observed=False).mean()
        bars = ax.barh([s.split(" (")[0] for s in by_season.index], by_season, 0.5, color=TEAL)
        ax.bar_label(bars, fmt="%.3g", padding=3, color=INK, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{name} ({unit})" if unit else name)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    plt.show()


def summary_table(data: dict[str, tuple[pd.Series, str]]) -> pd.DataFrame:
    """Range, spread, missing hours, and outliers by the 1.5 x IQR rule."""
    rows = {}
    for name, (series, _) in data.items():
        low, high = series.quantile([0.25, 0.75])
        reach = 1.5 * (high - low)
        outliers = (series < low - reach) | (series > high + reach)
        rows[name] = {
            "hours": series.notna().sum(),
            "missing": series.isna().sum(),
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "median": series.median(),
            "99%": series.quantile(0.99),
            "max": series.max(),
            "skew": series.skew(),
            "outliers %": outliers.mean() * 100,
        }
    return pd.DataFrame(rows).T.astype({"hours": int, "missing": int}).round(2)


def stationarity_table(data: dict[str, pd.Series]) -> pd.DataFrame:
    """ADF (small p: no unit root) and KPSS (small p: the level is not constant)."""
    rows = {}
    with warnings.catch_warnings():
        # KPSS p-values are only tabulated from 0.01 to 0.10.
        warnings.simplefilter("ignore", InterpolationWarning)
        for name, series in data.items():
            row = {}
            for label, values in {
                "as is": series,
                "24 h difference": series.diff(24).dropna(),
            }.items():
                row[f"ADF p, {label}"] = adfuller(
                    values, maxlag=48, autolag=None, result_object=False
                )[1]
                row[f"KPSS p, {label}"] = kpss(values, nlags=48, result_object=False)[1]
            rows[name] = row
    return pd.DataFrame(rows).T.round(3)
