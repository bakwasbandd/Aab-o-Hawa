"""Measure how well the agents work, from the stored logs, and write a report.

Usage: python pipelines/measure_agents.py [--output reports/agent_performance.md]

Changes nothing in Hopsworks. Run it again when there is more data.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from aabohawa.agents.drift import recent_errors
from aabohawa.agents.forecast import FALLBACK
from aabohawa.agents.quality import MIN_HOURS_PER_DAY, alert_days, observed_metrics
from aabohawa.config import ROOT, load_config
from aabohawa.drift.checks import INPUTS, data_drift, model_drift, normal_limits, psi, same_season
from aabohawa.store.hopsworks_store import FeatureStore, connect
from aabohawa.store.model_registry import ModelRegistry
from aabohawa.training.evaluate import SERVED_METRICS, direction_from_components, usual_error
from aabohawa.training.split import make_split

log = logging.getLogger("measure_agents")

EVERYTHING = pd.Timestamp("2020-01-01", tz="UTC")
DAY, WEEK = pd.Timedelta(days=1), pd.Timedelta(days=7)
ENOUGH_DAYS = 3
# Changes put into the real inputs of the last week, to test the drift check.
INJECTED = [
    ("Temperature 3 °C higher", "temperature", lambda values: values + 3),
    ("Temperature 8 °C higher", "temperature", lambda values: values + 8),
    ("Humidity 20 points higher", "humidity", lambda values: (values + 20).clip(upper=100)),
    ("PM2.5 doubled", "pm2_5", lambda values: values * 2),
    ("PM2.5 stuck at one value", "pm2_5", lambda values: values * 0 + values.median()),
    ("Pressure in the wrong unit (kPa)", "pressure", lambda values: values / 10),
    ("Wind speed in km/h instead of m/s", "wind_speed", lambda values: values * 3.6),
]


def table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return [*lines, *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows), ""]


def when(moment: pd.Timestamp) -> str:
    return f"{moment:%Y-%m-%d %H:%M}"


def real_rows(failures: pd.DataFrame) -> pd.DataFrame:
    """Failures without the ones that were made on purpose as a test."""
    return failures if failures.empty else failures[~failures["message"].str.startswith("TEST")]


def predict_validation(models: dict, split) -> pd.DataFrame:
    """What the models in use forecast for the validation period, by the hour it is for."""
    result = pd.DataFrame(index=split.validation)
    for metric, registered in models.items():
        values = registered.model.predict(split.features, split.validation)
        if metric == "wind_direction":
            result[metric] = direction_from_components(values["wind_u"], values["wind_v"])
        else:
            result[metric] = values[SERVED_METRICS[metric][0]]
    result.index = result.index + DAY
    return result


def runs_section(decisions: pd.DataFrame, ledger: pd.DataFrame) -> list[str]:
    times = decisions.groupby("run_id")["event_time"].max().sort_values()
    hours = (times.iloc[-1] - times.iloc[0]) / pd.Timedelta(hours=1)
    gaps = times.diff().dropna() / pd.Timedelta(hours=1)
    rows = ledger[ledger["record"] == "forecast"]
    fallback = (rows["model"] == FALLBACK).sum()
    lines = ["## Runs", ""]
    if hours < 24 * ENOUGH_DAYS:
        lines += [
            f"**Preliminary.** The logs cover {hours:.1f} hours. That is too short to judge the "
            "live system. Run `pipelines/measure_agents.py` again after at least "
            f"{ENOUGH_DAYS} days.",
            "",
        ]
    lines += [
        f"- {len(times)} agent runs from {when(times.iloc[0])} to {when(times.iloc[-1])} UTC.",
        f"- Longest time between two runs: {gaps.max():.1f} hours." if len(gaps) else "- One run.",
        f"- {len(rows):,} forecasts in the Forecast Ledger. {fallback} "
        f"({fallback / len(rows):.1%}) came from the baseline, because an input was missing.",
        "",
    ]
    return lines


def forecasts_section(ledger: pd.DataFrame, observations: pd.DataFrame, now) -> list[str]:
    errors = recent_errors(ledger, observations, now)
    baseline = recent_errors(ledger.assign(forecast=ledger["baseline"]), observations, now)
    rows = [
        [
            metric,
            len(errors[metric]),
            f"{errors[metric].mean():.3g}",
            f"{baseline[metric].mean():.3g}",
        ]
        for metric in SERVED_METRICS
        if len(errors.get(metric, []))
    ]
    lines = ["## Live forecast errors", ""]
    if not rows:
        return [*lines, "No forecast hour has passed yet.", ""]
    return [
        *lines,
        "Mean absolute error of the forecasts of the last 72 hours whose hour has passed, in "
        "stored units. For wind direction it is the angle.",
        "",
        *table(["Metric", "Hours", "Forecast", "Same as yesterday"], rows),
    ]


def quality_table(days: pd.DataFrame) -> list[str]:
    rows = []
    for row in days.itertuples():
        happened, said = row.found + row.missed, row.found + row.false_alarms
        rows.append(
            [
                row.rule.replace("_", " "),
                row.severity,
                row.found,
                row.missed,
                row.false_alarms,
                f"{row.found / happened:.0%}" if happened else "never happened",
                f"{row.found / said:.0%}" if said else "never given",
            ]
        )
    headers = ["Rule", "Severity", "Found", "Missed", "False alarms", "Share found"]
    return table([*headers, "Alarms that were right"], rows)


def alerts_section(models, split, observations, ledger, alerts) -> list[str]:
    observed = observed_metrics(observations)
    past = predict_validation(models, split)
    lines = [
        "## Alert quality",
        "",
        "A day counts as found when both the forecast and the observed values met the rule at some "
        "hour of that local day.",
        "",
        "### On past data",
        "",
        f"The models in use, on their validation period: {when(past.index[0])} to "
        f"{when(past.index[-1])} UTC. No model was trained on these days.",
        "",
        *quality_table(alert_days(past, observed)),
        "### Live",
        "",
    ]
    if alerts.empty:
        lines += ["No alert has been given yet.", ""]
    else:
        given = alerts.drop_duplicates("alert_id")
        by_template = int((given["written_by"] == "template").sum())
        lines += [
            f"{len(given)} alert(s) given, {by_template} of them written by the template.",
            "",
            *table(
                ["Alert", "From (UTC)", "To (UTC)", "Forecast peak"],
                [
                    [
                        f"{row.hazard.replace('_', ' ')}, {row.severity}",
                        when(row.window_start),
                        when(row.window_end),
                        f"{row.peak_value:g} {row.unit}",
                    ]
                    for row in given.itertuples()
                ],
            ),
        ]
    rows = ledger[ledger["record"] == "forecast"].sort_values("issued_unix_time")
    rows = rows.drop_duplicates(["metric", "target_time"])
    live = rows.pivot(index="target_time", columns="metric", values="forecast").dropna()
    hours = live.index.intersection(observed.index)
    zone = load_config()["city"]["timezone"]
    full = int(
        (hours.tz_convert(zone).to_series().dt.date.value_counts() >= MIN_HOURS_PER_DAY).sum()
    )
    lines.append(f"{len(hours)} forecast hours have passed so far, with {full} complete day(s).")
    if not full:
        return [*lines, "Alerts can only be judged by complete days.", ""]
    days = alert_days(live, observed)
    relevant = days[days[["found", "missed", "false_alarms"]].sum(axis=1) > 0]
    if relevant.empty:
        return [*lines, "On these days no rule was met, in the forecasts or in reality.", ""]
    return [*lines, "", *quality_table(relevant)]


def calls_section(calls: pd.DataFrame, reports: pd.DataFrame, failures: pd.DataFrame) -> list[str]:
    lines = ["## LLM calls", ""]
    if calls.empty:
        return [*lines, "No call has been made yet.", ""]
    good = calls["status"] == "ok"
    rejected = calls["status"].str.startswith("invalid")
    seconds = calls["latency_seconds"]
    lines += [
        f"- {len(calls)} calls: {good.sum()} accepted, {rejected.sum()} rejected by our checks, "
        f"{(~good & ~rejected).sum()} failed to answer.",
        f"- Time to answer: median {seconds.median():.1f} s, longest {seconds.max():.1f} s.",
        f"- {len(reports)} report(s) written, "
        f"{(reports['written_by'] == 'template').sum() if len(reports) else 0} by the template.",
        "",
    ]
    if (~good).any():
        lines += table(
            ["Time (UTC)", "Agent", "Model", "What went wrong"],
            [
                [when(row.event_time), row.agent, row.model, row.status.replace("|", "/")]
                for row in calls[~good].itertuples()
            ],
        )
    lines += ["### Other failures", ""]
    failures = real_rows(failures)
    other = (
        failures if failures.empty else failures[~failures["component"].str.contains("/openai/")]
    )
    if other.empty:
        return [*lines, "None. One simulated outage is marked as a test and left out.", ""]
    return [
        *lines,
        *table(
            ["Time (UTC)", "Part", "Problem", "Used instead"],
            [
                [when(row.event_time), row.component, row.error_type, row.fallback_used]
                for row in other.itertuples()
            ],
        ),
    ]


def drift_section(drift_log: pd.DataFrame, models: dict, split, now) -> list[str]:
    lines = ["## Drift detection", "", "### Live", ""]
    if drift_log.empty:
        lines += ["No check has been stored yet.", ""]
    else:
        events = drift_log[drift_log["is_drift"]]
        share = drift_log["score"] / drift_log["threshold"]
        closest = drift_log.loc[share.idxmax()]
        lines += [
            f"- {drift_log['run_id'].nunique()} full check(s) stored, "
            f"{len(events)} drift event(s).",
            f"- Closest to its limit: {closest['metric']} ({closest['drift_type']} drift), at "
            f"{share.max():.0%} of it.",
            "- Model drift has been checked."
            if (drift_log["drift_type"] == "model").any()
            else "- Model drift has not been checked yet. It needs 24 hours of finished forecasts.",
            "",
        ]
        if len(events):
            lines += table(
                ["Time (UTC)", "Metric", "Type", "Score", "Limit", "Action"],
                [
                    [when(row.event_time), row.metric, row.drift_type, f"{row.score:.3g}"]
                    + [f"{row.threshold:.3g}", row.action_taken]
                    for row in events.itertuples()
                ],
            )

    newest = max(models.values(), key=lambda model: model.metadata["training_end"])
    training = newest.training_values[INPUTS].dropna()
    limits = normal_limits(training)
    counts, plain = [], []
    for end in pd.date_range(split.validation[0] + WEEK, split.validation[-1], freq=DAY):
        reference, week = same_season(training, end), split.features.loc[end - WEEK : end, INPUTS]
        scores = pd.Series({name: psi(reference[name], week[name].dropna()) for name in INPUTS})
        counts.append(int((scores > limits).sum()))
        plain.append(int((scores > 0.25).sum()))
    counts = np.array(counts)
    enough = load_config()["drift"]["data"]["retrain_inputs"]
    lines += [
        "### How often data drift would have been reported",
        "",
        f"Checked for each of {len(counts)} days of the validation period, with "
        f"{len(INPUTS)} inputs:",
        "",
        f"- With our limits, {(counts >= 1).mean():.0%} of days had at least one drifting input, "
        f"and {(counts >= enough).mean():.0%} had {enough} or more, which asks for training.",
        f"- With the usual limit of 0.25, a typical day would have had {np.median(plain):.0f} "
        "drifting inputs.",
        "",
        "### Test with injected changes",
        "",
        "**This is a test, not real drift.** One input of the last 7 real days was changed on "
        "purpose, and nothing was stored.",
        "",
    ]
    rows = []
    for name, column, change in INJECTED:
        changed = split.features.copy()
        recent = changed.index > now - WEEK
        changed.loc[recent, column] = change(changed.loc[recent, column])
        result = data_drift(training, changed, now).set_index("metric").loc[column]
        found = "yes" if result["is_drift"] else "no"
        rows.append([name, f"{result['score']:.2f}", f"{result['threshold']:.2f}", found])
    lines += table(["Change", "PSI", "Limit", "Found"], rows)

    rows = []
    for metric, registered in models.items():
        names = SERVED_METRICS[metric]
        predicted = registered.model.predict(split.features, split.validation)[names]
        usual = usual_error(metric, predicted, split.targets)
        found = next(
            (
                f"{factor:.1f} times"
                for factor in np.arange(1.1, 20, 0.1)
                if model_drift({metric: pd.Series([usual["mae"] * factor] * 72)}, {metric: usual})[
                    "is_drift"
                ].any()
            ),
            "not found",
        )
        rows.append([metric, f"{usual['mae']:.3g}", found])
    return [
        *lines,
        "For model drift, the test raised the error of 72 hours step by step until it was "
        "reported:",
        "",
        *table(["Metric", "Usual error", "Reported from"], rows),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", help="write the report to this Markdown file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    project = connect()
    store, registry = FeatureStore(project), ModelRegistry(project)
    features = store.read_hours("features_hourly", EVERYTHING)
    observations = store.read_hours("raw_observations", EVERYTHING)
    names = ["forecast_ledger", "agent_decisions", "agent_calls", "alerts", "reports"]
    logs = {name: store.read_columns(name) for name in [*names, "drift_log", "failures"]}
    models = {metric: registry.current(metric) for metric in SERVED_METRICS}
    split, now = make_split(features, observations), observations.index[-1]
    log.info("%d hours read", len(features))

    ledger = logs["forecast_ledger"]
    lines = [
        "# Agent performance",
        "",
        f"Written by `pipelines/measure_agents.py` on {when(pd.Timestamp.now('UTC'))} UTC, from "
        "the logs in Hopsworks.",
        "",
        *runs_section(logs["agent_decisions"], ledger),
        *forecasts_section(ledger, observations, now),
        *alerts_section(models, split, observations, ledger, logs["alerts"]),
        *calls_section(logs["agent_calls"], logs["reports"], logs["failures"]),
        *drift_section(logs["drift_log"], models, split, now),
    ]
    text = "\n".join(lines).rstrip("\n") + "\n"
    if args.output:
        (Path(ROOT) / args.output).write_text(text, encoding="utf-8", newline="\n")
        log.info("written to %s", args.output)
    else:
        print(text)


if __name__ == "__main__":
    main()
