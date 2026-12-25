"""Write the model comparison as Markdown. Every number comes from the run itself."""

import pandas as pd

from aabohawa.config import load_config
from aabohawa.training.evaluate import SERVED_METRICS, compare, deciding_score
from aabohawa.training.split import Split

SEASONS = {
    "Winter": (12, 1, 2),
    "Spring": (3, 4, 5),
    "Monsoon": (6, 7, 8, 9),
    "Autumn": (10, 11),
}
SCORE_NAMES = {"rmse": "RMSE", "brier": "Brier score", "angular_error": "angular error (degrees)"}


def table(frame: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    return lines + ["| " + " | ".join(row) + " |" for row in frame.astype(str).to_numpy()]


def number(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.3g}" if abs(value) < 10 else f"{value:.1f}"


def write_report(
    split: Split,
    predictions: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    best: dict[str, str],
    run_id: str,
) -> str:
    def dates(hours):
        return f"{hours[0]:%Y-%m-%d %H:%M} to {hours[-1]:%Y-%m-%d %H:%M} UTC ({len(hours):,} hours)"

    lines = [
        "# Model comparison",
        "",
        f"Written by `pipelines/train.py`, run `{run_id}`.",
        "",
        f"- Training rows: {dates(split.train)}",
        f"- Validation rows: {dates(split.validation)}",
        "- Every forecast is for 24 hours after its row. All models are scored on the same hours.",
        "- The baseline forecasts the value from 24 hours before the target time.",
        "",
        "## Best model for each metric",
        "",
    ]
    rows = []
    for metric, winner in best.items():
        name = deciding_score(metric)
        scores = comparison[comparison["metric"] == metric].set_index("model")[name]
        gain = 1 - scores[winner] / scores["baseline"]
        rows.append(
            {
                "Metric": metric,
                "Best model": winner,
                "Decided by": SCORE_NAMES[name],
                "Best score": number(scores[winner]),
                "Baseline": number(scores["baseline"]),
                "Lower error than baseline": f"{gain:.0%}",
            }
        )
    lines += table(pd.DataFrame(rows))

    mae = comparison.set_index(["metric", "model"])["mae"]
    worse = [
        metric
        for metric, winner in best.items()
        if deciding_score(metric) == "rmse" and mae[metric, winner] > mae[metric, "baseline"]
    ]
    if worse:
        lines += [
            "",
            f"Not better on every score: the best model has a higher MAE than the baseline for "
            f"{', '.join(worse)}. It avoids large errors, at the cost of more small ones.",
        ]

    lines += ["", "## All scores", ""]
    shown = comparison.copy()
    shown["model"] = [
        f"**{row.model}**" if best[row.metric] == row.model else row.model
        for row in shown.itertuples()
    ]
    for column in ["rmse", "mae", "r2", "brier", "angular_error"]:
        shown[column] = shown[column].map(number)
    shown.columns = ["Metric", "Model", "Hours", "RMSE", "MAE", "R²", "Brier", "Angular error"]
    lines += table(shown)
    lines += [
        "",
        "The best model for each metric is in bold. For wind direction, RMSE, MAE and R² are over",
        "the u and v components in m/s. R² is usually poor for precipitation, because most hours",
        "are dry and a few hours carry most of the rain.",
        "",
        "## Error by season",
        "",
        "The deciding score of each metric, for the validation hours in each season.",
        "",
    ]
    months = split.validation.tz_convert(load_config()["city"]["timezone"]).month
    seasonal = {}
    for season, numbers in SEASONS.items():
        hours = split.validation[months.isin(numbers)]
        if len(hours):
            parts = {name: frame.loc[hours] for name, frame in predictions.items()}
            seasonal[season] = compare(parts, split.targets).set_index(["metric", "model"])
    rows = [
        {"Metric": metric, "Model": model}
        | {
            f"{season} ({int(scores['hours'].max()):,} h)": number(
                scores.loc[(metric, model), deciding_score(metric)]
            )
            for season, scores in seasonal.items()
        }
        for metric in SERVED_METRICS
        for model in dict.fromkeys(["baseline", best[metric]])
    ]
    lines += table(pd.DataFrame(rows))
    return "\n".join(lines) + "\n"
