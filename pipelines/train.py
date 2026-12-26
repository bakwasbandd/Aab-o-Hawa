"""Train every model, compare them with the baseline, and register the ones that are better.

Usage: python pipelines/train.py [--dry-run] [--force] [--report reports/model_comparison.md]

--dry-run trains and scores, but changes nothing in Hopsworks.
--force registers the winners even if they are not better. Use it after changing what is
stored with a model.
"""

import argparse
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from aabohawa.config import ROOT, load_config
from aabohawa.explain.shap_values import explain
from aabohawa.features.build import EXTRA_METRICS, MAIN_METRICS
from aabohawa.store.hopsworks_store import FeatureStore, connect
from aabohawa.store.model_registry import ModelRegistry
from aabohawa.training.champion import beats_current
from aabohawa.training.evaluate import (
    SERVED_METRICS,
    compare,
    deciding_score,
    pick_best,
    usual_error,
)
from aabohawa.training.models import CANDIDATES, Baseline
from aabohawa.training.report import write_report
from aabohawa.training.split import Split, make_split

log = logging.getLogger("train")

EVERYTHING = pd.Timestamp("2020-01-01", tz="UTC")


def train_all(split: Split) -> tuple[dict, dict]:
    """Fit every model on the training rows, and predict the validation rows."""
    models = {"baseline": Baseline()}
    for kind in CANDIDATES:
        started = datetime.now(UTC)
        models[kind.name] = kind().fit(split.features, split.targets, split.train)
        log.info("%s trained in %d s", kind.name, (datetime.now(UTC) - started).seconds)
    predictions = {
        name: model.predict(split.features, split.validation) for name, model in models.items()
    }
    return models, predictions


def describe(split: Split, run_id: str) -> dict:
    """What a registered model must remember about its training."""
    return {
        "run_id": run_id,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_start": split.train[0].isoformat(),
        "training_end": split.train[-1].isoformat(),
        "validation_start": split.validation[0].isoformat(),
        "validation_end": split.validation[-1].isoformat(),
        "settings": load_config()["training"],
    }


def update_registry(
    registry: ModelRegistry,
    models: dict,
    best: dict[str, str],
    comparison: pd.DataFrame,
    split: Split,
    run_id: str,
    force: bool = False,
) -> dict:
    """Register each winner that beats the model in use. Return the models now in use."""
    scores = comparison.set_index(["metric", "model"])
    training_values = split.features.loc[split.train, [*MAIN_METRICS, *EXTRA_METRICS]]
    in_use = {}
    for metric, winner in best.items():
        new = models[winner].only(SERVED_METRICS[metric])
        current = registry.current(metric)
        replace, new_score, current_score = beats_current(
            metric,
            new,
            current.model if current else None,
            current.metadata["training_end"] if current else None,
            split.features,
            split.targets,
            split.validation,
        )
        if current:
            log.info(
                "%s: new %s scores %s, version %d (%s) scores %s, replace: %s",
                metric,
                winner,
                new_score,
                current.version,
                current.model.name,
                current_score,
                replace,
            )
        if replace or force:
            row = scores.loc[(metric, winner)].dropna().astype(float).to_dict()
            metadata = {
                **describe(split, run_id),
                "metric": metric,
                "model": winner,
                "targets": new.targets,
                "features": getattr(new, "columns", getattr(new, "INPUTS", new.targets)),
                "scores": row,
                "usual_error": usual_error(
                    metric, new.predict(split.features, split.validation), split.targets
                ),
                "baseline_scores": scores.loc[(metric, "baseline")].dropna().to_dict(),
            }
            registry.register(metric, new, row, metadata, training_values)
            in_use[metric] = new
        else:
            in_use[metric] = current.model
    return in_use


def explain_all(in_use: dict, split: Split) -> pd.DataFrame:
    parts = []
    for metric, model in in_use.items():
        for target in SERVED_METRICS[metric]:
            table = explain(
                model, target, split.features, split.train, split.validation, split.forecast
            )
            name = metric if len(SERVED_METRICS[metric]) == 1 else target
            parts.append(table.assign(metric=name, model=model.name))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="change nothing in Hopsworks")
    parser.add_argument("--force", action="store_true", help="register even if not better")
    parser.add_argument("--report", help="write the comparison to this Markdown file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run_id = uuid.uuid4().hex[:12]
    project = connect()
    store = FeatureStore(project)
    features = store.read_hours("features_hourly", EVERYTHING)
    observations = store.read_hours("raw_observations", EVERYTHING)
    split = make_split(features, observations)
    log.info(
        "run %s: %d training and %d validation hours",
        run_id,
        len(split.train),
        len(split.validation),
    )

    models, predictions = train_all(split)
    comparison = compare(predictions, split.targets)
    best = pick_best(comparison)
    for metric, winner in best.items():
        rows = comparison[comparison["metric"] == metric].set_index("model")
        name = deciding_score(metric)
        log.info(
            "%s: best is %s (%s %.4g, baseline %.4g)",
            metric,
            winner,
            name,
            rows.loc[winner, name],
            rows.loc["baseline", name],
        )
    if args.report:
        text = write_report(split, predictions, comparison, best, run_id)
        (Path(ROOT) / args.report).write_text(text, encoding="utf-8", newline="\n")

    if args.dry_run:
        log.info("dry run: nothing registered")
        return
    in_use = update_registry(
        ModelRegistry(project), models, best, comparison, split, run_id, args.force
    )
    now = pd.Timestamp.now("UTC").floor("s")
    metrics = comparison.assign(
        run_id=run_id,
        event_time=now,
        best=[best[row.metric] == row.model for row in comparison.itertuples()],
        in_use=[in_use[row.metric].name == row.model for row in comparison.itertuples()],
        training_end=split.train[-1],
        validation_start=split.validation[0],
        validation_end=split.validation[-1],
    )
    explanations = explain_all(in_use, split).assign(run_id=run_id, event_time=now)
    store.write({"model_metrics": metrics, "explanations": explanations})


if __name__ == "__main__":
    main()
