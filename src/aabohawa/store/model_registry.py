"""Save and load models in the Hopsworks Model Registry.

There is one registered model per served metric, named aabohawa_<metric>. The newest version is
the one in use. A version is only added when it beats the one before, so the versions are the
history of replacements.
"""

import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from aabohawa.training.models import Model

log = logging.getLogger(__name__)


@dataclass
class RegisteredModel:
    model: Model
    metadata: dict
    version: int
    training_values: pd.DataFrame


class ModelRegistry:
    def __init__(self, project):
        self._registry = project.get_model_registry()

    @staticmethod
    def _name(metric: str) -> str:
        return f"aabohawa_{metric}"

    def current(self, metric: str) -> RegisteredModel | None:
        """Load the model in use for a metric, or None if there is none yet."""
        versions = self._registry.get_models(self._name(metric))
        if not versions:
            return None
        newest = max(versions, key=lambda item: item.version)
        folder = Path(newest.download())
        return RegisteredModel(
            model=joblib.load(folder / "model.joblib"),
            metadata=json.loads((folder / "metadata.json").read_text(encoding="utf-8")),
            version=newest.version,
            training_values=pd.read_parquet(folder / "training_values.parquet"),
        )

    def register(
        self,
        metric: str,
        model: Model,
        scores: dict[str, float],
        metadata: dict,
        training_values: pd.DataFrame,
    ) -> int:
        """Save a new version with everything needed to use and monitor it.

        training_values are the inputs the model was trained on. Drift checks compare live
        data with them.
        """
        with tempfile.TemporaryDirectory() as folder:
            joblib.dump(model, Path(folder) / "model.joblib", compress=3)
            training_values.to_parquet(Path(folder) / "training_values.parquet")
            (Path(folder) / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            saved = self._registry.python.create_model(
                name=self._name(metric),
                metrics=scores,
                description=f"{metric}, 24 hours ahead: {model.name}",
            )
            saved.save(folder)
        log.info("%s: registered %s as version %d", metric, model.name, saved.version)
        return saved.version
