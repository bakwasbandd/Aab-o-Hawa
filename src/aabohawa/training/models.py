"""The model families. All share one interface:

    model.fit(features, targets, train)     train: the hours to learn from
    model.predict(features, hours)          a column per target, for t + 24 hours

`features` always holds earlier hours too, because SARIMAX and the LSTM need the recent past.
A model for hour t only uses rows up to t.
"""

import os
import warnings

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from aabohawa.config import load_config
from aabohawa.features.build import EXTRA_METRICS, MAIN_METRICS
from aabohawa.features.targets import RAIN_THRESHOLD_MM, TARGET_METRICS

HORIZON_HOURS = 24
SEED = 0
# SARIMAX fits run side by side in this many processes.
SARIMAX_JOBS = min(4, os.cpu_count() or 1)
# History that must come before the first predicted hour. SARIMAX needs the most.
CONTEXT_HOURS = 15 * 24

LIMITS = {
    "aqi": (0, 500),
    "precipitation": (0, None),
    "rain": (0, 1),
    "humidity": (0, 100),
    "uv_index": (0, None),
    "wind_speed": (0, None),
}


def current_values(features: pd.DataFrame) -> pd.DataFrame:
    """The value of each target metric at the hour itself. This is the naive forecast."""
    values = features[[name for name in TARGET_METRICS if name != "rain"]].copy()
    rain = features["precipitation"]
    values["rain"] = (rain >= RAIN_THRESHOLD_MM).astype(float).where(rain.notna())
    return values[list(TARGET_METRICS)]


def clip_to_limits(predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep predictions physically possible, such as humidity between 0 and 100."""
    result = predictions.copy()
    for name in result.columns.intersection(list(LIMITS)):
        low, high = LIMITS[name]
        result[name] = result[name].clip(low, high)
    return result


class Model:
    """Base class. Subclasses implement fit and _predict, and set `targets`."""

    name = ""

    def __init__(self):
        self.targets = list(TARGET_METRICS)

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame, train: pd.DatetimeIndex):
        raise NotImplementedError

    def predict(self, features: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
        return clip_to_limits(self._predict(features, hours)[self.targets])

    def _predict(self, features: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
        raise NotImplementedError

    def only(self, targets: list[str]) -> "Model":
        """Return a copy that predicts fewer targets, to store one metric at a time."""
        copy = self.__class__.__new__(self.__class__)
        copy.__dict__ = {**self.__dict__, "targets": list(targets)}
        if hasattr(self, "estimators"):
            copy.estimators = {name: self.estimators[name] for name in targets}
        return copy


class Baseline(Model):
    """The naive forecast: the same value as 24 hours before."""

    name = "baseline"

    def fit(self, features, targets, train):
        return self

    def _predict(self, features, hours):
        return current_values(features.loc[hours])


class TabularModel(Model):
    """One scikit-learn estimator per target, using every numeric feature."""

    # Learn the change from the current value instead of the value itself.
    predicts_change = False

    def fit(self, features, targets, train):
        numeric = features.loc[train].select_dtypes("number")
        self.columns = [name for name in numeric if numeric[name].nunique() > 1]
        inputs = self.inputs(features, train)
        start = self.offsets(features, train)
        self.estimators = {}
        for name in self.targets:
            values = targets.loc[train, f"target_{name}"] - start[name]
            known = values.notna()
            estimator = self.make_estimator(values[known], classify=name == "rain")
            self.estimators[name] = estimator.fit(inputs[known], values[known])
        return self

    def inputs(self, features, hours) -> pd.DataFrame:
        return features.loc[hours, self.columns].astype("float32")

    def offsets(self, features, hours) -> pd.DataFrame:
        """What is added to each estimator's output. Rain is always a probability."""
        values = current_values(features.loc[hours])
        return values.assign(rain=0.0) if self.predicts_change else values * 0.0

    def make_estimator(self, labels: pd.Series, classify: bool):
        raise NotImplementedError

    def _predict(self, features, hours):
        inputs, start = self.inputs(features, hours), self.offsets(features, hours)
        result = {}
        for name in self.targets:
            estimator = self.estimators[name]
            if name == "rain":
                result[name] = estimator.predict_proba(inputs)[:, 1]
            else:
                result[name] = start[name] + estimator.predict(inputs)
        return pd.DataFrame(result, index=hours)


class RidgeModel(TabularModel):
    """Linear models with a strong penalty, because the features overlap a lot."""

    name = "ridge"
    predicts_change = True

    def make_estimator(self, labels, classify):
        settings = load_config()["training"]["ridge"]
        if classify:
            estimator, scoring = LogisticRegression(max_iter=500), "neg_brier_score"
            grid = {"logisticregression__alpha": settings["logistic_alphas"]}
        else:
            estimator, scoring = Ridge(), "neg_root_mean_squared_error"
            grid = {"ridge__alpha": settings["alphas"]}
        # The scaler and imputer are inside the pipeline, so they only see training rows.
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        folds = TimeSeriesSplit(n_splits=3, gap=2 * HORIZON_HOURS).split(labels)
        if classify:
            # The first months can be completely dry, and a fold needs both outcomes.
            folds = (fold for fold in folds if labels.iloc[fold[0]].nunique() > 1)
        return GridSearchCV(pipeline, grid, scoring=scoring, cv=list(folds))

    def fit(self, features, targets, train):
        super().fit(features, targets, train)
        self.estimators = {name: search.best_estimator_ for name, search in self.estimators.items()}
        return self


class ForestModel(TabularModel):
    name = "random_forest"

    def make_estimator(self, labels, classify):
        settings = load_config()["training"]["random_forest"]
        kind = RandomForestClassifier if classify else RandomForestRegressor
        forest = kind(**settings, n_jobs=-1, random_state=SEED)
        return make_pipeline(SimpleImputer(strategy="median"), forest)


# --- SARIMAX ---


def _sarimax(values: np.ndarray, order, seasonal_order) -> SARIMAX:
    return SARIMAX(
        values,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )


def _fit_sarimax(values: np.ndarray, order, seasonal_order, max_iterations: int) -> np.ndarray:
    with warnings.catch_warnings():
        # Reaching the iteration limit is acceptable: the fit is judged on validation.
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return (
            _sarimax(values, order, seasonal_order).fit(disp=False, maxiter=max_iterations).params
        )


def _forecast_sarimax(values: np.ndarray, params, order, seasonal_order) -> np.ndarray:
    """Forecast 24 hours ahead from every hour, with one pass of the Kalman filter.

    The filter gives the predicted state for the next hour, using data up to each hour.
    Moving that state another 23 hours forward gives the forecast.
    """
    filtered = _sarimax(values, order, seasonal_order).filter(params).filter_results
    transition = np.linalg.matrix_power(filtered.transition[:, :, 0], HORIZON_HOURS - 1)
    return filtered.design[0, :, 0] @ transition @ filtered.predicted_state[:, 1:]


class SarimaxModel(Model):
    """One seasonal ARIMA per target, which only sees that target's own past."""

    name = "sarimax"

    def fit(self, features, targets, train):
        settings = load_config()["training"]["sarimax"]
        self.order, self.seasonal_order = settings["order"], settings["seasonal_order"]
        recent = current_values(features.loc[train]).iloc[-settings["fit_days"] * 24 :]
        params = Parallel(n_jobs=SARIMAX_JOBS)(
            delayed(_fit_sarimax)(
                recent[name].to_numpy(),
                self.order,
                self.seasonal_order,
                settings["max_iterations"],
            )
            for name in self.targets
        )
        self.estimators = dict(zip(self.targets, params, strict=True))
        return self

    def _predict(self, features, hours):
        first = hours[0] - pd.Timedelta(hours=CONTEXT_HOURS)
        history = current_values(features.loc[first : hours[-1]]).asfreq("h")
        result = {
            name: _forecast_sarimax(
                history[name].to_numpy(), self.estimators[name], self.order, self.seasonal_order
            )
            for name in self.targets
        }
        return pd.DataFrame(result, index=history.index).loc[hours]


# --- LSTM ---


class LstmNetwork(nn.Module):
    def __init__(self, inputs: int, hidden: int, outputs: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, outputs)

    def forward(self, sequences):
        return self.output(self.dropout(self.lstm(sequences)[0][:, -1]))


class LstmModel(Model):
    """One network that reads the last 48 hours and predicts every target.

    It learns the change from the current value, and the rain probability directly.
    """

    name = "lstm"
    INPUTS = [
        *MAIN_METRICS,
        *EXTRA_METRICS,
        "hour_sin",
        "hour_cos",
        "day_of_year_sin",
        "day_of_year_cos",
    ]
    CHANGES = [name for name in TARGET_METRICS if name != "rain"]

    def fit(self, features, targets, train):
        self.settings = load_config()["training"]["lstm"]
        torch.manual_seed(SEED)
        inputs = features.loc[train, self.INPUTS]
        self.mean, self.std = inputs.mean(), inputs.std().replace(0, 1)

        changes = targets.loc[train, [f"target_{name}" for name in self.CHANGES]]
        changes = changes - current_values(features.loc[train])[self.CHANGES].to_numpy()
        labels = changes.assign(rain=targets.loc[train, "target_rain"])
        # A missing target or current value would turn the whole loss into "not a number".
        labels = labels[labels.index >= features.index[0] + self.lookback].dropna()

        # The newest training rows decide when to stop. The gap avoids shared hours.
        cut = int(len(labels) * 0.88)
        fit_hours, stop_hours = labels.index[:cut], labels.index[cut + 2 * HORIZON_HOURS :]
        self.scale = changes.loc[fit_hours].std().to_numpy()
        labels[changes.columns] = labels[changes.columns] / self.scale

        self._train(features, labels.loc[fit_hours], labels.loc[stop_hours])
        return self

    @property
    def lookback(self) -> pd.Timedelta:
        return pd.Timedelta(hours=self.settings["sequence_hours"] - 1)

    def sequences(self, features: pd.DataFrame, hours: pd.DatetimeIndex) -> torch.Tensor:
        """Return an array of hours x time steps x inputs."""
        length = self.settings["sequence_hours"]
        rows = features.loc[hours[0] - self.lookback : hours[-1], self.INPUTS].asfreq("h").ffill()
        scaled = ((rows - self.mean) / self.std).fillna(0).to_numpy(dtype="float32")
        windows = torch.from_numpy(scaled).unfold(0, length, 1).transpose(1, 2)
        return windows[rows.index.get_indexer(hours) - (length - 1)]

    def network(self) -> LstmNetwork:
        network = LstmNetwork(
            len(self.INPUTS),
            self.settings["hidden_size"],
            len(self.CHANGES) + 1,
            self.settings["dropout"],
        )
        if hasattr(self, "weights"):
            network.load_state_dict({k: torch.tensor(v) for k, v in self.weights.items()})
        return network.eval()

    def _train(self, features, fit_labels: pd.DataFrame, stop_labels: pd.DataFrame) -> None:
        def loss(output, labels):
            changes = nn.functional.mse_loss(output[:, :-1], labels[:, :-1])
            rain = nn.functional.binary_cross_entropy_with_logits(output[:, -1], labels[:, -1])
            return len(self.CHANGES) * changes + rain

        inputs = self.sequences(features, fit_labels.index)
        labels = torch.tensor(fit_labels.to_numpy(dtype="float32"))
        stop_inputs = self.sequences(features, stop_labels.index)
        stop_targets = torch.tensor(stop_labels.to_numpy(dtype="float32"))

        network = self.network()
        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=self.settings["learning_rate"],
            weight_decay=self.settings["weight_decay"],
        )
        best_loss, self.epochs = float("inf"), 0
        for epoch in range(1, self.settings["max_epochs"] + 1):
            network.train()
            # Sequences are visited in random order. The split itself stays in time order.
            for batch in torch.randperm(len(inputs)).split(self.settings["batch_size"]):
                optimizer.zero_grad()
                loss(network(inputs[batch]), labels[batch]).backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
            network.eval()
            with torch.no_grad():
                stop_loss = loss(network(stop_inputs), stop_targets).item()
            if stop_loss < best_loss:
                best_loss, self.epochs = stop_loss, epoch
                weights = {k: v.numpy().copy() for k, v in network.state_dict().items()}
            elif epoch - self.epochs >= self.settings["patience"]:
                break
        self.weights = weights

    def _predict(self, features, hours):
        with torch.no_grad():
            output = self.network()(self.sequences(features, hours)).numpy()
        result = current_values(features.loc[hours])[self.CHANGES] + output[:, :-1] * self.scale
        result["rain"] = 1 / (1 + np.exp(-output[:, -1]))
        return result


CANDIDATES = (SarimaxModel, RidgeModel, ForestModel, LstmModel)
