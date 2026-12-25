import numpy as np
import pandas as pd
import pytest

from aabohawa.feature_pipeline import process_hours
from aabohawa.features.targets import HORIZON, TARGET_METRICS
from aabohawa.ingest.fuse import source_columns
from aabohawa.training import models as models_module
from aabohawa.training.champion import beats_current, fair_hours
from aabohawa.training.evaluate import (
    angular_error,
    compare,
    direction_from_components,
    pick_best,
    score,
)
from aabohawa.training.models import (
    CANDIDATES,
    Baseline,
    LstmModel,
    Model,
    RidgeModel,
    SarimaxModel,
    current_values,
)
from aabohawa.training.report import write_report
from aabohawa.training.split import make_split

SETTINGS = {
    "training": {
        "validation_days": 10,
        "gap_hours": 24,
        "ridge": {"alphas": [100, 1000], "logistic_alphas": [100]},
        "random_forest": {
            "n_estimators": 5,
            "min_samples_leaf": 15,
            "max_features": 0.25,
            "max_samples": 0.5,
        },
        "sarimax": {
            "order": [1, 0, 0],
            "seasonal_order": [0, 1, 1, 24],
            "fit_days": 10,
            "max_iterations": 3,
        },
        "lstm": {
            "sequence_hours": 12,
            "hidden_size": 4,
            "dropout": 0.1,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "batch_size": 128,
            "max_epochs": 2,
            "patience": 1,
        },
    }
}


@pytest.fixture(scope="module")
def data():
    """60 days with a daily cycle and noise, as features and observations."""
    hours = pd.date_range("2026-01-01", periods=1440, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    cycle = np.sin(2 * np.pi * hours.hour / 24).to_numpy()[:, None]
    values = 20 + 8 * cycle + rng.normal(0, 2, (len(hours), len(source_columns())))
    sources = pd.DataFrame(values, index=hours, columns=source_columns())
    for column in sources.filter(like="precipitation"):
        sources[column] = np.where(rng.random(len(hours)) < 0.3, 1.0, 0.0)
    nothing = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    observations, features = process_hours([sources], nothing, hours)
    return features, observations


@pytest.fixture(autouse=True)
def small_settings(monkeypatch):
    monkeypatch.setattr("aabohawa.training.split.load_config", lambda: SETTINGS)
    monkeypatch.setattr(models_module, "load_config", lambda: SETTINGS)
    monkeypatch.setattr(models_module, "SARIMAX_JOBS", 1)


def test_split_is_in_time_order_with_a_gap(data):
    split = make_split(*data)
    last_training_target = split.train[-1] + HORIZON
    assert split.validation[0] - last_training_target >= pd.Timedelta(hours=24)
    assert split.train.is_monotonic_increasing
    assert len(split.forecast) == 24
    assert split.validation[-1] < split.forecast[0]


@pytest.mark.parametrize("kind", CANDIDATES)
def test_model_predicts_every_target_without_using_the_future(kind, data):
    features, _ = data
    split = make_split(*data)
    model = kind().fit(features, split.targets, split.train)
    hours = split.validation[:48]
    predictions = model.predict(features, hours)
    assert list(predictions.columns) == list(TARGET_METRICS)
    assert predictions.index.equals(hours)
    assert predictions.notna().all().all()
    assert predictions["rain"].between(0, 1).all()
    assert (predictions["precipitation"] >= 0).all()

    # Change every numeric feature after the last hour. Nothing may move.
    changed = features.copy()
    numeric = changed.select_dtypes("float").columns
    changed.loc[changed.index > hours[-1], numeric] = 1e6
    pd.testing.assert_frame_equal(model.predict(changed, hours), predictions)


@pytest.mark.parametrize("kind", [RidgeModel, LstmModel, SarimaxModel])
def test_model_learns_nothing_from_validation_rows(kind, data):
    features, _ = data
    split = make_split(*data)
    normal = kind().fit(features, split.targets, split.train)
    broken_features, broken_targets = features.copy(), split.targets.copy()
    later = features.index > split.train[-1]
    broken_features.loc[later, features.select_dtypes("float").columns] = 1e6
    broken_targets.loc[split.targets.index > split.train[-1]] = 1e6
    other = kind().fit(broken_features, broken_targets, split.train)
    hours = split.train[-24:]
    pd.testing.assert_frame_equal(normal.predict(features, hours), other.predict(features, hours))


def test_one_metric_can_be_stored_on_its_own(data):
    features, _ = data
    split = make_split(*data)
    model = RidgeModel().fit(features, split.targets, split.train)
    part = model.only(["humidity"])
    assert list(part.estimators) == ["humidity"]
    hours = split.forecast
    expected = model.predict(features, hours)[["humidity"]]
    pd.testing.assert_frame_equal(part.predict(features, hours), expected)


def test_sarimax_forecast_matches_the_library(data):
    features, _ = data
    values = current_values(features)["temperature"].to_numpy()[:400]
    order, seasonal = [1, 0, 0], [0, 1, 1, 24]
    params = models_module._fit_sarimax(values, order, seasonal, 3)
    ours = models_module._forecast_sarimax(values, params, order, seasonal)[-1]
    library = models_module._sarimax(values, order, seasonal).filter(params).forecast(24)[-1]
    assert ours == pytest.approx(library)


def test_scores():
    hours = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    targets = pd.DataFrame({"target_humidity": [1.0, 2.0, 3.0, np.nan]}, index=hours)
    predictions = pd.DataFrame({"humidity": [1.0, 2.0, 6.0, 9.0]}, index=hours)
    result = score("humidity", predictions, targets)
    assert result["hours"] == 3
    assert result["rmse"] == pytest.approx(np.sqrt(3))
    assert result["mae"] == pytest.approx(1)
    assert result["r2"] == pytest.approx(1 - 9 / 2)


def test_rain_uses_the_brier_score():
    hours = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    targets = pd.DataFrame({"target_rain": [1.0, 0.0]}, index=hours)
    result = score("rain_probability", pd.DataFrame({"rain": [0.8, 0.4]}, index=hours), targets)
    assert result["brier"] == pytest.approx((0.04 + 0.16) / 2)


def test_angles_wrap_around_north():
    error = angular_error(pd.Series([350.0, 10.0, 90.0]), pd.Series([10.0, 350.0, 270.0]))
    assert error.tolist() == [20, 20, 180]
    u, v = pd.Series([10.0, 0.0]), pd.Series([0.0, -10.0])
    assert direction_from_components(u, v).tolist() == pytest.approx([270, 0])


def test_models_must_be_scored_on_the_same_hours(data):
    split = make_split(*data)
    model = Baseline()
    parts = {
        "baseline": model.predict(split.features, split.validation),
        "other": model.predict(split.features, split.validation[1:]),
    }
    with pytest.raises(ValueError, match="same hours"):
        compare(parts, split.targets)


def test_an_hour_one_model_cannot_predict_is_left_out_for_all(data):
    split = make_split(*data)
    complete = Baseline().predict(split.features, split.validation)
    gap = complete.copy()
    gap.iloc[:5, gap.columns.get_loc("humidity")] = np.nan
    result = compare({"baseline": complete, "other": gap}, split.targets)
    hours = result.set_index(["metric", "model"])["hours"]
    assert hours["humidity", "baseline"] == hours["humidity", "other"] == len(complete) - 5
    assert hours["aqi", "baseline"] == len(complete)


def test_missing_values_do_not_break_training(data):
    features, _ = data
    split = make_split(*data)
    gaps = features.copy()
    gaps.loc[split.train[100:110], "precipitation"] = np.nan
    for kind in CANDIDATES:
        model = kind().fit(gaps, split.targets, split.train)
        assert model.predict(features, split.validation[:24]).notna().all().all(), kind.name


def test_report_says_when_the_winner_has_a_higher_mae(data, monkeypatch):
    split = make_split(*data)
    settings = {**SETTINGS, "city": {"timezone": "Asia/Karachi"}}
    monkeypatch.setattr("aabohawa.training.report.load_config", lambda: settings)
    baseline = Baseline().predict(split.features, split.validation)
    predictions = {"baseline": baseline, "ridge": baseline + 5}
    scores = compare(predictions, split.targets)
    best = dict.fromkeys(scores["metric"].unique(), "baseline")
    assert "higher MAE" not in write_report(split, predictions, scores, best, "x")
    assert "baseline for humidity." in write_report(
        split, predictions, scores, {**best, "humidity": "ridge"}, "x"
    )


def comparison(**scores):
    return pd.DataFrame(
        [{"metric": "aqi", "model": name, "rmse": value} for name, value in scores.items()]
    )


def test_baseline_is_kept_when_nothing_beats_it():
    assert pick_best(comparison(baseline=5.0, ridge=6.0, lstm=5.0)) == {"aqi": "baseline"}
    assert pick_best(comparison(baseline=5.0, ridge=4.0, lstm=4.5)) == {"aqi": "ridge"}


class Offset(Model):
    """Predicts the truth plus a fixed error."""

    def __init__(self, targets, error):
        self.truth, self.error, self.targets = targets, error, ["humidity"]
        self.name = f"offset {error}"

    def _predict(self, features, hours):
        truth = self.truth.loc[hours, ["target_humidity"]]
        return truth.set_axis(["humidity"], axis=1) + self.error


@pytest.mark.parametrize(
    ("new_error", "current_error", "replaced"),
    [(1, 2, True), (2, 1, False), (1, 1, False), (1, 1 + 1e-12, False)],
)
def test_current_model_is_replaced_only_by_a_better_one(data, new_error, current_error, replaced):
    split = make_split(*data)
    new, current = Offset(split.targets, new_error), Offset(split.targets, current_error)
    result = beats_current(
        "humidity",
        new,
        current,
        split.train[-1].isoformat(),
        split.features,
        split.targets,
        split.validation,
    )
    assert result[0] is replaced


def test_first_model_is_always_used(data):
    split = make_split(*data)
    result = beats_current(
        "humidity", Baseline(), None, None, split.features, split.targets, split.validation
    )
    assert result[0] is True


def test_current_model_is_not_scored_on_hours_it_was_trained_on(data):
    split = make_split(*data)
    trained_until = split.validation[50]
    hours = fair_hours(split.validation, trained_until.isoformat())
    assert hours[0] > trained_until + HORIZON
