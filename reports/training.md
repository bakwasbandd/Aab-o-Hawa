# Training pipeline

`pipelines/train.py` reads features and observations from Hopsworks, trains every model, compares them
with the baseline, and registers the ones that are better. The scores are in
[model_comparison.md](model_comparison.md).

## Models

| Family | Model | How it is used |
|---|---|---|
| Baseline | Naive | The value 24 hours before the target time |
| Statistical | SARIMAX (2,0,0)(0,1,1,24) | One per target, fitted on the last 90 days of training data. It sees only that target's own past |
| Classical ML | Ridge, and logistic regression for rain | One per target, on all numeric features. Predicts the change from the current value |
| Classical ML | Random Forest | One per target, on all numeric features. Predicts the value itself |
| Deep learning | LSTM (PyTorch) | One network for all targets. Reads the last 48 hours of 21 inputs and predicts the change |

Nine targets are predicted: AQI, temperature, precipitation, rain (yes or no), humidity, UV index, wind
speed, and wind u and v. Wind direction comes from u and v.

- **SARIMAX** uses a 24-hour seasonal difference and no ordinary difference, as the stationarity tests in
  the data analysis suggest. Its forecasts are made for every hour in one pass, and a test checks that they
  are the same as the library's own.
- **Ridge** has a strong penalty, chosen by time-ordered cross-validation inside the training data. With a
  very strong penalty it becomes the baseline, which is a safe starting point.
- **Random Forest** did better on the value than on the change for 7 of 8 regression targets on earlier data.
- **LSTM** stops training when its loss on the newest 12% of the training data no longer improves.

These choices were made on data before the validation window. The validation scores were not used to tune
anything.

## Protocol

- The newest 180 days are for validation. They include monsoon, autumn and winter, but no spring.
- The last training target is at least 24 hours older than the first validation row.
- Scalers, imputers and feature selection are fitted on training rows only.
- All models are scored on exactly the same hours. An hour that one model cannot predict is left out for all.
- RMSE decides, except for the rain probability (Brier score) and wind direction (mean angular error).
- If no model beats the baseline for a metric, the baseline is used.

The model that is registered is the one that was scored. It is not refitted on the validation data, so its
score stays honest, and it can be compared fairly with later models.

## Model Registry

Each metric has its own registered model, `aabohawa_<metric>`. The newest version is the one in use.

- A new model is registered only if it scores better than the one in use, by more than rounding error. Both are scored again on
  the same new validation hours, without any hours the older model was trained on.
- Each version contains the model with its preprocessing, the feature list, the training and validation
  periods, the settings, its scores, the baseline's scores, and the training values that drift checks need.

The scores of every model in every run are stored in the `model_metrics` feature group.

## Explanations

After each run, the `explanations` feature group gets the most important inputs of each model in use, and
the main reasons for each of the newest 24 forecasts.

| Model | Method |
|---|---|
| Random Forest | SHAP TreeExplainer, exact |
| Ridge | SHAP LinearExplainer, exact |
| LSTM | SHAP GradientExplainer on a sample, approximate, added up over the 48 hours |
| SARIMAX | Its coefficients |

Many features carry nearly the same information, such as the AQI and its 3-hour mean. SHAP shares the
credit between them, so a single feature can look less important than it is.
