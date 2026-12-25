# Model comparison

Written by `pipelines/train.py`, run `d2e5d3310e03`.

- Training rows: 2024-12-24 00:00 to 2026-06-25 19:00 UTC (13,172 hours)
- Validation rows: 2026-06-27 20:00 to 2026-12-24 19:00 UTC (4,320 hours)
- Every forecast is for 24 hours after its row. All models are scored on the same hours.
- The baseline forecasts the value from 24 hours before the target time.

## Best model for each metric

| Metric | Best model | Decided by | Best score | Baseline | Lower error than baseline |
|---|---|---|---|---|---|
| aqi | random_forest | RMSE | 11.2 | 14.6 | 23% |
| temperature | random_forest | RMSE | 0.952 | 0.994 | 4% |
| precipitation | sarimax | RMSE | 0.0538 | 0.0693 | 22% |
| rain_probability | random_forest | Brier score | 0.0691 | 0.118 | 42% |
| humidity | random_forest | RMSE | 9.81 | 11.4 | 14% |
| uv_index | random_forest | RMSE | 0.487 | 0.553 | 12% |
| wind_speed | random_forest | RMSE | 0.738 | 0.822 | 10% |
| wind_direction | random_forest | angular error (degrees) | 20.7 | 23.1 | 10% |

Not better on every score: the best model has a higher MAE than the baseline for precipitation. It avoids large errors, at the cost of more small ones.

## All scores

| Metric | Model | Hours | RMSE | MAE | R² | Brier | Angular error |
|---|---|---|---|---|---|---|---|
| aqi | baseline | 4320 | 14.6 | 9.55 | 0.494 |  |  |
| aqi | sarimax | 4320 | 14.4 | 10.1 | 0.509 |  |  |
| aqi | ridge | 4320 | 12.0 | 8.28 | 0.656 |  |  |
| aqi | **random_forest** | 4320 | 11.2 | 7.92 | 0.699 |  |  |
| aqi | lstm | 4320 | 13.5 | 9.37 | 0.563 |  |  |
| temperature | baseline | 4320 | 0.994 | 0.676 | 0.926 |  |  |
| temperature | sarimax | 4320 | 1.01 | 0.712 | 0.924 |  |  |
| temperature | ridge | 4320 | 0.963 | 0.659 | 0.931 |  |  |
| temperature | **random_forest** | 4320 | 0.952 | 0.655 | 0.932 |  |  |
| temperature | lstm | 4320 | 1 | 0.692 | 0.925 |  |  |
| precipitation | baseline | 4320 | 0.0693 | 0.0184 | -0.559 |  |  |
| precipitation | **sarimax** | 4320 | 0.0538 | 0.0234 | 0.06 |  |  |
| precipitation | ridge | 4320 | 0.0674 | 0.0452 | -0.473 |  |  |
| precipitation | random_forest | 4320 | 0.0595 | 0.0281 | -0.15 |  |  |
| precipitation | lstm | 4320 | 0.0798 | 0.04 | -1.06 |  |  |
| rain_probability | baseline | 4320 | 0.344 | 0.118 | -0.317 | 0.118 |  |
| rain_probability | sarimax | 4320 | 0.281 | 0.174 | 0.118 | 0.0792 |  |
| rain_probability | ridge | 4320 | 0.267 | 0.156 | 0.207 | 0.0712 |  |
| rain_probability | **random_forest** | 4320 | 0.263 | 0.146 | 0.23 | 0.0691 |  |
| rain_probability | lstm | 4320 | 0.284 | 0.194 | 0.103 | 0.0806 |  |
| humidity | baseline | 4320 | 11.4 | 6.88 | 0.678 |  |  |
| humidity | sarimax | 4320 | 11.1 | 7.52 | 0.691 |  |  |
| humidity | ridge | 4320 | 10.3 | 6.78 | 0.739 |  |  |
| humidity | **random_forest** | 4320 | 9.81 | 6.43 | 0.761 |  |  |
| humidity | lstm | 4320 | 10.3 | 6.69 | 0.734 |  |  |
| uv_index | baseline | 4320 | 0.553 | 0.203 | 0.938 |  |  |
| uv_index | sarimax | 4320 | 0.541 | 0.207 | 0.941 |  |  |
| uv_index | ridge | 4320 | 0.526 | 0.213 | 0.944 |  |  |
| uv_index | **random_forest** | 4320 | 0.487 | 0.188 | 0.952 |  |  |
| uv_index | lstm | 4320 | 0.536 | 0.205 | 0.942 |  |  |
| wind_speed | baseline | 4320 | 0.822 | 0.643 | 0.56 |  |  |
| wind_speed | sarimax | 4320 | 0.861 | 0.669 | 0.518 |  |  |
| wind_speed | ridge | 4320 | 0.747 | 0.583 | 0.637 |  |  |
| wind_speed | **random_forest** | 4320 | 0.738 | 0.576 | 0.646 |  |  |
| wind_speed | lstm | 4320 | 0.773 | 0.607 | 0.611 |  |  |
| wind_direction | baseline | 4320 | 1.04 | 0.769 | 0.64 |  | 23.1 |
| wind_direction | sarimax | 4320 | 1.08 | 0.816 | 0.608 |  | 25.6 |
| wind_direction | ridge | 4320 | 0.925 | 0.698 | 0.713 |  | 20.7 |
| wind_direction | **random_forest** | 4320 | 0.919 | 0.692 | 0.717 |  | 20.7 |
| wind_direction | lstm | 4320 | 0.962 | 0.732 | 0.689 |  | 21.6 |

The best model for each metric is in bold. For wind direction, RMSE, MAE and R² are over
the u and v components in m/s. R² is usually poor for precipitation, because most hours
are dry and a few hours carry most of the rain.

## Error by season

The deciding score of each metric, for the validation hours in each season.

| Metric | Model | Winter (577 h) | Monsoon (2,279 h) | Autumn (1,464 h) |
|---|---|---|---|---|
| aqi | baseline | 27.9 | 7.9 | 14.9 |
| aqi | random_forest | 19.2 | 6.6 | 12.6 |
| temperature | baseline | 1.57 | 0.636 | 1.15 |
| temperature | random_forest | 1.53 | 0.607 | 1.09 |
| precipitation | baseline | 0.025 | 0.082 | 0.059 |
| precipitation | sarimax | 0.019 | 0.0647 | 0.0434 |
| rain_probability | baseline | 0.0312 | 0.202 | 0.0219 |
| rain_probability | random_forest | 0.0184 | 0.119 | 0.0116 |
| humidity | baseline | 16.9 | 4.07 | 15.6 |
| humidity | random_forest | 13.9 | 3.6 | 13.7 |
| uv_index | baseline | 0.218 | 0.715 | 0.293 |
| uv_index | random_forest | 0.197 | 0.627 | 0.268 |
| wind_speed | baseline | 0.882 | 0.802 | 0.828 |
| wind_speed | random_forest | 0.717 | 0.745 | 0.734 |
| wind_direction | baseline | 52.3 | 13.1 | 27.2 |
| wind_direction | random_forest | 44.8 | 10.9 | 26.6 |
