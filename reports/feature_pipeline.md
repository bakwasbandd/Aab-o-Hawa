# Feature pipeline

`pipelines/feature_pipeline.py` runs every hour. `pipelines/backfill.py` loads past dates with the
same functions.

1. **Collect** the sources in parallel. A source that fails is logged and skipped.
2. **Fuse** them into one row per hour (UTC), keeping every source value in its own column.
3. **Choose** one observed value per metric by source priority, and record its source.
4. **Impute** gaps from past data and flag them.
5. **Build** features and store both tables in Hopsworks.

## Source priority

| Metric | First | Second |
|---|---|---|
| Temperature, humidity, precipitation, wind, pressure, cloud cover | Open-Meteo | OpenWeather |
| UV index | Open-Meteo air quality (CAMS) | Open-Meteo weather |
| Pollutants and AQI | Open-Meteo air quality (CAMS) | OpenWeather |

- Open-Meteo is first because it has the same variables for past and live dates, so models
  are trained and used on consistent inputs.
- Open-Meteo values come from weather and air-quality models for the city's grid cell. They
  are not station measurements.
- For UV, CAMS is first because the weather value peaks too low for Karachi: 7.85 in two years,
  against 11.8 for CAMS. See the UV section of the data analysis.
- Wind speed and direction always come from the same source within an hour.
- OpenWeather weather and AQICN give only the current reading. It is placed on the nearest
  complete hour, and later runs keep it.

## AQI

The AQI is calculated from pollutant concentrations with the US EPA breakpoints of 2024 (40 CFR
Part 58, Appendix G). It is updated hourly from trailing averages: 24 hours for PM2.5 and PM10,
8 hours for ozone and CO, and 1 hour for NO2, SO2 and high ozone. An average needs 75% of its
hours.

Compared with Open-Meteo's own `us_aqi` for the year to 2026-12-24 (8,744 hours), the mean
absolute difference is 1.14 points and the correlation is 0.992.

Two other values are stored but never used as the AQI:

- **AQICN** (`aqi_aqicn`): one sensor that reports only particles, at its latest reading rather
  than a 24-hour average.
- **OpenWeather's own index**: a 1 to 5 scale, not comparable with the US AQI, so it is not
  stored. Its pollutant concentrations are used instead.

## Missing values

Only past data is used, in this order:

1. The next source by priority. This is an observed value, not an imputed one.
2. For the first 3 hours after the last observed value, repeat that value.
3. After that, use the median of the same hour on the previous 7 days (at least 3 needed).
4. Otherwise leave it null.

The length of a gap is unknown while it is happening, so the first 3 hours of a long gap also
follow step 2. This keeps the backfill and the live run identical. Precipitation is never
filled. Each metric has `<metric>_is_imputed` and `<metric>_imputation_method` columns.

Imputed values exist only in `features_hourly`. Forecast targets and scores must use
`raw_observations`, which never contains imputed values.

## Features

- Time in local hours: hour, day of week, day of month, month and day of year, with sine and
  cosine for the cyclic ones.
- For the eight forecast series (AQI, temperature, precipitation, humidity, UV, wind speed, wind
  u and wind v): lags of 1, 2, 3, 6, 12, 24 and 48 hours; changes over 1, 3 and 24 hours; and
  mean, minimum, maximum and standard deviation over 3, 6, 12 and 24 hours. Precipitation also
  has sums.
- Current values of dew point, pressure, cloud cover and six pollutants.

## Backfill

- Past weather comes from Open-Meteo's Historical Forecast endpoint. Over the 60 days to
  2026-12-25, every value of all nine weather variables was identical to the live endpoint's.
- Past pollutants come from the same Open-Meteo endpoint as live ones.
- OpenWeather and AQICN are not used: OpenWeather's older history was failing, and AQICN has none.
  Their columns are null for past dates.
- Dates are loaded in batches of 183 days. Each batch also fetches the 10 days before it, so its
  first features are the same as in one continuous run. A test checks this.
- A batch is stored only if every source answered. Stored batches are skipped on the next run.

## Targets

The target for hour t is the value observed at t + 24 hours, for AQI, temperature, precipitation,
rain (0.1 mm or more), humidity, UV index, wind speed, wind u and wind v.

- The shift uses timestamps, so a missing row cannot misalign it.
- Targets come from `raw_observations`, so an imputed value is never a target. Where the
  observation is missing, the target is null.
- They are calculated when the data is read (`features/targets.py`) and not stored a second time.
  Stored targets would have to be updated a day later, and could go stale.
- The newest 24 hours have no target. They are used for forecasting only, and predicting on them
  gives the next 24 hours.

## Storage

| Feature group | Key | Contents |
|---|---|---|
| `raw_observations` | city, hour | Source values, observed values, chosen source |
| `features_hourly` | city, hour | Imputed values, flags, features |
| `failures` | run, component | Failed sources |

Each run rewrites the last 48 hours. Rows are matched by city and hour, so this updates them
without duplicates, and also fills hours that earlier runs missed.
