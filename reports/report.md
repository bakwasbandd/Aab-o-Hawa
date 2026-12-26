# Aab-o-Hawa: project report

Live dashboard: [aabohawa.streamlit.app](https://aabohawa.streamlit.app/). Numbers are from real runs up to
26 December 2026. Each section links to a page with more detail.

## 1. Summary

Aab-o-Hawa forecasts six weather and air-quality metrics for Karachi for each of the next 24 hours: AQI,
temperature, precipitation (amount and chance), humidity, UV index, and wind (speed and direction). It
collects data, trains models, writes alerts and a daily report, and watches itself for drift, all on free
services.

**What works**

- For every metric, the best model has a lower error than "the same as yesterday" on six months of data that it
  was not trained on: 4% lower for temperature, and up to 41% lower for the chance of rain.
- On past data, the AQI advisory found 52 of 60 bad days, and 79% of its alarms were right. The UV advisory found
  84 of 106 days, and 90% were right.
- Every part keeps going when something fails. If the LLM fails, a template writes the texts. If a model or an
  input is missing, the baseline is used. If a source fails, the next one is used.

**What does not work well**

- **Serious warnings are often missed.** The AQI warning (above 150) found 1 of 9 days, and the UV warning (8 or
  more) 3 of 25. The models are trained to be right on average, so they predict extreme values too low.
- **The hourly schedule is not hourly.** GitHub started 3 scheduled runs in the first 19 hours.
- **The agents have only run live for a few hours.** Section 8 separates results on past data, which are solid,
  from live results, which are not enough yet.

## 2. How it fits together

```mermaid
flowchart LR
  S[Open-Meteo, OpenWeather, AQICN] --> F[Feature pipeline, hourly]
  F --> H[(Hopsworks Feature Store)]
  H --> T[Training, daily]
  T --> R[(Model Registry)]
  H --> A
  R --> A
  subgraph A [LangGraph agents, hourly]
    direction TB
    A1[Forecast] --> A2[Alert] --> A3[Weather report] --> A4[Drift]
  end
  A -->|forecasts, alerts, logs| H
  A -->|drift| T
  H --> D[Streamlit dashboard]
```

GitHub Actions runs the pipelines. Hopsworks stores all data, logs and models. Groq provides the LLM.

## 3. Data sources

| Source | Used for |
|---|---|
| [Open-Meteo](https://open-meteo.com/) weather | First choice for temperature, humidity, precipitation, wind, pressure and clouds. Live and two years back |
| Open-Meteo air quality (the CAMS model) | First choice for pollutants, AQI and UV. Live and two years back |
| [OpenWeather](https://openweathermap.org/api) | Second choice for weather and pollutants |
| [AQICN](https://aqicn.org/api/) | A station at the University of Karachi, for comparison only |

Open-Meteo is an addition to the sources in the brief. It was needed because AQICN has no history, and
OpenWeather's history was not usable: the weather history needs a paid plan, and its pollution history returned
server errors for dates 30 days back and more. Open-Meteo also has the same variables for past and live dates, so
the models are trained and used on the same kind of data.

There are 17,579 hours, from 24 December 2024 to 26 December 2026, with no missing hour and no duplicate.

**Two limits of this data matter for every result below:**

- "Observed" values come from weather and air-quality models for the city's grid cell, not from instruments. Errors
  in this report say how close the forecasts are to those values.
- The sources disagree on pollution. In the 72 hours that both cover, CAMS has an average PM2.5 of 33 µg/m³ and
  OpenWeather 24. The AQICN station gave between 50 and 160 in 8 readings, while our 24-hour AQI was 92 to 96. More
  weeks are needed to judge which is closer.

The AQI is calculated from concentrations with the 2024 US EPA breakpoints. It differs from Open-Meteo's own US AQI by
1.1 points on average over a year (correlation 0.992).

Details: [data availability](data_availability.md), [feature pipeline](feature_pipeline.md).

## 4. Fusion and missing values

Each hour is one row in UTC. Every source keeps its own columns, and one observed value per metric is chosen by a
fixed priority. The chosen source is stored next to it. Sources are never averaged, because a change in the mix would
look like a change in the weather.

Gaps are filled in this order, using **only past data**:

1. The next source by priority. This counts as observed.
2. For up to 3 hours, the last value.
3. After that, the median of the same hour on the last 7 days.
4. Otherwise it stays empty.

Rain is never filled, because a repeated rain value is likely to be wrong. Filled values are flagged and only used as
inputs. They are never a training target, and never used to score a forecast.

**So far no value has had to be filled**, because the first source was always available. The rules are therefore
checked by tests and not by real outages.

## 5. Features and targets

- Time of day and year (as cycles), lags from 1 to 48 hours, changes over 1, 3 and 24 hours, and the mean, lowest,
  highest and standard deviation over 3 to 24 hours.
- Wind as west–east and south–north parts, because 359° and 1° are nearly the same direction.
- The target of an hour is the value observed 24 hours later, found by time and not by row position. The newest 24 hours
  have no target, so they are only used to forecast.

The hourly run and the backfill use the same functions, and tests check that no feature uses future data.

## 6. What the data shows

The [notebook](../notebooks/eda.ipynb) analyses each metric. The findings that shaped the system:

- Winter is the polluted season. AQI averages about 111 in December and 76 in September.
- "The same as yesterday" is already very good for temperature and UV, so little improvement is possible there.
- It is dry 93% of the time. The amount of rain is nearly unpredictable a day ahead, but whether it rains is not. So
  the two have separate models.
- One UV source never passes 7.85, while published values for Karachi reach 11 to 12. We switched to CAMS, which reaches
  11.8, and rebuilt the stored data.
- All series are stationary after a 24-hour difference, which set the form of the SARIMAX model.

## 7. Models

Four models from three families are compared with a baseline, the value 24 hours before: **SARIMAX**
(statistical), **Ridge** and **Random Forest** (classical), and an **LSTM** in PyTorch (deep learning).

- Training: 24 December 2024 to 26 June 2026. Validation: 28 June to 25 December 2026 (4,320 hours), never shuffled,
  with a gap of 24 hours in between.
- All models are scored on the same hours. Settings were chosen on earlier data, not on the validation hours.

Scores of training run `2609d576dc56`, which ran on GitHub:

| Metric | Baseline | SARIMAX | Ridge | Random Forest | LSTM | Best against baseline |
|---|---|---|---|---|---|---|
| AQI (RMSE) | 14.6 | 14.5 | 12.0 | **11.2** | 13.3 | 23% lower |
| Temperature, °C (RMSE) | 1.01 | 1.03 | 0.978 | **0.970** | 0.979 | 4% lower |
| Precipitation, mm (RMSE) | 0.0693 | **0.0538** | 0.0673 | 0.0605 | 0.0722 | 22% lower |
| Rain probability (Brier) | 0.118 | 0.0787 | 0.0711 | **0.0689** | 0.0798 | 41% lower |
| Humidity, % (RMSE) | 11.4 | 11.1 | 10.3 | **9.84** | 10.3 | 14% lower |
| UV index (RMSE) | 0.553 | 0.541 | 0.526 | **0.488** | 0.541 | 12% lower |
| Wind speed, m/s (RMSE) | 0.827 | 0.867 | 0.753 | **0.743** | 0.751 | 10% lower |
| Wind direction, ° (mean angle) | 23.2 | 25.8 | **20.9** | 20.9 | 22.2 | 10% lower |

RMSE, MAE and R² of the best models:

| Metric | Model | RMSE | MAE | R² | Baseline R² |
|---|---|---|---|---|---|
| AQI | Random Forest | 11.2 | 7.90 | 0.702 | 0.494 |
| Temperature | Random Forest | 0.970 | 0.664 | 0.933 | 0.927 |
| Precipitation | SARIMAX | 0.0538 | 0.0231 | 0.063 | −0.557 |
| Rain probability | Random Forest | 0.262 | 0.145 | 0.233 | −0.309 |
| Humidity | Random Forest | 9.84 | 6.47 | 0.762 | 0.681 |
| UV index | Random Forest | 0.488 | 0.188 | 0.951 | 0.938 |
| Wind speed | Random Forest | 0.743 | 0.580 | 0.638 | 0.552 |
| Wind direction (u and v, m/s) | Ridge | 0.930 | 0.702 | 0.711 | 0.638 |

**Reading these scores**

- Random Forest wins 6 of 8. The LSTM has about 13,000 hours to learn from, which is little for a neural network.
- The rain amount is barely predictable (R² 0.06). Its model has a *higher* MAE than the baseline (0.0231 against 0.0183)
  and wins on RMSE only by avoiding large errors.
- Errors are largest in winter for AQI and humidity, and in the monsoon for rain and UV. The validation period has no
  spring, so spring errors are unknown.

**Model Registry.** Each metric has its own registered model. A new version is added only if it scores better than the
one in use, on hours that neither was trained on. The run above replaced 5 of 8 models, with gains of 0.06% to
0.43%.

**Explanations.** SHAP values are calculated after each training run: exact for Ridge and Random Forest, sampled for the
LSTM, and coefficients for SARIMAX. For AQI the most important inputs are PM2.5, then the current AQI. The dashboard also
shows why each forecast is what it is.

Details: [training](training.md). An earlier run has all scores and the errors by season in
[model comparison](model_comparison.md).

## 8. The agents and how well they work

Four agents are nodes in one LangGraph graph and share one state. What the next run needs is saved in the
Forecast Ledger. Rules, thresholds with their sources, and fallbacks are described in [agents](agents.md).

- The **Forecast Agent** makes 24 forecasts per metric.
- The **Alert Agent** uses fixed rules. The LLM only words the messages for the general public, sensitive groups and
  outdoor workers. It never decides whether there is a hazard.
- The **Weather Report Agent** writes a report every day and after every new alert.
- The **Drift Agent** compares inputs with training data, and recent errors with usual errors. It alerts the team and
  can start a training run.

All numbers in this section come from [agent performance](agent_performance.md), which
`pipelines/measure_agents.py` writes from the stored logs.

### Alert quality

On the validation period, about 180 days that the models had not seen:

| Rule | Days found | Missed | False alarms | Share found | Alarms that were right |
|---|---|---|---|---|---|
| AQI above 100 (advisory) | 52 | 8 | 14 | 87% | 79% |
| AQI above 150 (warning) | 1 | 8 | 0 | 11% | 100% |
| Chance of rain 50% or more (advisory) | 21 | 50 | 2 | 30% | 91% |
| Heat index 39.4 °C or more (advisory) | 8 | 13 | 8 | 38% | 50% |
| Heat index 41 °C or more (warning) | 2 | 8 | 1 | 20% | 67% |
| Humidity 15% or less (advisory) | 0 | 6 | 0 | 0% | never given |
| UV index 6 or more (advisory) | 84 | 22 | 9 | 79% | 90% |
| UV index 8 or more (warning) | 3 | 22 | 2 | 12% | 60% |

- Advisories for AQI and UV are useful. Rain alerts are nearly always right, but miss most rainy days.
- **Warnings miss most serious days.** A model that minimises the average error pulls extreme values towards the middle.
  Very dry air was never forecast.
- Rules for 38 °C, 42 °C, 10 °C, 40 km/h wind and 7.6 mm of rain were never met in this period, so they are untested on
  real cases.

Three starting thresholds were changed after looking at two years of data: rain from 70% to 50%, humid heat from "80%
humidity with 32 °C" to a heat index of 39.4 °C, and separate drift limits per input. The reasons are in
[agents](agents.md). The rain and heat thresholds were chosen with the help of this same period, so their results above are
somewhat too good.

**Live:** one advisory has been given, for an AQI peak of 111. No complete day has passed yet, so it cannot be judged.

### Drift detection

- **Live:** one full check has been stored, with no drift. The closest input was at 57% of its limit. Model drift needs 24
  hours of finished forecasts and has not been measured yet.
- **How often it would report drift:** on 28% of the validation days at least one input drifted, and on 6% three or more,
  which asks for training. With the usual PSI limit of 0.25, a typical day would have had 12 of 17 inputs in drift.
- **Test with injected changes (not real drift):** four of seven changes to real inputs were found: a stuck sensor, a wrong
  pressure unit, a wrong wind unit, and temperatures 8 °C too high. Three were not: temperatures 3 °C higher, humidity 20
  points higher, and PM2.5 doubled.
- Model drift is reported when the error of 72 hours reaches 2 to 3 times the usual one, or 9 times for rain.

The limits are a choice. They avoid constant false alarms, but only large changes are found. A smaller shift would have to
show up in the forecast errors first.

### LLM calls

- 3 calls to `openai/gpt-oss-120b` in the stored runs: 2 accepted and 1 rejected. The rejected answer contained a number
  that was not in the facts. The second attempt was accepted, so no template was needed. The longest answer took 2.3
  seconds.
- Every number and time in an answer is checked against the facts, and the advice must say who it is for. If two models fail, a
  template writes the text. Tests cover each step, and full runs without the LLM work.
- The checks cannot find everything. In early tests an answer used a correct number for the wrong statement, and
  another gave stricter advice than intended. Both led to changes in the facts and instructions.

### What is still missing

The live system has to run for several days before its alerts, drift checks and LLM calls can be judged. The script above will
then replace the preliminary numbers.

## 9. Automation

| Workflow | Runs | Result so far |
|---|---|---|
| Hourly | Every hour, or by hand | All runs that were not cancelled succeeded. About 6 minutes |
| Training | Every day, by hand, or on drift | 1 run by hand, succeeded in 9 minutes |
| CI | On every push | Passing |
| Backfill | By hand | The backfill was run on a local computer |
| Drift test | By hand | Tests the team alert and the training request. Not run yet |

Workflows that write data wait for each other. Each hourly run rewrites the last 48 hours, so a missed run is filled by
the next one. Only AQICN and OpenWeather's weather are lost, because they are only available live.

**GitHub does not start the hourly runs reliably:** 3 times in the first 19 hours. The [README](../README.md) describes how to
start them from an external timer.

## 10. Dashboard

The [dashboard](https://aabohawa.streamlit.app/) has six pages: the next 24 hours on a dial, forecasts with past results, alerts
and the report with all agent decisions, the data analysis, the model comparison with SHAP explanations, and system health
with drift and failed calls. It only reads, so visitors cannot start training or LLM calls. Details:
[dashboard](dashboard.md).

## 11. Issues and fixes

The [issues log](issues_log.md) has every problem. The most instructive ones:

| Problem | Cause | Fix |
|---|---|---|
| The backfill reported all rows as stored, but half were missing | The code waited for the wrong write job, because job IDs are not in time order | Start each job, wait for exactly that one, and read the rows back |
| The first agent run never ended | Seven write jobs at once are more than the free tier can run, and all waited for each other | Write two tables at a time, and stop jobs that take too long |
| UV warnings could never be given | The first source has peaks that are too low | Compare with published values, and change the source |
| Drift would have been reported every day | One week never looks like a whole season | Compare with the same season, with a limit per input |
| The report told everyone to stay indoors | The LLM merged the advice for three audiences | The answer must name the audiences, or it is rejected |
| Hourly runs start only a few times a day | GitHub drops scheduled runs | Runs fill the gaps of earlier ones. An external timer is described |

## 12. Limits and next steps

1. **Start the hourly runs from an external timer**, and measure the agents again after several days.
2. **Improve warnings.** Predict high values directly, for example the 90th percentile, and use that for the alert rules.
3. **Compare with instruments.** With some weeks of AQICN data, check how far the CAMS values are from the station.
4. **Check spring.** The validation period has no spring, because there are only two years of data.

## 13. Where each requirement is met

| Requirement | Where |
|---|---|
| Fetch, fuse, align and impute; time-based and derived features | `src/aabohawa/ingest`, `src/aabohawa/features`, sections 3 to 5 |
| Raw data and features in Hopsworks, every hour | `pipelines/feature_pipeline.py`, `hourly.yml` |
| Backfill with 24-hour targets; newest 24 hours only for forecasting | `pipelines/backfill.py`, `features/targets.py` |
| Three model families and a naive baseline; RMSE, MAE and R² for each metric | `src/aabohawa/training`, section 7 |
| Registry that replaces a model only when the new one is better | `training/champion.py`, `store/model_registry.py` |
| Training every day and when drift asks for it | `training.yml`, `drift/actions.py` |
| Four agents in one LangGraph graph, with state in the Forecast Ledger | `agents/graph.py` |
| Rule-based alerts on all six metrics, for three audiences | `agents/alert.py`, `config/config.yaml` |
| News-style report, daily and after a new alert | `agents/report.py` |
| LLM fallbacks | `agents/llm.py` |
| Data drift and model drift | `src/aabohawa/drift`, `agents/drift.py` |
| Forecast Ledger, agent call log, failure log and drift log in the Feature Store | `store/hopsworks_store.py`, [agents](agents.md) |
| EDA, and SHAP explanations | [notebook](../notebooks/eda.ipynb), `explain/shap_values.py` |
| Public dashboard with every component | [aabohawa.streamlit.app](https://aabohawa.streamlit.app/), section 10 |

## 14. Differences from the brief

- Open-Meteo was added as a source (section 3).
- Everything else in the brief is built. The drift-triggered training and the team alert are covered by automated tests, and
  can be tried on GitHub with the Drift test workflow.
