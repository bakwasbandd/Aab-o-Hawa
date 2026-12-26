# Agents

`pipelines/run_agents.py` runs four agents as nodes of one LangGraph graph. It runs after each hourly
ingestion.

```
load_state -> forecast -> alert -> [report due?] -> weather_report -> drift -> save_state
                              \-------------- no --------------/
```

All nodes share one state. What the next run needs (active alerts, the time of the last report, drift
status, the last training request, model versions and errors) is saved as a row of the Forecast Ledger with
`record = "state"`.

A node that fails does not stop the run. The failure is logged, and the other nodes go on.

## Forecast Agent

- Loads the model in use for each metric and forecasts the next 24 hours.
- The forecast for an hour is made from the features 24 hours before it. If those are missing, or a model
  cannot be loaded or fails, the baseline is used for those hours, and this is logged.
- Values are kept within physical limits, such as humidity between 0 and 100%.

## Alert Agent

Fixed rules in `config/config.yaml` decide whether there is a hazard. The LLM only words the messages.

| Metric | Advisory | Warning | Severe | Source |
|---|---|---|---|---|
| AQI | above 100 | above 150 | above 200 | [AirNow](https://www.airnow.gov/aqi/aqi-basics/) categories |
| Temperature | 38 °C or more, 10 °C or less | 42 °C or more | | Starting values. No official limits were found |
| Precipitation | chance of 50% or more | 7.6 mm/h or more | | [NOAA glossary](https://www.noaa.gov/jetstream/appendix/weather-glossary-r) for heavy rain. The chance was chosen on validation data |
| Humidity | heat index 39.4 °C or more, humidity 15% or less | heat index 41 °C or more | | [US National Weather Service](https://www.weather.gov/ama/heatindex): "danger" starts at 103 °F (39.4 °C) |
| UV index | 6 or more | 8 or more | 11 or more | [WHO](https://www.who.int/news-room/questions-and-answers/item/radiation-the-ultraviolet-(uv)-index): protection from 3, extra protection from 8 |
| Wind | 40 km/h or more | 60 km/h or more | | [Beaufort scale](https://www.weather.gov/mfl/beaufort): strong breeze, near gale |

Two starting values were changed, based on two years of data for Karachi:

- **Rain:** a chance of 70% found 5 of 72 rainy days in the validation period, with no false alarm. 50%
  found 21, with 2 false alarms.
- **Humidity:** 80% humidity together with 32 °C never happened. The heat index measures the same danger, and
  reached 39.4 °C on 112 days.

An alert is new when no active alert has the same hazard at an overlapping time, or when it has become more
serious. The same alert is not sent again. Each alert has one message for the general public, for sensitive
groups, and for outdoor workers.

### How well the rules would have worked

Days in the validation period (27 June to 24 December 2026), comparing forecasts with observed values:

| Rule | Found | Missed | False alarms |
|---|---|---|---|
| AQI above 100 | 52 | 8 | 14 |
| AQI above 150 | 1 | 8 | 0 |
| Heat index 39.4 °C or more | 8 | 13 | 7 |
| Heat index 41 °C or more | 2 | 8 | 2 |
| Humidity 15% or less | 0 | 6 | 0 |
| UV index 6 or more | 84 | 23 | 9 |
| UV index 8 or more | 3 | 22 | 2 |
| Rain chance 50% or more | 21 | 51 | 2 |

Advisories for AQI and UV work well. **Warnings are often missed.** The models are trained to be right on
average, so they predict extreme values too low. Temperatures of 38 °C or more did not occur in this period,
and wind never reached 40 km/h in the two years.

## Weather Report Agent

Writes one report a day after 06:00 local time, and one after every new alert. It has a headline, a summary,
the outlook for the next 24 hours, and advice.

## LLM calls

Both writing agents use the same steps:

1. `openai/gpt-oss-120b` on Groq, tried twice.
2. `openai/gpt-oss-20b`.
3. A fixed template that always works.

The LLM gets only the facts, already rounded, and the approved advice. An answer is rejected if a section is
empty, if an alert is missing, or if it contains any number or time that is not in the facts. During an
alert, the report must also say which advice is for sensitive groups and which for outdoor workers. Every call is
logged with its prompt, answer, latency and status. Failed calls also go to the failure log.

These checks cannot catch every mistake. An answer can use a correct number for the wrong thing. In an early
test the LLM wrote that tomorrow's low had "already" been recorded, because the facts gave the time without
the day. Now every time in the facts has its day.

## Drift Agent

**Data drift.** The last 7 days of 17 inputs are compared with training data from the same time of year, using
PSI and a KS test. Time features are left out.

The usual threshold of 0.25 does not work here. A single week of weather is never like a whole season: in the
validation period 13 of 17 inputs were above 0.25 in a typical week. So each input has its own limit: the
99th percentile of the PSI of ordinary weeks in the training data, and at least 0.25. With these limits, 28%
of validation days had at least one drifting input, and 6% had three or more. Only three or more ask for
training.

**Model drift.** The mean error of the last 72 hours of forecasts is compared with the error on validation
data. The threshold is the highest of 1.5 times the usual error, the 99th percentile of the 72-hour error on
validation data, and a minimum for metrics that are usually near zero. With 1.5 times the usual error alone,
each metric would have been in drift for 7% to 29% of the validation period.

**Actions.** New drift is logged and sent to the team's webhook, if one is set. Three drifting inputs, or one
drifting metric, start the training workflow, at most once in 24 hours.

## What is stored

| Feature group | Contents |
|---|---|
| `forecast_ledger` | Every forecast with its baseline, model and version, and the saved state |
| `agent_decisions` | Every decision with its reason |
| `agent_calls` | Prompt, answer, latency and status of every LLM call |
| `failures` | Every failure and the fallback that was used |
| `alerts` | Every alert, with a message per audience |
| `reports` | Every weather report |
| `drift_log` | All checks once a day, and every run in which something was found |

All rows of a run are sent at the end, and then merged into two tables at a time. Each merge is a job on the
Hopsworks server of about 100 seconds. With seven jobs at once, the free tier ran out of room and all of them
waited forever. A normal hour writes only `forecast_ledger` and `agent_decisions`, and takes 2 to 3 minutes.
