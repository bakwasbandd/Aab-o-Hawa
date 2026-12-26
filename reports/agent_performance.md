# Agent performance

Written by `pipelines/measure_agents.py` on 2026-12-26 13:13 UTC, from the logs in Hopsworks.

## Runs

**Preliminary.** The logs cover 2.6 hours. That is too short to judge the live system. Run `pipelines/measure_agents.py` again after at least 3 days.

- 4 agent runs from 2026-12-26 08:16 to 2026-12-26 10:51 UTC.
- Longest time between two runs: 1.3 hours.
- 768 forecasts in the Forecast Ledger. 16 (2.1%) came from the baseline, because an input was missing.

## Live forecast errors

Mean absolute error of the forecasts of the last 72 hours whose hour has passed, in stored units. For wind direction it is the angle.

| Metric | Hours | Forecast | Same as yesterday |
|---|---|---|---|
| aqi | 2 | 8.01 | 2 |
| temperature | 2 | 1.64 | 1.55 |
| precipitation | 2 | 1.98e-14 | 0 |
| rain_probability | 2 | 0.00104 | 0 |
| humidity | 2 | 15.2 | 16 |
| uv_index | 2 | 0.28 | 0.275 |
| wind_speed | 2 | 0.556 | 0.47 |
| wind_direction | 2 | 92.6 | 33.5 |

## Alert quality

A day counts as found when both the forecast and the observed values met the rule at some hour of that local day.

### On past data

The models in use, on their validation period: 2026-06-29 11:00 to 2026-12-26 10:00 UTC. No model was trained on these days.

| Rule | Severity | Found | Missed | False alarms | Share found | Alarms that were right |
|---|---|---|---|---|---|---|
| aqi above 100 | advisory | 52 | 8 | 14 | 87% | 79% |
| aqi above 150 | warning | 1 | 8 | 0 | 11% | 100% |
| aqi above 200 | severe | 0 | 0 | 0 | never happened | never given |
| temperature at least 38 | advisory | 0 | 0 | 0 | never happened | never given |
| temperature at least 42 | warning | 0 | 0 | 0 | never happened | never given |
| temperature at most 10 | advisory | 0 | 0 | 0 | never happened | never given |
| rain probability at least 50 | advisory | 21 | 50 | 2 | 30% | 91% |
| precipitation at least 7.6 | warning | 0 | 0 | 0 | never happened | never given |
| heat index at least 39.4 | advisory | 8 | 13 | 8 | 38% | 50% |
| heat index at least 41 | warning | 2 | 8 | 1 | 20% | 67% |
| humidity at most 15 | advisory | 0 | 6 | 0 | 0% | never given |
| uv index at least 6 | advisory | 84 | 22 | 9 | 79% | 90% |
| uv index at least 8 | warning | 3 | 22 | 2 | 12% | 60% |
| uv index at least 11 | severe | 0 | 0 | 0 | never happened | never given |
| wind kmh at least 40 | advisory | 0 | 0 | 0 | never happened | never given |
| wind kmh at least 60 | warning | 0 | 0 | 0 | never happened | never given |

### Live

1 alert(s) given, 0 of them written by the template.

| Alert | From (UTC) | To (UTC) | Forecast peak |
|---|---|---|---|
| poor air, advisory | 2026-12-26 10:00 | 2026-12-27 03:00 | 111 AQI |

2 forecast hours have passed so far, with 0 complete day(s).
Alerts can only be judged by complete days.

## LLM calls

- 3 calls: 2 accepted, 1 rejected by our checks, 0 failed to answer.
- Time to answer: median 2.1 s, longest 2.3 s.
- 1 report(s) written, 0 by the template.

| Time (UTC) | Agent | Model | What went wrong |
|---|---|---|---|
| 2026-12-26 08:16 | weather_report_agent | openai/gpt-oss-120b | invalid: InvalidAnswer: summary has numbers that were not supplied: ['50'] |

### Other failures

None. One simulated outage is marked as a test and left out.

## Drift detection

### Live

- 1 full check(s) stored, 0 drift event(s).
- Closest to its limit: wind_u (data drift), at 57% of it.
- Model drift has not been checked yet. It needs 24 hours of finished forecasts.

### How often data drift would have been reported

Checked for each of 173 days of the validation period, with 17 inputs:

- With our limits, 28% of days had at least one drifting input, and 6% had 3 or more, which asks for training.
- With the usual limit of 0.25, a typical day would have had 12 drifting inputs.

### Test with injected changes

**This is a test, not real drift.** One input of the last 7 real days was changed on purpose, and nothing was stored.

| Change | PSI | Limit | Found |
|---|---|---|---|
| Temperature 3 °C higher | 0.55 | 2.44 | no |
| Temperature 8 °C higher | 3.26 | 2.44 | yes |
| Humidity 20 points higher | 1.59 | 3.02 | no |
| PM2.5 doubled | 2.76 | 2.98 | no |
| PM2.5 stuck at one value | 6.05 | 2.98 | yes |
| Pressure in the wrong unit (kPa) | 5.91 | 4.99 | yes |
| Wind speed in km/h instead of m/s | 4.74 | 2.06 | yes |

For model drift, the test raised the error of 72 hours step by step until it was reported:

| Metric | Usual error | Reported from |
|---|---|---|
| aqi | 7.9 | 3.2 times |
| temperature | 0.664 | 2.7 times |
| precipitation | 0.0231 | 8.7 times |
| rain_probability | 0.145 | 3.1 times |
| humidity | 6.47 | 3.0 times |
| uv_index | 0.187 | 2.9 times |
| wind_speed | 0.579 | 2.1 times |
| wind_direction | 20.9 | 3.1 times |
