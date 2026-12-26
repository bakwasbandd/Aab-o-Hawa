# Dashboard

A Streamlit app in `dashboard/`. It reads Hopsworks and shows the results. It cannot change anything.

| Page | Contents |
|---|---|
| Now | The sky dial with all six metrics for 24 hours, active alerts, and a summary of the report |
| Forecast | Each metric with recent observations, the baseline and the alert limits. Past forecasts next to what was observed, for any dates |
| Alerts and report | Alerts for three audiences, the news-style report, and the Agent Activity panel |
| Data explorer | The data analysis: any metric and dates, daily and yearly patterns, a wind rose, correlations, and the findings |
| Model lab | Every model compared with the baseline, over all training runs. SHAP importance, and the reasons for one forecast |
| System health | Run counts, drift scores and events, failed LLM calls, all failures, and the models in use |

## The sky dial

A clock of 24 hours with noon at the top and midnight at the bottom. The hand can be dragged, clicked, or moved
with the arrow keys. The colour of the sky follows the real height of the sun in Karachi. Rain appears from a
20% chance on. The rings, from the outside:

1. Daylight
2. AQI, in the official category colours
3. Temperature, between the lowest and highest of the 24 hours
4. Humidity
5. Chance of rain
6. UV index
7. Wind. The arrows point where the wind blows to, and are larger when it is stronger

Hours that have already passed are faded.

## How it gets its data

- `tables.py` reads ten tables, four at a time. The first visit after a restart takes about 20 seconds.
- All visitors share one copy, which is read again after 10 minutes. The two-year history is read again after
  6 hours.
- If a table cannot be read, the last good copy stays, the header says so, and it tries again after a minute. The
  copy is kept in memory, so after a restart during an outage there is nothing to show yet, and the page says that.
- The header turns red when the last forecast is more than 3 hours old.

## What visitors cannot do

The app has no key for the LLM and no GitHub token, and it does not load the code of the agents or the
training. A test checks this. Texts from the tables are escaped before they are shown, because an LLM wrote
some of them.

## Design notes

- `dashboard/requirements.txt` is separate from the main list. The app does not need PyTorch, SHAP or LangGraph, so it
  installs faster and uses less memory.
- `shape.py` holds the calculations and has no Streamlit code, so it can be tested on its own.
- A model has the same colour in every chart. The four model colours were checked for colour-blind readers. Alert
  levels also differ in shape and have their name written out.
- The Agent Activity panel shows how long each agent took from the first run after this change on. Earlier runs
  did not record it.

## Deploying it

See "Put the dashboard online" in the [README](../README.md).
