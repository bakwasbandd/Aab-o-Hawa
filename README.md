# Aab-o-Hawa

**Live dashboard: [aabohawa.streamlit.app](https://aabohawa.streamlit.app/)**

Aab-o-Hawa (آب و ہوا, "water and air") forecasts six weather and air-quality metrics for
Karachi over the next 24 hours: AQI, temperature, precipitation, humidity, UV index and wind.

Status: the data pipelines, the data analysis, the models, the agents, the scheduled workflows and the
dashboard are done. The final report is not written yet.

## Setup

Python 3.12 is required. On Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env`. It is ignored by Git.

## Check the APIs

```powershell
python pipelines/smoke_test.py --output reports/data_availability.md
```

This calls each service and reports which variables exist and for which dates. A missing key
is reported as `SKIP`, and the command exits with status 1 until every required check passes.
The latest results are in [reports/data_availability.md](reports/data_availability.md).

## Run the feature pipeline

```powershell
python pipelines/feature_pipeline.py --dry-run
python pipelines/feature_pipeline.py
```

The first command fetches and builds everything without storing it. The second also writes to
Hopsworks. See [reports/feature_pipeline.md](reports/feature_pipeline.md) for how it works.

## Load past dates

```powershell
python pipelines/backfill.py --dry-run
python pipelines/backfill.py --start 2024-12-24 --end 2026-12-24
```

Without dates it loads the last 24 months. Batches that are already stored are skipped, so if it
stops, run the same command again. The **Backfill** workflow does the same from the **Actions**
tab, and is safer than a local run because it never overlaps with the hourly run.

## Explore the data

[notebooks/eda.ipynb](notebooks/eda.ipynb) analyses two years of data for every metric, with
findings for modelling. GitHub shows it with its charts. To run it again:

```powershell
jupyter execute --inplace notebooks/eda.ipynb
```

It keeps a local copy of the tables in `data/`, which Git ignores. Delete that folder to fetch the
newest rows from Hopsworks.

## Train the models

```powershell
python pipelines/train.py --dry-run
python pipelines/train.py --report reports/model_comparison.md
```

This trains SARIMAX, Ridge, Random Forest and an LSTM, and compares them with the "same as yesterday"
baseline on the newest six months. The first command changes nothing in Hopsworks. The second registers
each model that beats the one in use. It takes about 10 minutes.

Scores: [reports/model_comparison.md](reports/model_comparison.md). Method:
[reports/training.md](reports/training.md).

## Run the agents

```powershell
python pipelines/run_agents.py --dry-run
python pipelines/run_agents.py
python pipelines/run_agents.py --no-llm
```

This makes the forecasts, alerts and weather report, and checks for drift. Run the feature pipeline first,
so that the newest hours are there. The first command stores and sends nothing. The last one uses fixed
templates instead of the LLM. See [reports/agents.md](reports/agents.md).

## Open the dashboard

```powershell
streamlit run dashboard/app.py
```

It opens at http://localhost:8501 and only needs the two Hopsworks values in `.env`. See
[reports/dashboard.md](reports/dashboard.md) for what each page shows.

### Put the dashboard online

It runs on [Streamlit Community Cloud](https://share.streamlit.io/), which is free. To deploy your own copy:

1. Sign in with GitHub, choose **Create app**, and select this repository and the branch `main`.
2. Set the main file to `dashboard/app.py`, and choose a name for the address.
3. Under **Advanced settings**, choose Python 3.12, and add these two secrets:

   ```toml
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   ```

4. Deploy. The first start takes a few minutes.

Do not add the other keys. The dashboard does not use them. Every push to `main` updates the live
dashboard.

## Automation

| Workflow | Runs | What it does |
|---|---|---|
| `hourly.yml` | 17 minutes past every hour, or by hand | Feature pipeline, then the agents |
| `training.yml` | Every day at 02:41 UTC, by hand, or when the Drift Agent asks | Trains, compares and registers the models |
| `backfill.yml` | By hand | Loads past dates |
| `ci.yml` | On every push and pull request | Lint and tests. Needs no secrets |

They need these repository secrets, under **Settings > Secrets and variables > Actions**:

| Secret | Needed by |
|---|---|
| `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` | Hourly, Training, Backfill |
| `OPENWEATHER_API_KEY`, `AQICN_TOKEN` | Hourly |
| `GROQ_API_KEY` | Hourly. Without it, alerts and reports use fixed templates |
| `NOTIFY_WEBHOOK_URL` (optional) | Hourly. Discord or Slack webhook for drift messages |

GitHub provides the token that starts the training workflow. No secret is needed for it.

Hourly, Training and Backfill never run at the same time, so their writes cannot overlap. A run that has
to wait stays in line.

**Late runs.** GitHub does not guarantee scheduled runs, and skips many of them. Each run rewrites the last
48 hours, so the next one fills the gap, except for the readings that are only available live (AQICN and
OpenWeather weather).

**Schedules that stop.** GitHub turns off schedules in a public repository after 60 days without activity.
To turn one back on, open **Actions**, choose the workflow, and enable it.

## Tests

```powershell
pytest
ruff check .
ruff format --check .
```

## Layout

| Path | Contents |
|---|---|
| `config/config.yaml` | City, data sources, model names |
| `src/aabohawa/` | Shared package |
| `pipelines/` | Runnable scripts |
| `dashboard/` | The public Streamlit app |
| `.github/workflows/` | Scheduled runs, and checks on every push |
| `notebooks/` | Data analysis |
| `tests/` | Tests, with external APIs mocked |
| `reports/` | Data availability, feature pipeline, training, model comparison, agents, dashboard, issues log |

## Data sources

[Open-Meteo](https://open-meteo.com/) (CC BY 4.0), [OpenWeather](https://openweathermap.org/)
and the [World Air Quality Index Project](https://aqicn.org/).
