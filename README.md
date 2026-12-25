# Aab-o-Hawa

Aab-o-Hawa (آب و ہوا, "water and air") forecasts six weather and air-quality metrics for
Karachi over the next 24 hours: AQI, temperature, precipitation, humidity, UV index and wind.

Status: the hourly feature pipeline, the historical backfill, the data analysis and the training
pipeline are done. The agents and dashboard are not built yet.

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

## Automation

`.github/workflows/hourly.yml` runs the feature pipeline at 17 minutes past every hour. It can
also be started from the repository's **Actions** tab. It needs these repository secrets, under
**Settings > Secrets and variables > Actions**:

`OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`

Scheduled runs can be late or skipped. Each run rewrites the last 48 hours, so the next one
fills the gap, except for the readings that are only available live (AQICN and OpenWeather
weather).

GitHub turns off schedules in a public repository after 60 days without activity. To turn this
one back on, open **Actions**, choose **Hourly**, and enable the workflow.

## Tests

```powershell
pytest
ruff check .
```

## Layout

| Path | Contents |
|---|---|
| `config/config.yaml` | City, data sources, model names |
| `src/aabohawa/` | Shared package |
| `pipelines/` | Runnable scripts |
| `.github/workflows/` | Scheduled runs |
| `notebooks/` | Data analysis |
| `tests/` | Tests, with external APIs mocked |
| `reports/` | Data availability, feature pipeline, training, model comparison, issues log |

## Data sources

[Open-Meteo](https://open-meteo.com/) (CC BY 4.0), [OpenWeather](https://openweathermap.org/)
and the [World Air Quality Index Project](https://aqicn.org/).
