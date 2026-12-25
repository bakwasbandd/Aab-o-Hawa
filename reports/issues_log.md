# Issues log

Each real problem, its cause, and the fix.

| Date | Problem | Cause | Fix |
|---|---|---|---|
| 2026-12-25 | No UV values from the Open-Meteo archive endpoint | That endpoint does not provide `uv_index` | Use the Historical Forecast endpoint, which returned complete UV for samples 12, 24 and 36 months back |
| 2026-12-25 | No precipitation probability for the sample 36 months back | The Historical Forecast endpoint returns nulls for that date; the 24-month sample is complete | Not used. The rain target uses the precipitation amount, so it is not affected |
| 2026-12-25 | AQICN answered `status: ok` with Shanghai data for a Karachi request | The public demo token always returns the same station | The smoke test checks the station's distance from the city and the age of the reading |
| 2026-12-25 | The AQICN page for Karachi US Consulate (`@11790`) shows its last update as 4 March 2025 | Station no longer reporting | Use the University of Karachi station (`@-401143`), 13 km from the city centre. It reports PM2.5 and PM10 only |
| 2026-12-25 | AQICN's lookup by coordinates returned a station in Ahmedabad, India, 589 km away | The lookup did not return the nearer University of Karachi station, which appears only in the map search | Set the station ID explicitly and keep the distance check |
| 2026-12-25 | AQICN returns HTTP 200 for an invalid key | Errors are reported only in the response body | Check the `status` field as well as the HTTP code |
| 2026-12-25 | The Llama models commonly used on Groq have passed their shutdown date | `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` are listed as shut down on 2026-08-16 | Configure `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` as fallback |
| 2026-12-25 | The installed Python 3.15 cannot run the planned stack | Hopsworks 5.3.1 needs Python below 3.15, and SHAP 0.54.1 needs 3.12 or later | Use Python 3.12 everywhere |
| 2026-12-25 | OpenWeather air-pollution history returned HTTP 502 and 504 after 30 to 40 seconds for dates 30, 90, 180 and 365 days back. Live data and the last 3 days worked | Server-side gateway errors; reason unknown | Open: retry later. Open-Meteo air quality covers the same period, so the backfill does not depend on it |
| 2026-12-25 | The Hopsworks client 5.3.1 warned that it may not work with the server | The server runs version 5.2.5 | Pin `hopsworks==5.2.5` |
| 2026-12-25 | Delta tables cannot be written from Windows | The library the client needs (`hops-deltalake`) is only published for Linux and Apple silicon | Store tables in the Hudi format, which is written by a job on the Hopsworks server |
| 2026-12-25 | A later run could overwrite live-only readings (AQICN, OpenWeather weather) with nulls | Those sources return only the current value, but each run rewrites 48 hours | Read the stored rows first and keep their values where the new ones are missing |
| 2026-12-25 | The first run that wrote to Hopsworks ended with an error after 65 minutes | The computer could not resolve the Hopsworks address while waiting for the write jobs. Both jobs had finished on the server in under 2 minutes | No data was lost, and running again is safe. Hourly runs will move to GitHub Actions |
| 2026-12-25 | The first 24-month backfill reported 17,544 hours as written, but only about half were readable in Hopsworks | To wait for a write job, the code picked the run with the highest ID. Hopsworks IDs are not in time order, so it often waited for an old, finished run. Batches then overlapped, and later jobs were refused because one was still running | Start each write job explicitly, wait for exactly that run, and read the hours back. The run now fails if any are missing |
| 2026-12-25 | One write job on each table failed with `ArrayIndexOutOfBoundsException` | The error came from Hudi on the Hopsworks server, while it updated its metadata table during the overlapping writes above. The exact cause is unknown | Sent rows stay queued on the server, so starting the job again stored them. It has to be watched for in the hourly runs |
