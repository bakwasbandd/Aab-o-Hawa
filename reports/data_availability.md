# Data availability

Written by `pipelines/smoke_test.py` on 2026-12-25 16:48 UTC for Karachi (24.86, 67.01).

## Open-Meteo live: OK

- weather, last 2 days to tomorrow: complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover, uv_index
- air quality, last 2 days to tomorrow: complete: pm2_5, pm10, ozone, nitrogen_dioxide, sulphur_dioxide, carbon_monoxide, uv_index, us_aqi

## Open-Meteo weather history (historical forecast): OK

- 12 months ago (3 days from 2025-12-25): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover, uv_index
- 24 months ago (3 days from 2024-12-25): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover, uv_index
- 36 months ago (3 days from 2023-12-26): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover, uv_index

## Open-Meteo weather history (archive, for comparison) (optional): OK

- 12 months ago (3 days from 2025-12-25): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover; NOT AVAILABLE: uv_index
- 24 months ago (3 days from 2024-12-25): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover; NOT AVAILABLE: uv_index
- 36 months ago (3 days from 2023-12-26): complete: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m, wind_direction_10m, pressure_msl, cloud_cover; NOT AVAILABLE: uv_index

## Open-Meteo air quality history: OK

- 12 months ago (3 days from 2025-12-25): complete: pm2_5, pm10, ozone, nitrogen_dioxide, sulphur_dioxide, carbon_monoxide, uv_index, us_aqi
- 24 months ago (3 days from 2024-12-25): complete: pm2_5, pm10, ozone, nitrogen_dioxide, sulphur_dioxide, carbon_monoxide, uv_index, us_aqi
- 36 months ago (3 days from 2023-12-26): complete: pm2_5, pm10, ozone, nitrogen_dioxide, sulphur_dioxide, carbon_monoxide, uv_index, us_aqi

## OpenWeather current weather: OK

- observed at 2026-12-25 16:48 UTC
- main: temp, feels_like, temp_min, temp_max, pressure, humidity, sea_level, grnd_level
- wind: speed, deg
- rain field present: False (only sent when it is raining)
- uv present: False

## OpenWeather air pollution live: OK

- live pollutants (µg/m³): co, no, no2, o3, so2, pm2_5, pm10, nh3

## OpenWeather air pollution history: FAIL

- ReadTimeout: HTTPSConnectionPool(host='api.openweathermap.org', port=443): Read timed out. (read timeout=20)

## OpenWeather One Call 3.0 (separate subscription) (optional): FAIL

- HTTP 401: {"cod":401, "message": "Please note that using One Call 3.0 requires a separate subscription to the One Call by Call plan. Learn more here https://openweathermap.org/price. If you have a valid subscri

## AQICN station: OK

- station: University of Karachi, Institute of Space Science and Technology (id -401143), 13 km from the city
- reading: AQI 160, 0.2 hours old
- fields (sub-indices for pollutants): pm1, pm10, pm25

## Hopsworks: OK

- signed in to eu-west.cloud.hopsworks.ai; the project exists

## Groq: OK

- configured models available: openai/gpt-oss-120b, openai/gpt-oss-20b
