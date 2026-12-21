# AirSense AI v4 — Hyderabad only

Sense the Air. Predict the Future. Protect Lives.

This version upgrades the v3 portal without importing any Beijing observations, models or datasets. The primary research pipeline uses **Hyderabad reported hourly AQI** from OpenCity's CPCB archive (2017–2023, 14 listed stations). Regional live guidance from Open-Meteo/CAMS is a separate product; it is not measured AQI or a hyperlocal forecast. No observations or model weights are bundled. The build environment could not reach the remote CSV server, so full real-data download/training has not been verified.

## Mac quick start

Extract to `~/Downloads/airsense-ai-v4` and run:

```bash
cd ~/Downloads/airsense-ai-v4
bash run.command
```

The script chooses the first free port 8003–8019, prints the URL and starts the website. No training is required to see the cinematic landing page. It installs the lightweight dependencies (no XGBoost or OpenMP required for the historical AQI pipeline). Keep the server running. To stop, press Control+C.

## Automatically prepare and train Hyderabad data

In a separate terminal while the portal is running:

```bash
cd ~/Downloads/airsense-ai-v4
source .venv/bin/activate
export SSL_CERT_FILE="$(python -m certifi)"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
python -u -m airsense.bootstrap
```

Or perform setup and start together with `bash run.command --prepare`. The default bootstrap reuses a validated Hyderabad normalized archive from this folder or `~/Downloads/airsense-ai-v3/data/hyderabad/hourly_aqi.csv`; otherwise it reuses known station raw files, or downloads public station CSV resources directly. It does not request a file upload or search for other cities. It tries the original published URL and alternate public CKAN endpoints; it does not disable TLS verification or bypass authentication. If all providers fail, it reports the issue and does not substitute fabricated data. Partial station coverage is explicitly recorded in `data/hyderabad/download_status.json`. `sources.json` lists successfully obtained raw sources. Reused normalized files rely on their existing provenance. `--refresh` rebuilds from station resources; it can still reuse valid raw cached files. Training is skipped only when the data fingerprint and model configuration match a prior completed run. To force a different training sample size, use `--max-train 10000` (demo) or a higher value (research).

## Source and methodology

OpenCity Hyderabad Hourly Air Quality Reports: https://data.opencity.in/dataset/hyderabad-hourly-air-quality-reports — published station resources attributed to CPCB, OpenCity and Vivek Mathew. Source URL manifest is `airsense/hyd_sources.py`. The archive is reported AQI, not pollutant concentration. Missing and conflicting rows are excluded. Dates are converted from IST to UTC, lags use station-specific hourly grids, and train/validation/calibration/test are separated chronologically with horizon purging. The primary local model uses persistence and Random Forest with validation-error-derived fixed weights, and split calibration intervals. No claim of dynamic adaptation or future current station AQI from old records alone. The analysis page reports descriptive station, hourly and monthly historical statistics; coverage is within each station's observed first/last dates, not the full 2017–2023 window. Historical comparisons are not current clean-air rankings.

The portal provides regional forecasts for selected Hyderabad localities, maps, trip comparisons, local threshold alarms, outdoor planner, historical replay, research results, and a rotatable conceptual 3D city. It retains optional v2 ML/virtual-sensor/scenario research tools at `/dashboard/` but their artifacts are isolated in `data/hyderabad/pollutant_artifacts`. They are untrained and require compatible verified Hyderabad pollutant concentration observations, not the AQI archive. The optional research tools are not needed for the main website. No foreign-city data is supplied or downloaded by the primary workflow. Optional generic library functions and tests are retained for compatibility. Do not import a different city's data into these tools.

## API access

Open-Meteo/CAMS and weather: no key for eligible noncommercial use, network required. OpenAQ physical observations and ORS walking/cycling routes require provider keys; driving may use public OSRM subject to availability. Copy `.env.example` to `.env` if needed. Never commit keys. Current forecasts are coarse regional model estimates (~45 km), not street-level comparisons. Alarms work while portal is open; not medical emergency monitoring or guaranteed background push. 3D globe and city are illustrative scenes. No diagnosis, medical safety or guaranteed lower-exposure route claims. Leaflet maps and tiles require internet.

## Tests

```bash
source .venv/bin/activate
python -m pytest tests/test_hyderabad.py tests/test_bootstrap.py -v
```

Tests use synthetic fixtures only to validate code, never presented as real observations. Optional legacy advanced tests may need `requirements-advanced.txt`, which is not required for core portal. Browser rendering and actual provider connectivity need verification on the user's laptop.
