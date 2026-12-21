#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
source .venv/bin/activate
python -m pip install -r requirements.txt
export SSL_CERT_FILE="$(python -m certifi)"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
export AIRSENSE_ARTIFACTS="$PWD/data/hyderabad/pollutant_artifacts"
if [ "${1:-}" = "--prepare" ]; then
  python -u -m airsense.bootstrap || echo 'Archive setup incomplete. Website will still open; historical model screens will report unavailable data.'
fi
PORT=$(python - <<'PY'
import socket
for port in range(8003,8020):
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',port))
        except OSError:continue
        print(port);break
else:raise SystemExit('No free port from 8003 to 8019')
PY
)
echo "AirSense AI website: http://127.0.0.1:$PORT"
if [ -f .env ]; then
  exec python -m uvicorn airsense.api:app --host 127.0.0.1 --port "$PORT" --env-file .env
else
  exec python -m uvicorn airsense.api:app --host 127.0.0.1 --port "$PORT"
fi
