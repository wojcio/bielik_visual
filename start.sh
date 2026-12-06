#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
mkdir -p logs data

if [[ -f "$DIR/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$DIR/.env"
  set +a
fi

HOST="${BIELIK_VISUAL_WEB_HOST:-0.0.0.0}"
PORT="${BIELIK_VISUAL_WEB_PORT:-5009}"
PID_FILE="$DIR/bielik_visual_web.pid"
LOG_FILE="$DIR/logs/bielik_visual.log"

PYTHON_BIN=""
if [[ -x "$DIR/.venv/bin/python3" ]] && "$DIR/.venv/bin/python3" --version >/dev/null 2>&1; then
  PYTHON_BIN="$DIR/.venv/bin/python3"
elif [[ -x "$DIR/venv/bin/python3" ]] && "$DIR/venv/bin/python3" --version >/dev/null 2>&1; then
  PYTHON_BIN="$DIR/venv/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "bielik_visual WebApp już działa (PID $(cat "$PID_FILE"), port $PORT)."
  exit 0
fi

export HOST="$HOST"
export BIELIK_VISUAL_WEB_HOST="$HOST"
export BIELIK_VISUAL_WEB_PORT="$PORT"
nohup "$PYTHON_BIN" "$DIR/webapp/app.py" >>"$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
sleep 1

if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "bielik_visual WebApp uruchomiony (PID $(cat "$PID_FILE")) na http://$HOST:$PORT"
else
  echo "Błąd uruchomienia bielik_visual WebApp — sprawdź $LOG_FILE"
  exit 1
fi
