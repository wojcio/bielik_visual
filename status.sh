#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$DIR/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$DIR/.env"
  set +a
fi

PID_FILE="$DIR/bielik_visual_web.pid"
HOST="${BIELIK_VISUAL_WEB_HOST:-0.0.0.0}"
PORT="${BIELIK_VISUAL_WEB_PORT:-5009}"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "bielik_visual WebApp: RUNNING (PID $(cat "$PID_FILE"), http://$HOST:$PORT)"
else
  echo "bielik_visual WebApp: STOPPED"
  exit 1
fi
