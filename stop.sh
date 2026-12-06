#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/bielik_visual_web.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    sleep 1
    kill -9 "$PID" 2>/dev/null || true
    echo "Zatrzymano bielik_visual WebApp (PID $PID)."
  else
    echo "Proces PID $PID nie działa."
  fi
  rm -f "$PID_FILE"
else
  echo "Brak pliku PID — bielik_visual WebApp nie jest uruchomiony."
fi
