#!/usr/bin/env bash
# =============================================================================
# bielik_visual — start / stop / restart / status / logs WebApp (port 5009)
#
# Skrypt deleguje do start.sh i stop.sh, aby zawsze istniał jeden plik PID
# i jedna instancja procesu na porcie 5009.
#
# Użycie: ./start_webapp.sh {start|stop|restart|status|logs}
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/.env"
    set +a
fi

PID_FILE="$SCRIPT_DIR/bielik_visual_web.pid"
LOG_FILE="$SCRIPT_DIR/logs/bielik_visual.log"
HOST="${BIELIK_VISUAL_WEB_HOST:-0.0.0.0}"
PORT="${BIELIK_VISUAL_WEB_PORT:-5009}"

mkdir -p "$SCRIPT_DIR/logs"

is_running() {
    [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null
}

case "${1:-}" in
    start)
        if is_running; then
            echo "bielik_visual WebApp już działa (PID $(cat "$PID_FILE"), port $PORT)."
            exit 1
        fi
        "$SCRIPT_DIR/start.sh"
        ;;
    stop)
        "$SCRIPT_DIR/stop.sh"
        ;;
    restart)
        "$SCRIPT_DIR/stop.sh"
        sleep 1
        "$SCRIPT_DIR/start.sh"
        ;;
    status)
        if is_running; then
            echo "bielik_visual WebApp: RUNNING (PID $(cat "$PID_FILE"), http://$HOST:$PORT)"
        else
            if [[ -f "$PID_FILE" ]]; then
                echo "bielik_visual WebApp: STOPPED (nieaktualny plik PID — usuwam)"
                rm -f "$PID_FILE"
            else
                echo "bielik_visual WebApp: STOPPED"
            fi
            exit 1
        fi
        ;;
    logs)
        if [[ -f "$LOG_FILE" ]]; then
            tail -n 60 -f "$LOG_FILE"
        else
            echo "Brak pliku logów: $LOG_FILE"
            exit 1
        fi
        ;;
    *)
        echo "Użycie: $0 {start|stop|restart|status|logs}"
        exit 1
        ;;
esac
