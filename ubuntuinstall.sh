#!/usr/bin/env bash
# =============================================================================
# bielik_visual — Instalator: Ubuntu / Debian
# =============================================================================

set -uo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

AUTO_START=true
CONFIGURE_FIREWALL=true
PORT="${PORT:-5009}"
PORTS="${PORTS:-$PORT}"
HOST="${HOST:-0.0.0.0}"
REPO_URL="${REPO_URL:-https://github.com/wojcio/bielik_visual.git}"
BRANCH="${BRANCH:-main}"
TARGET_DIR="${TARGET_DIR:-bielik_visual}"
DEPLOY_KEY_FILE="${DEPLOY_KEY_FILE:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-start|-s|--setup-only) AUTO_START=false; shift ;;
        --port|-p) PORT="$2"; PORTS="$2"; shift 2 ;;
        --ports) PORTS="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --no-firewall|--skip-firewall) CONFIGURE_FIREWALL=false; shift ;;
        --repo) REPO_URL="$2"; shift 2 ;;
        --branch) BRANCH="$2"; shift 2 ;;
        --deploy-key|-k) DEPLOY_KEY_FILE="$2"; shift 2 ;;
        --help|-h)
            echo "Użycie: $0 [--no-start] [--port 5009] [--host 0.0.0.0] [--no-firewall] [--repo URL] [--branch main] [--deploy-key PATH]"
            exit 0
            ;;
        *) echo -e "${YELLOW}Nieznany argument: $1${NC}"; shift ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f /etc/os-release ]; then
    # shellcheck source=/dev/null
    . /etc/os-release
    if [[ "${ID:-}" =~ ^(rhel|centos|fedora|rocky|almalinux|ol)$ ]] || [[ "${ID_LIKE:-}" =~ (rhel|fedora|centos) ]]; then
        if [ -f "$SCRIPT_DIR/redhatinstall.sh" ]; then
            exec "$SCRIPT_DIR/redhatinstall.sh" "$@"
        fi
    fi
fi

if ! command -v apt-get >/dev/null 2>&1; then
    echo -e "${RED}[BŁĄD] Brak apt-get — ten skrypt jest dla Ubuntu/Debian.${NC}" >&2
    exit 1
fi

SUDO=""
if [ "$EUID" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then SUDO="sudo"; else
        echo -e "${RED}[BŁĄD] Wymagane uprawnienia root lub sudo.${NC}" >&2; exit 1
    fi
fi

echo -e "${BLUE}${BOLD}=== Instalator bielik_visual (Ubuntu / Debian, port $PORT) ===${NC}"

$SUDO apt-get update -y
$SUDO apt-get install -y git python3 python3-pip python3-venv sqlite3 curl

if [ -f "$SCRIPT_DIR/webapp/app.py" ]; then
    APP_DIR="$SCRIPT_DIR"
elif [ -n "$REPO_URL" ]; then
    if [ ! -d "$TARGET_DIR/.git" ]; then
        REPO_NAME="$(basename "${REPO_URL%.git}")"
        ACTIVE_KEY=""
        for cand in "$DEPLOY_KEY_FILE" "${HOME}/.ssh/deploy_keys/${REPO_NAME}" "${SCRIPT_DIR}/deploy_key" "${SCRIPT_DIR}/klucz.ssh"; do
            if [ -n "$cand" ] && [ -f "$cand" ]; then
                chmod 600 "$cand" 2>/dev/null || true
                ACTIVE_KEY="$cand"
                break
            fi
        done
        if [ -n "$ACTIVE_KEY" ]; then
            GIT_SSH_COMMAND="ssh -i '${ACTIVE_KEY}' -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
                git -c "url.git@github.com:.insteadOf=https://github.com/" clone -b "$BRANCH" "$REPO_URL" "$TARGET_DIR"
        else
            git clone -b "$BRANCH" "$REPO_URL" "$TARGET_DIR"
        fi
    fi
    APP_DIR="$(cd "$TARGET_DIR" && pwd)"
else
    APP_DIR="$SCRIPT_DIR"
fi
cd "$APP_DIR"

if [ ! -d "$APP_DIR/.venv" ]; then
    python3 -m venv "$APP_DIR/.venv"
fi
"$APP_DIR/.venv/bin/python3" -m pip install --upgrade pip --quiet || true
"$APP_DIR/.venv/bin/python3" -m pip install -r "$APP_DIR/requirements.txt"

mkdir -p "$APP_DIR/data" "$APP_DIR/logs" "$APP_DIR/dataset"
PYTHONPATH="$APP_DIR" "$APP_DIR/.venv/bin/python3" -c "from webapp import db; db.init_db()" || true
chmod +x "$APP_DIR"/*.sh 2>/dev/null || true

if [ "$CONFIGURE_FIREWALL" = true ]; then
    IFS=',' read -ra PORT_LIST <<< "$PORTS"
    if command -v ufw >/dev/null 2>&1 && $SUDO ufw status 2>/dev/null | grep -qi "Status: active"; then
        for p in "${PORT_LIST[@]}"; do
            $SUDO ufw allow "${p}/tcp" >/dev/null 2>&1 || true
        done
        echo -e "${GREEN}✔ Otwarto porty w UFW: $PORTS${NC}"
    fi
fi

if [ "$AUTO_START" = true ]; then
    BIELIK_VISUAL_WEB_HOST="$HOST" BIELIK_VISUAL_WEB_PORT="$PORT" "$APP_DIR/start.sh"
else
    echo -e "${GREEN}✔ Instalacja zakończona (--no-start). Start: ./start.sh${NC}"
fi
