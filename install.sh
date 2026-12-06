#!/usr/bin/env bash
# =============================================================================
# bielik_visual — Instalator: macOS (na Linuxie przekierowuje do
# ubuntuinstall.sh / redhatinstall.sh)
#
# Co robi:
#   1. Sprawdza Pythona (>= 3.10), pip i git
#   2. Tworzy środowisko wirtualne .venv
#   3. Instaluje zależności z requirements.txt
#   4. Tworzy katalogi robocze (data/, logs/, dataset/) i bazę SQLite
#   5. Nadaje uprawnienia wykonywania skryptom *.sh
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Linux -> przekierowanie do właściwego instalatora
if [[ "$OSTYPE" != "darwin"* ]]; then
    if [ -f /etc/os-release ]; then
        # shellcheck source=/dev/null
        . /etc/os-release
        if [[ "${ID:-}" =~ ^(ubuntu|debian|linuxmint|pop|elementary)$ ]] || [[ "${ID_LIKE:-}" =~ (ubuntu|debian) ]]; then
            if [ -f "$SCRIPT_DIR/ubuntuinstall.sh" ]; then
                echo "Wykryto Debiana/Ubuntu — przekierowuję do ubuntuinstall.sh ..."
                exec "$SCRIPT_DIR/ubuntuinstall.sh" "$@"
            fi
        fi
    fi
    if [ -f "$SCRIPT_DIR/redhatinstall.sh" ]; then
        echo "Wykryto Linuksa — przekierowuję do redhatinstall.sh ..."
        exec "$SCRIPT_DIR/redhatinstall.sh" "$@"
    fi
fi

# Kolory
if [[ -t 1 ]]; then
    BOLD="\033[1m"; RED="\033[1;31m"; GREEN="\033[1;32m"; YELLOW="\033[1;33m"
    BLUE="\033[1;34m"; CYAN="\033[1;36m"; NC="\033[0m"
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; CYAN=""; NC=""
fi

log_ok()   { echo -e "  ${GREEN}✔${NC} $*"; }
log_info() { echo -e "  ${CYAN}ℹ${NC} $*"; }
log_warn() { echo -e "  ${YELLOW}⚠${NC} $*"; }
log_fail() { echo -e "  ${RED}✖${NC} $*" >&2; }
log_step() { local tag="$1"; shift; echo -e "\n${BLUE}[$tag]${NC} $*"; }

echo -e "${CYAN}${BOLD}"
echo "  ╔══════════════════════════════════════════════════════════════════════╗"
echo "  ║  bielik_visual — Instalacja na macOS (port 5009)              ║"
echo "  ╚══════════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# 1. Zależności systemowe
log_step "DEPENDENCIES" "Sprawdzanie wymagań systemowych..."
SYS_PY=""
for cand in python3.12 python3.13 python3.11 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        SYS_PY="$(command -v "$cand")"
        break
    fi
done
if [ -z "$SYS_PY" ]; then
    log_fail "Brak Pythona 3. Zainstaluj: brew install python@3.12"
    exit 1
fi

PY_VERSION="$("$SYS_PY" --version 2>&1 | cut -d' ' -f2)"
PY_OK="$("$SYS_PY" -c 'import sys; print(1 if sys.version_info >= (3, 10) else 0)' 2>/dev/null || echo 0)"
if [ "$PY_OK" != "1" ]; then
    log_fail "Wykryto Pythona $PY_VERSION — wymagany co najmniej 3.10 (zalecane 3.12+)."
    exit 1
fi
log_info "Python: $PY_VERSION ($SYS_PY)"

if ! command -v git >/dev/null 2>&1; then
    log_fail "Brak narzędzia: git (brew install git)"
    exit 1
fi
log_ok "Wymagane narzędzia dostępne"

# 2. Środowisko wirtualne
log_step "VENV" "Środowisko wirtualne Pythona..."
if [ -d "$SCRIPT_DIR/.venv" ]; then
    VENV_DIR="$SCRIPT_DIR/.venv"
elif [ -d "$SCRIPT_DIR/venv" ]; then
    VENV_DIR="$SCRIPT_DIR/venv"
else
    VENV_DIR="$SCRIPT_DIR/.venv"
    "$SYS_PY" -m venv "$VENV_DIR" || { log_fail "Nie udało się utworzyć .venv"; exit 1; }
    log_ok "Utworzono .venv"
fi
VENV_PY="$VENV_DIR/bin/python3"
log_info "Używam środowiska: ${VENV_DIR#$SCRIPT_DIR/}"
"$VENV_PY" -m pip install --upgrade pip --quiet || log_warn "Nie udało się zaktualizować pip"

# 3. Zależności Pythona
log_step "PIP" "Instalowanie zależności z requirements.txt..."
if [ -f "$SCRIPT_DIR/requirements.txt" ]; then
    "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt" || {
        log_fail "Instalacja requirements.txt nieudana"
        exit 1
    }
fi

if "$VENV_PY" -c "import flask" >/dev/null 2>&1; then
    log_ok "Zależności Pythona (Flask) gotowe"
else
    log_fail "Nie udało się zaimportować Flask w .venv"
    exit 1
fi

# 4. Katalogi robocze i baza SQLite
log_step "DATA" "Katalogi robocze i baza SQLite..."
mkdir -p "$SCRIPT_DIR/data" "$SCRIPT_DIR/logs" "$SCRIPT_DIR/dataset"
log_ok "Katalogi: data/, logs/, dataset/"

if (cd "$SCRIPT_DIR" && PYTHONPATH="$SCRIPT_DIR" "$VENV_PY" -c "from webapp import db; db.init_db()" >/dev/null 2>&1); then
    log_ok "Baza SQLite webapp/bielik_visual.db zainicjalizowana"
else
    log_warn "Nie udało się zainicjować bazy — WebApp zrobi to przy starcie"
fi

# 5. Uprawnienia skryptów
chmod +x "$SCRIPT_DIR"/*.sh 2>/dev/null || true

log_ok "Instalacja zakończona!"
echo ""
echo "  Uruchom aplikację:  ./start.sh"
echo "  Nasłuchiwanie:      http://0.0.0.0:5009 (dostęp z dowolnego IP)"
echo ""
