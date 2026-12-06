#!/usr/bin/env bash
# =============================================================================
# bielik_visual — Instalator: macOS (na Linuxie przekierowuje do
# ubuntuinstall.sh / redhatinstall.sh)
#
# Wymagania sprzętowe (Apple Silicon + MLX):
#   - Minimalna konfiguracja: 24 GB zunifikowanej pamięci RAM
#   - Zalecana konfiguracja:  32 GB RAM lub więcej (~12 GB wolnego miejsca na dysku)
#
# Co robi:
#   1. Sprawdza wymagania sprzętowe (RAM), Pythona (>= 3.10) i git
#   2. Tworzy środowisko wirtualne .venv
#   3. Instaluje zależności z requirements.txt (Flask, mlx, mlx-lm, numpy)
#   4. Tworzy katalogi robocze (data/, logs/, dataset/, model/) i bazę SQLite
#   5. Wykrywa lokalny model Bielik-11B — jeśli go brak, pobiera go z Hugging Face
#      (speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit) do katalogu model/
#   6. Nadaje uprawnienia wykonywania skryptom *.sh
#
# Opcje:
#   --skip-model-download   Pomija automatyczne pobieranie modelu z Hugging Face
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SKIP_MODEL_DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --skip-model-download) SKIP_MODEL_DOWNLOAD=1 ;;
    esac
done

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

if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/.env"
    set +a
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
echo "  ║  bielik_visual — Instalacja na macOS (port 5009)                    ║"
echo "  ║  Wymagania RAM: min. 24 GB | zalecane: 32 GB+ (Apple Silicon MLX)   ║"
echo "  ╚══════════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# 0. Sprawdzenie pamięci RAM i architektury
log_step "HARDWARE" "Sprawdzanie wymagań sprzętowych (min. 24 GB RAM, zalecane 32 GB RAM)..."
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
    log_warn "Wykryto architekturę $ARCH — silnik mlx-lm wymaga Apple Silicon (arm64)."
else
    log_ok "Architektura: Apple Silicon ($ARCH)"
fi

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$(( MEM_BYTES / 1073741824 ))"
if (( MEM_GB > 0 )); then
    if (( MEM_GB < 24 )); then
        log_warn "Wykryto ${MEM_GB} GB RAM — poniżej minimalnych 24 GB RAM (zalecane 32 GB RAM). Model Bielik-11B 8-bit (~11,5 GB wag) może działać bardzo wolno lub używać pamięci swap."
    elif (( MEM_GB < 32 )); then
        log_ok "Wykryto ${MEM_GB} GB RAM — spełnia minimalną konfigurację (24 GB RAM; zalecana opcja to 32 GB RAM)."
    else
        log_ok "Wykryto ${MEM_GB} GB RAM — spełnia zalecaną konfigurację (32 GB+ RAM)."
    fi
fi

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
mkdir -p "$SCRIPT_DIR/data" "$SCRIPT_DIR/logs" "$SCRIPT_DIR/dataset" "$SCRIPT_DIR/model"
log_ok "Katalogi: data/, logs/, dataset/, model/"

if (cd "$SCRIPT_DIR" && PYTHONPATH="$SCRIPT_DIR" "$VENV_PY" -c "from webapp import db; db.init_db()" >/dev/null 2>&1); then
    log_ok "Baza SQLite webapp/bielik_visual.db zainicjalizowana"
else
    log_warn "Nie udało się zainicjować bazy — WebApp zrobi to przy starcie"
fi

# 5. Detekcja lokalnego modelu Bielik-11B lub pobranie z Hugging Face do katalogu model/
log_step "MODEL" "Wykrywanie lokalnego modelu Bielik-11B-v3.0-Instruct-MLX-8bit..."
HF_MODEL_REPO="${BIELIK_HF_REPO:-speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit}"
LOCAL_MODEL_DIR="$SCRIPT_DIR/model/Bielik-11B-v3.0-Instruct-MLX-8bit"
EXTERNAL_MODEL_DIR="/Volumes/Seagate_Expansion_Drive/LLM/speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit"

has_valid_model_dir() {
    local d="$1"
    [[ -n "$d" && -d "$d" && -f "$d/config.json" ]] || return 1
    compgen -G "$d/*.safetensors" >/dev/null 2>&1
}

FOUND_MODEL_PATH=""
for candidate in \
    "${BIELIK_MODEL_PATH:-}" \
    "$LOCAL_MODEL_DIR" \
    "$SCRIPT_DIR/model" \
    "$EXTERNAL_MODEL_DIR"
do
    if has_valid_model_dir "$candidate"; then
        FOUND_MODEL_PATH="$candidate"
        break
    fi
done

if [[ -n "$FOUND_MODEL_PATH" ]]; then
    log_ok "Wykryto lokalny model: $FOUND_MODEL_PATH"
else
    if [[ "$SKIP_MODEL_DOWNLOAD" == "1" ]]; then
        log_warn "Nie znaleziono lokalnego modelu (pominięto pobieranie przez --skip-model-download)."
        log_info "Model można pobrać później z Hugging Face: https://huggingface.co/$HF_MODEL_REPO"
    else
        log_warn "Nie znaleziono lokalnego modelu Bielik-11B."
        log_info "Pobieranie modelu z Hugging Face ($HF_MODEL_REPO) do katalogu: $LOCAL_MODEL_DIR (~11,1 GB)..."
        mkdir -p "$LOCAL_MODEL_DIR"
        if "$VENV_PY" - "$HF_MODEL_REPO" "$LOCAL_MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
local_dir = sys.argv[2]
print(f"  -> Pobieranie {repo_id} -> {local_dir} ...")
snapshot_download(repo_id=repo_id, local_dir=local_dir)
PY
        then
            if has_valid_model_dir "$LOCAL_MODEL_DIR"; then
                FOUND_MODEL_PATH="$LOCAL_MODEL_DIR"
                log_ok "Pobrano i zainstalowano model w: $FOUND_MODEL_PATH"
            else
                log_fail "Pobieranie zakończone, ale brak plików config.json / *.safetensors w $LOCAL_MODEL_DIR"
                exit 1
            fi
        else
            log_fail "Nie udało się pobrać modelu z Hugging Face ($HF_MODEL_REPO). Sprawdź połączenie sieciowe lub wskaż lokalny katalog przez BIELIK_MODEL_PATH."
            exit 1
        fi
    fi
fi

# Zapisz wykrytą ścieżkę modelu w konfiguracji SQLite (jeśli znaleziona / pobrana)
if [[ -n "$FOUND_MODEL_PATH" ]]; then
    (cd "$SCRIPT_DIR" && PYTHONPATH="$SCRIPT_DIR" "$VENV_PY" - "$FOUND_MODEL_PATH" <<'PY' >/dev/null 2>&1 || true
import sys
from webapp import db
db.init_db()
db.save_config({"model_path": sys.argv[1]})
PY
    )
    log_info "Ścieżka modelu zapisana w konfiguracji aplikacji (/config)."
fi

# 6. Uprawnienia skryptów
chmod +x "$SCRIPT_DIR"/*.sh 2>/dev/null || true

log_ok "Instalacja zakończona!"
echo ""
echo "  Wymagania RAM:      min. 24 GB RAM | zalecane: 32 GB RAM (Apple Silicon)"
echo "  Uruchom aplikację:  ./start.sh"
echo "  Nasłuchiwanie:      http://0.0.0.0:5009 (dostęp z dowolnego IP)"
echo ""
