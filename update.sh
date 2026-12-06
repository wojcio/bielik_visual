#!/usr/bin/env bash
# =============================================================================
# bielik_visual — Skrypt aktualizacji kodu (git pull) + zależności i restart
#
# Obsługuje dedykowany klucz GitHub Deploy Key (read-only, 1 klucz = 1 repo):
#   szuka kolejno: --deploy-key / $DEPLOY_KEY_FILE / ~/.ssh/deploy_keys/<repo> /
#                  ./deploy_key / ./klucz.ssh
#   (nie nadpisuje origin HTTPS -> SSH, dzięki czemu lokalny git push działa bez zmian).
#
# Użycie: ./update.sh [--deploy-key /ścieżka/do/klucza]
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PID_FILE="${SCRIPT_DIR}/bielik_visual_web.pid"
DEPLOY_KEY_FILE="${DEPLOY_KEY_FILE:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deploy-key|-k) DEPLOY_KEY_FILE="$2"; shift 2 ;;
        --help|-h)
            echo "Użycie: $0 [--deploy-key /ścieżka/do/klucza]"
            exit 0
            ;;
        *) shift ;;
    esac
done

if [[ -t 1 ]]; then
    BOLD="\033[1m"; RED="\033[1;31m"; GREEN="\033[1;32m"; YELLOW="\033[1;33m"
    BLUE="\033[1;34m"; CYAN="\033[1;36m"; NC="\033[0m"
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; CYAN=""; NC=""
fi

CHECK="${GREEN}✔${NC}"; CROSS="${RED}✖${NC}"; WARN="${YELLOW}⚠${NC}"; INFO="${CYAN}ℹ${NC}"
log_info() { echo -e "  ${INFO}  $*"; }
log_ok()   { echo -e "  ${CHECK}  $*"; }
log_warn() { echo -e "  ${WARN}  $*"; }
log_fail() { echo -e "  ${CROSS}  ${RED}$*${NC}" >&2; }
log_step() { local tag="$1"; shift; echo -e "\n${BLUE}[$tag]${NC} $*"; }

is_service_running() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid="$(cat "$PID_FILE" 2>/dev/null | tr -d '[:space:]')"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

resolve_deploy_key() {
    local repo_name="$1"
    local candidates=()
    [[ -n "$DEPLOY_KEY_FILE" ]] && candidates+=("$DEPLOY_KEY_FILE")
    candidates+=(
        "${HOME}/.ssh/deploy_keys/${repo_name}"
        "${SCRIPT_DIR}/deploy_key"
        "${SCRIPT_DIR}/klucz.ssh"
    )
    for cand in "${candidates[@]}"; do
        if [[ -f "$cand" ]]; then
            chmod 600 "$cand" 2>/dev/null || true
            echo "$cand"
            return 0
        fi
    done
    return 1
}

echo -e "${CYAN}${BOLD}  === bielik_visual — Aktualizacja kodu ===${NC}"

if ! command -v git >/dev/null 2>&1; then
    log_fail "Brak gita — aktualizacja niemożliwa."
    exit 1
fi
if ! git rev-parse --git-dir >/dev/null 2>&1; then
    log_fail "To nie jest repozytorium git."
    exit 1
fi

if [[ -x "${SCRIPT_DIR}/.venv/bin/pip" ]]; then
    PIP_BIN="${SCRIPT_DIR}/.venv/bin/pip"
elif [[ -x "${SCRIPT_DIR}/venv/bin/pip" ]]; then
    PIP_BIN="${SCRIPT_DIR}/venv/bin/pip"
else
    PIP_BIN=""
fi

# Konfiguracja dedykowanego klucza Deploy Key (read-only) jeśli dostępny
ORIGIN_URL="$(git remote get-url origin 2>/dev/null || true)"
REPO_NAME="$(basename "${ORIGIN_URL%.git}")"
[[ -z "$REPO_NAME" ]] && REPO_NAME="bielik_visual"

GIT_NET_OPTS=()
if ACTIVE_KEY="$(resolve_deploy_key "$REPO_NAME")"; then
    export GIT_SSH_COMMAND="ssh -i '${ACTIVE_KEY}' -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
    GIT_NET_OPTS=(-c "url.git@github.com:.insteadOf=https://github.com/")
    log_ok "Używam dedykowanego klucza Deploy Key (read-only): ${ACTIVE_KEY}"
fi

log_step "GIT" "Pobieranie zmian z repozytorium..."
git "${GIT_NET_OPTS[@]}" fetch --prune || { log_fail "Git fetch nieudany"; exit 1; }

BEFORE_SHA="$(git rev-parse HEAD)"
log_info "Gałąź: $(git rev-parse --abbrev-ref HEAD)"
log_info "Komit: $(git log -1 --format='%h %s')"

BEHIND="$(git rev-list --count HEAD..@{upstream} 2>/dev/null || echo '0')"
if [[ "$BEHIND" == "0" ]]; then
    log_ok "Kod już aktualny — nic do pobrania."
else
    log_info "Do pobrania commitów: $BEHIND"
    if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
        log_warn "Masz lokalne zmiany — odkładam je (git stash push -u)."
        git stash push -u >/dev/null 2>&1 || { log_fail "Nie udało się odłożyć lokalnych zmian"; exit 1; }
        log_info "Przywrócisz je przez: git stash pop"
    fi
    log_step "GIT" "Aktualizacja kodu (git pull --ff-only)..."
    git "${GIT_NET_OPTS[@]}" pull --ff-only || { log_fail "Git pull nieudany (konflikty lub rozbieżna historia)."; exit 1; }
    log_ok "Kod zaktualizowany."
fi

AFTER_SHA="$(git rev-parse HEAD)"

log_step "PIP" "Zależności Pythona..."
if [[ "$BEFORE_SHA" != "$AFTER_SHA" ]] && git diff --name-only "$BEFORE_SHA" "$AFTER_SHA" | grep -q "requirements.txt"; then
    if [[ -n "$PIP_BIN" ]]; then
        log_info "requirements.txt się zmienił — aktualizuję pakiety."
        "$PIP_BIN" install -r "${SCRIPT_DIR}/requirements.txt" || log_warn "Sprawdź zależności ręcznie."
    else
        log_warn "Brak .venv — uruchom ./install.sh."
    fi
else
    log_ok "requirements.txt bez zmian — pomijam pip."
fi

log_step "SERVICE" "WebApp..."
if is_service_running; then
    log_info "Usługa pracuje — restartuję (stop -> start)."
    "${SCRIPT_DIR}/stop.sh" || true
    sleep 1
    "${SCRIPT_DIR}/start.sh" || log_fail "Start WebApp nieudany — sprawdź logs/bielik_visual.log"
else
    log_info "Usługa nie pracowała. Start: ./start.sh"
fi

log_ok "Aktualizacja zakończona."
