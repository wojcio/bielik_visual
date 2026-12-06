#!/usr/bin/env bash
# =============================================================================
# bielik_visual — migracja datasetu (baza SQLite WebApp + katalog data/)
#
# Paczka ZIP zapisywana w dataset/ (integruje się z panelem port_registry):
#   webapp/bielik_visual.db — spójna migawka online SQLite (backup API)
#   data/**                    — pliki robocze aplikacji
#   dataset_manifest.json      — manifest: data, host źródłowy, statystyki
#
# Użycie:
#   ./move_data.sh create  [opcjonalna_nazwa.zip]
#   ./move_data.sh restore [opcjonalna_ścieżka_do_pliku.zip]
# =============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASET_DIR="$SCRIPT_DIR/dataset"
mkdir -p "$DATASET_DIR"

if [[ -t 1 ]]; then
    BOLD="\033[1m"; RED="\033[1;31m"; GREEN="\033[1;32m"
    YELLOW="\033[1;33m"; CYAN="\033[1;36m"; NC="\033[0m"
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; CYAN=""; NC=""
fi
log_info() { echo -e "  ${CYAN}ℹ${NC}  $*"; }
log_ok()   { echo -e "  ${GREEN}✔${NC}  $*"; }
log_warn() { echo -e "  ${YELLOW}⚠${NC}  $*"; }
log_fail() { echo -e "  ${RED}✖${NC}  ${RED}$*${NC}" >&2; }
log_step() { echo -e "\n${BOLD}${CYAN}[$1]${NC} ${BOLD}$2${NC}"; }

usage() {
    echo -e "${BOLD}Użycie:${NC}"
    echo -e "  ./move_data.sh ${GREEN}create${NC}  [nazwa_pliku.zip]     Tworzy paczkę ZIP (baza + data/) w dataset/"
    echo -e "  ./move_data.sh ${GREEN}restore${NC} [ścieżka_do_pliku.zip]  Odtwarza dataset z paczki (domyślnie najnowsza)"
}

if [[ -x "$SCRIPT_DIR/.venv/bin/python3" ]] && "$SCRIPT_DIR/.venv/bin/python3" --version >/dev/null 2>&1; then
    PY="$SCRIPT_DIR/.venv/bin/python3"
elif [[ -x "$SCRIPT_DIR/venv/bin/python3" ]] && "$SCRIPT_DIR/venv/bin/python3" --version >/dev/null 2>&1; then
    PY="$SCRIPT_DIR/venv/bin/python3"
else
    PY="$(command -v python3 || true)"
fi
if [[ -z "$PY" ]]; then
    log_fail "Brak interpretera python3!"
    exit 1
fi

MODE="${1:-}"
ARG_FILE="${2:-}"

case "$MODE" in
    create)
        TS="$(date +%Y%m%d_%H%M%S)"
        if [[ -n "$ARG_FILE" ]]; then
            if [[ "$ARG_FILE" != */* ]]; then
                ZIP_PATH="$DATASET_DIR/$ARG_FILE"
            else
                ZIP_PATH="$ARG_FILE"
            fi
            [[ "$ZIP_PATH" != *.zip ]] && ZIP_PATH="${ZIP_PATH}.zip"
        else
            ZIP_PATH="$DATASET_DIR/bielik_visual_dataset_${TS}.zip"
        fi

        log_step 1 "Tworzenie migawki bazy SQLite i pakowanie data/"
        log_info "Paczka docelowa: ${BOLD}$ZIP_PATH${NC}"

        "$PY" - "$SCRIPT_DIR" "$ZIP_PATH" "$DATASET_DIR/latest.zip" "bielik_visual" <<'PY'
import json
import os
import platform
import sqlite3
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1]).resolve()
zip_path = Path(sys.argv[2]).resolve()
latest_link = Path(sys.argv[3])
slug = sys.argv[4]
zip_path.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()

JUNK_NAMES = {".DS_Store", "Thumbs.db", ".gitkeep"}


def is_junk(name: str) -> bool:
    return (
        name in JUNK_NAMES
        or name.startswith(("._", ".~", ".smbdelete"))
        or name.endswith((".uploading", ".part", ".tmp", ".log"))
    )


with tempfile.TemporaryDirectory() as tmpdir:
    tmpdir = Path(tmpdir)
    db_src = root / "webapp" / f"{slug}.db"
    db_snap = tmpdir / f"{slug}.db"
    table_counts = {}

    if db_src.exists():
        src_con = sqlite3.connect(str(db_src), timeout=30)
        dst_con = sqlite3.connect(str(db_snap))
        with dst_con:
            src_con.backup(dst_con)
        src_con.close()
        dst_con.execute("PRAGMA journal_mode=DELETE")
        dst_con.commit()
        for (tbl,) in dst_con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall():
            try:
                table_counts[tbl] = dst_con.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
            except sqlite3.Error:
                table_counts[tbl] = -1
        dst_con.close()
        print(f"  ✔ Migawka bazy gotowa: {table_counts}")
    else:
        print(f"  ⚠ Brak pliku webapp/{slug}.db — pakuję tylko katalog data/")

    files_to_pack = []
    if db_snap.exists():
        files_to_pack.append((db_snap, f"webapp/{slug}.db"))

    data_dir = root / "data"
    data_files = 0
    if data_dir.exists():
        for p in sorted(data_dir.rglob("*")):
            if p.is_file() and not is_junk(p.name):
                files_to_pack.append((p, p.relative_to(root).as_posix()))
                data_files += 1

    manifest = {
        "dataset": slug,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source_host": platform.node(),
        "source_root": str(root),
        "db_tables": table_counts,
        "data_files": data_files,
        "files_packed": len(files_to_pack),
    }
    manifest_path = tmpdir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tmp_zip = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(manifest_path, arcname="dataset_manifest.json")
        for full_path, arcname in files_to_pack:
            zf.write(full_path, arcname=arcname)
    os.replace(tmp_zip, zip_path)

    if zip_path.parent == latest_link.parent:
        try:
            if latest_link.is_symlink() or latest_link.exists():
                latest_link.unlink()
            latest_link.symlink_to(zip_path.name)
        except OSError:
            pass

size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f"  ✔ Paczka gotowa w {time.time() - t0:.1f}s: {zip_path} ({size_mb:.2f} MB)")
PY
        ;;

    restore)
        log_step 1 "Wybór archiwum ZIP do odtworzenia"
        if [[ -n "$ARG_FILE" ]]; then
            if [[ -f "$ARG_FILE" ]]; then
                ZIP_PATH="$(cd "$(dirname "$ARG_FILE")" && pwd)/$(basename "$ARG_FILE")"
            elif [[ -f "$DATASET_DIR/$ARG_FILE" ]]; then
                ZIP_PATH="$DATASET_DIR/$ARG_FILE"
            else
                log_fail "Nie znaleziono archiwum: $ARG_FILE"
                exit 1
            fi
        else
            ZIP_PATH=""
            for f in $(ls -1t "$DATASET_DIR"/*.zip 2>/dev/null); do
                if [[ ! -L "$f" ]]; then
                    ZIP_PATH="$f"
                    break
                fi
            done
            if [[ -z "$ZIP_PATH" || ! -f "$ZIP_PATH" ]]; then
                log_fail "Brak plików *.zip w katalogu dataset/"
                exit 1
            fi
        fi
        log_ok "Wybrano archiwum: ${BOLD}$ZIP_PATH${NC}"

        if [[ -f "$SCRIPT_DIR/bielik_visual_web.pid" ]] && kill -0 "$(cat "$SCRIPT_DIR/bielik_visual_web.pid" 2>/dev/null)" 2>/dev/null; then
            "$SCRIPT_DIR/stop.sh" >/dev/null 2>&1 && log_ok "WebApp zatrzymany przed odtworzeniem."
        fi

        mkdir -p "$SCRIPT_DIR/webapp" "$SCRIPT_DIR/data"
        rm -f "$SCRIPT_DIR/webapp/bielik_visual.db-wal" "$SCRIPT_DIR/webapp/bielik_visual.db-shm"

        "$PY" - "$SCRIPT_DIR" "$ZIP_PATH" "bielik_visual" <<'PY'
import shutil
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
zip_path = Path(sys.argv[2]).resolve()
slug = sys.argv[3]

if not zipfile.is_zipfile(zip_path):
    print(f"  ✖ Nieprawidłowe archiwum ZIP: {zip_path}", file=sys.stderr)
    sys.exit(1)

allowed = ("data/", f"webapp/{slug}.db")
db_target = root / "webapp" / f"{slug}.db"
if db_target.exists():
    bak = root / "webapp" / f"{slug}.db.bak.{int(time.time())}"
    shutil.copy2(db_target, bak)
    print(f"  ℹ Kopia zapasowa dotychczasowej bazy: {bak.name}")

with zipfile.ZipFile(zip_path, "r") as zf:
    members = [m for m in zf.namelist() if m.startswith(allowed) and not m.endswith("/")]
    for member in members:
        dest = (root / member).resolve()
        if not (dest == root or root in dest.parents):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src_f, open(dest, "wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)

if db_target.exists():
    con = sqlite3.connect(str(db_target))
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
print("  ✔ Dataset odtworzony. Uruchom aplikację: ./start.sh")
PY
        ;;

    *)
        usage
        exit 1
        ;;
esac
