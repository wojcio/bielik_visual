# Antigravity Project Instructions: bielik_visual

> **Standard technologiczny:** Ten projekt korzysta ze zunifikowanego stacku przestrzeni `Devel` (Python + Flask + SQLite WAL + Dark Theme + skrypty `.sh` + `port_registry`). Pełne wytyczne znajdziesz w [`AGENTS.md`](AGENTS.md) — przestrzegaj ich przy każdej rozbudowie.

## 📌 Cel i Przegląd Projektu
wizualuzacja bielika do szkolenia z llm

- **Nazwa / slug:** `bielik_visual` (`bielik_visual`)
- **Domyślny bind i port WebApp:** `0.0.0.0:5009` — nasłuchiwanie na wszystkich interfejsach sieciowych (`BIELIK_VISUAL_WEB_HOST=0.0.0.0`, `BIELIK_VISUAL_WEB_PORT=5009`), zarejestrowany w `port_registry` pod `http://127.0.0.1:5010`
- **Data utworzenia:** 2026-12-06

## 🏗️ Architektura i Decyzje
- **WebApp (Flask):** `webapp/app.py` z ciemnym motywem (styl `ikea_ocr` / `Xemu`, zero zewnętrznych CDN), endpointami `/`, `/config`, `/health`.
- **Baza danych (SQLite WAL):** `webapp/db.py` -> `webapp/bielik_visual.db` z tabelą `settings` (konfiguracja edytowalna w `/config`) oraz tabelami domenowymi.
- **Logika domenowa:** pakiet `bielik_visual/` oddzielony od warstwy Flask.
- **Operacje i wdrożenie:** pełen zestaw skryptów `start.sh`, `stop.sh`, `status.sh`, `start_webapp.sh`, `install.sh`, `ubuntuinstall.sh`, `redhatinstall.sh`, `update.sh`, `move_data.sh` w pełni zgodny z `port_registry`.

## 📁 Struktura Plików
| Ścieżka / Plik | Rola |
|---|---|
| `AGENTS.md` | Uniwersalne wytyczne stacku technologicznego dla wszystkich modeli AI |
| `GEMINI.md` | Kontekst projektu i historia zmian |
| `CLAUDE.md` | Skrót instrukcji dla Claude Code |
| `webapp/app.py` | Aplikacja webowa Flask (port `5009`) |
| `webapp/db.py` | Warstwa SQLite (tryb WAL, ustawienia, dane) |
| `webapp/templates/` | Szablony Jinja2 (`base.html`, `dashboard.html`, `config.html`) |
| `bielik_visual/` | Moduły logiki domenowej |
| `start.sh` / `stop.sh` / `status.sh` / `start_webapp.sh` | Zarządzanie usługą WebApp w tle |
| `install.sh` / `ubuntuinstall.sh` / `redhatinstall.sh` | Instalatory dla macOS, Ubuntu/Debian i RHEL/Fedora |
| `update.sh` / `move_data.sh` | Aktualizacja Git oraz eksport/import datasetu (`dataset/*.zip`) |
| `tests/test_app.py` | Testy jednostkowe i smoke testy WebApp |

## 🔄 Ostatnie Zmiany i Stan Projektu
- **2026-12-06:**
  - Utworzenie projektu ze szablonu `project_template`.
  - Zarezerwowanie portu `5009` i rejestracja w `port_registry`.
  - Przygotowanie bazowego WebApp Flask + SQLite WAL + kompletu skryptów `.sh`.
