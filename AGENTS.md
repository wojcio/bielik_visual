# Standard Technologiczny i Wytyczne dla Agentów AI (Devel Stack)

Ten projekt został utworzony ze standardowego szablonu `project_template` przestrzeni roboczej `Devel`.
Każdy model AI (Gemini / Antigravity, Claude, Codex, OpenCode, Cline itd.) pracujący w tym repozytorium **MUSI** przestrzegać poniższego standardu, aby wszystkie projekty (rodzina `ikea_*`, `huzar*`, `Xemu`, `port_registry` i nowe) były spójne technologicznie, wizualnie i operacyjnie.

---

## 1. Podstawowy Stack Technologiczny

- **Język:** Python `>= 3.10` (zalecane `3.12+`)
- **Środowisko wirtualne:** `.venv/` w katalogu głównym projektu (skrypty szukają `.venv`, potem `venv`, na końcu systemowego `python3`).
- **WebApp / Backend:** `Flask >= 3.0` (`webapp/app.py`) — bez ciężkich bundlerów frontendowych (bez npm/webpack/React, chyba że projekt jawnie tego wymaga).
- **Domyślny bind sieciowy (OBOWIĄZKOWY):** każda aplikacja i usługa HTTP (Flask, FastAPI/Uvicorn, `HTTPServer`, worker API itp.) **MUSI** domyślnie bindować na **`0.0.0.0`** (wszystkie interfejsy sieciowe), **NIGDY** domyślnie na `127.0.0.1` ani `localhost`, aby aplikacja była dostępna z sieci lokalnej (LAN) i innych hostów. Nadpisanie adresu odbywa się wyłącznie przez zmienną środowiskową `BIELIK_VISUAL_WEB_HOST` (fallback `HOST`, domyślnie `0.0.0.0`).
- **Baza danych:** SQLite w trybie **WAL** (`webapp/bielik_visual.db`), obsługiwana przez `webapp/db.py`:
  - Zawsze ustawiaj `PRAGMA journal_mode=WAL` oraz `PRAGMA foreign_keys=ON`.
  - Przechowuj konfigurację aplikacyjną w tabeli `settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)` edytowalnej z zakładki `/config`.
  - Wywołuj `db.init_db()` przy starcie aplikacji oraz w skryptach instalacyjnych.
- **Frontend:** Szablony Jinja2 w `webapp/templates/` dziedziczące po `base.html`, czysty HTML + minimalny vanilla JS, **zero zewnętrznych CDN** (aplikacja musi działać w pełni lokalnie / offline).
- **Logika domenowa:** Oddzielona od warstwy HTTP — umieszczona w pakiecie `bielik_visual/` (analogicznie do `xemu/` w projekcie `Xemu`).

---

## 2. Standard Wizualny WebApp (Dark Theme)

Wszystkie aplikacje webowe w przestrzeni `Devel` używają jednolitego, ciemnego motywu wzorowanego na `ikea_ocr`, `ikea_sorter`, `ikea_ocr_tohuzar` i `Xemu`:

- **Tło strony:** `#14161a`, tekst główny: `#d7dae0`, tekst wyciszony (`.muted`): `#7d8590`
- **Nagłówek (`header`) i karty (`.card`):** `#1c2026`, ramki: `#2b313a`, zaokrąglenie `8px`
- **Kolor akcentu (`.brand`, `.kpi b`, linki `a`):** `#4fd1c5`, znak marki w nagłówku: `⬢ bielik_visual`
- **Font:** `14px/1.5 -apple-system, "SF Mono", Menlo, sans-serif`
- **Przyciski główne (`button`, `.btn`):** `#2f6f5f` (ramka `#3a8a75`), przyciski drugorzędne (`.secondary`): `#232830` (ramka `#39414d`)
- **Statusy (`.badge`):**
  - `.sorted` (sukces / OK): tło `#17462f`, tekst `#6ee7a0`
  - `.review` (ostrzeżenie / szkic / w toku): tło `#4a3a12`, tekst `#fbd45c`
  - `.error` (błąd / odrzucone): tło `#4d1f22`, tekst `#ff8a8a`
  - `.info` (informacja / wysłane): tło `#17364d`, tekst `#7cc4fa`
- **Układ:** `main { max-width: 1280px; margin: 24px auto; padding: 0 20px; }`, siatka `.grid2`, formularze `.form-row`, komunikaty `flash` (`.flash.ok`, `.flash.error`), podglądy logów/XML w `pre.out`.

Nie zmieniaj tej palety ani nie dodawaj ciężkich frameworków CSS bez wyraźnego polecenia użytkownika.

---

## 3. Standard Skryptów Shellowych (`.sh`)

Każdy projekt **MUSI** posiadać spójny zestaw wykonywalnych skryptów w katalogu głównym, w pełni kompatybilnych z panelem `port_registry`:

| Skrypt | Rola | Wymagania |
|---|---|---|
| `start.sh` | Uruchomienie WebApp w tle (`nohup`) | Zapisuje PID do `bielik_visual_web.pid`, logi do `logs/bielik_visual.log`, port z `BIELIK_VISUAL_WEB_PORT:-5009`, host `0.0.0.0`. |
| `stop.sh` | Bezpieczne zatrzymanie procesu | Czyta plik PID, wysyła `SIGTERM`, czeka 1s, w razie potrzeby `SIGKILL`, usuwa plik PID. |
| `status.sh` | Sprawdzenie stanu usługi | Zwraca `0` gdy działa (`RUNNING (PID ..., http://$HOST:$PORT)` — domyślnie `0.0.0.0`), `1` gdy nie działa (`STOPPED`). |
| `start_webapp.sh` | Wrapper `{start\|stop\|restart\|status\|logs}` | Deleguje do `start.sh` i `stop.sh` (jeden plik PID, zero duplikatów procesów). |
| `install.sh` | Instalator macOS (auto-przekierowanie na Linux) | Na Linuxie przekierowuje do `ubuntuinstall.sh` / `redhatinstall.sh`. Tworzy `.venv`, instaluje `requirements.txt`, inicjuje katalogi i SQLite. |
| `ubuntuinstall.sh` | Instalator Ubuntu / Debian | `apt-get`, `.venv`, `requirements.txt`, konfiguracja UFW/iptables dla portu `5009`, flagi `--no-start`, `--port`, `--host`, `--no-firewall`. |
| `redhatinstall.sh` | Instalator RHEL / Rocky / Alma / Fedora | `dnf`/`yum` (z fallbackiem Debian), `.venv`, `requirements.txt`, `firewalld`/UFW/iptables dla portu `5009`, te same flagi CLI. |
| `update.sh` | Aktualizacja kodu z Git | Wykrywa klucz GitHub Deploy Key (read-only: `$DEPLOY_KEY_FILE`, `~/.ssh/deploy_keys/<repo>`, `./deploy_key`, `./klucz.ssh`), wykonuje `git fetch --prune`, auto-stash, `git pull --ff-only`, aktualizuje `pip` przy zmianie `requirements.txt` i restartuje usługę. |
| `move_data.sh` | Migracja danych (`create` / `restore`) | `create` wykonuje spójną migawkę SQLite (`.backup()`) + pakuje `data/` i `dataset_manifest.json` do `dataset/bielik_visual_dataset_<TS>.zip` (+ symlink `latest.zip`). `restore` odtwarza dane z kopią zapasową starej bazy. |

---

## 4. Integracja z `port_registry` (OBOWIĄZKOWA)

Centralny rejestr portów działa pod adresem `http://127.0.0.1:5010` (projekt `../port_registry`).

- **Aktualny port projektu:** `5009` (zmienna `BIELIK_VISUAL_WEB_PORT`).
- **ZAKAZ używania portów `5000` i `7000`** — są zajęte przez usługi systemowe macOS (ControlCenter / AirPlay Receiver).
- Jeśli projekt potrzebuje kolejnego portu (np. osobne API / worker), najpierw zarezerwuj wolny port przez API:
  ```bash
  curl -X POST http://127.0.0.1:5010/api/ports/reserve \
    -H "Content-Type: application/json" \
    -d '{"project": "bielik_visual", "service_name": "api", "reserved_by": "agent"}'
  ```
- Po zmianie portu lub dodaniu nowej usługi odśwież rejestr:
  ```bash
  curl -X POST http://127.0.0.1:5010/api/scan
  ```
- Aby projekt był widoczny w zakładce **Zarządzalne** z pełnym sterowaniem w `port_registry`:
  1. Zachowaj `start.sh`, `stop.sh`, `status.sh` w katalogu głównym.
  2. Zachowaj `webapp/app.py` oraz `webapp/templates/` (automatyczne wykrywanie klikalnego linku **WebApp**).
  3. Zachowaj `move_data.sh` zapisujący paczki `.zip` w katalogu `dataset/` (kolumna **Dane** w dashboardzie).
  4. Zachowaj domyślny port w formacie `PORT="${BIELIK_VISUAL_WEB_PORT:-5009}"` w `start.sh` oraz `os.environ.get("BIELIK_VISUAL_WEB_PORT", "5009")` w `webapp/app.py` (wykrywane automatycznie przez `scanner.py`).

---

## 5. Struktura Katalogów i Zasady Git

```text
bielik_visual/
├── AGENTS.md              # Ten plik — standard technologiczny dla wszystkich modeli AI
├── GEMINI.md              # Kontekst projektu i historia zmian (aktualizowany przy commitach)
├── CLAUDE.md              # Wskazówki dla Claude Code (odwołanie do AGENTS.md i GEMINI.md)
├── README.md              # Dokumentacja użytkownika i szybki start
├── .env.example           # Przykładowe zmienne środowiskowe
├── .gitignore             # Ignoruje .venv/, *.db*, logs/, *.pid, dataset/, .env
├── requirements.txt       # Zależności Pythona
├── start.sh / stop.sh / status.sh / start_webapp.sh
├── install.sh / ubuntuinstall.sh / redhatinstall.sh / update.sh / move_data.sh
├── webapp/
│   ├── __init__.py
│   ├── app.py             # Aplikacja Flask (port 5009)
│   ├── db.py              # Warstwa SQLite (WAL, tabela settings)
│   └── templates/         # Szablony Jinja2 (base.html, dashboard.html, config.html)
├── bielik_visual/      # Logika domenowa projektu (niezależna od Flask)
├── data/                  # Dane robocze aplikacji (pakowane przez move_data.sh)
├── dataset/               # Paczki migracyjne *.zip (ignorowane w Git)
├── logs/                  # Logi uruchomieniowe (ignorowane w Git)
└── tests/                 # Testy jednostkowe i API
```

### Zasady Git i higieny repozytorium
- **Nigdy nie commituj:** `.venv/`, `venv/`, `webapp/*.db*`, `logs/`, `*.pid`, `dataset/`, `.env`, certyfikatów/kluczy prywatnych, plików `.DS_Store` ani duplikatów Finder/iCloud (`* 2.*`).
- Przy każdym `git commit` zaktualizuj `GEMINI.md` o podsumowanie zmian i dołącz go do commita (`git add GEMINI.md`).
- Dodawaj testy w `tests/` i uruchamiaj je przed zakończeniem prac (`./.venv/bin/python3 -m unittest discover -s tests`).
