# Claude Code Instructions: bielik_visual

Przed rozpoczęciem pracy przeczytaj:
1. **`AGENTS.md`** — pełny standard technologiczny przestrzeni `Devel` (Python >= 3.10, Flask, SQLite WAL, Dark Theme CSS, skrypty `.sh`, integracja z `port_registry`).
2. **`GEMINI.md`** — aktualny kontekst projektu, architekturę i historię zmian.

## Kluczowe reguły w skrócie
- **Bind i port WebApp:** domyślnie **`0.0.0.0:5009`** (`BIELIK_VISUAL_WEB_HOST=0.0.0.0`, `BIELIK_VISUAL_WEB_PORT=5009`). **Zawsze binduj na `0.0.0.0` (nigdy domyślnie na `127.0.0.1`/`localhost`).** Nigdy nie używaj portów `5000` ani `7000` (macOS AirPlay). Dodatkowe porty rezerwuj przez `POST http://127.0.0.1:5010/api/ports/reserve`.
- **UI:** Zachowuj ciemny motyw z `webapp/templates/base.html` (`#14161a` / `#1c2026` / `#4fd1c5`, zero zewnętrznych CDN).
- **Skrypty:** Utrzymuj kompatybilność `start.sh`, `stop.sh`, `status.sh`, `install.sh`, `ubuntuinstall.sh`, `redhatinstall.sh`, `update.sh` i `move_data.sh` z panelem `port_registry`.
- **Git:** Przy każdym commicie aktualizuj `GEMINI.md` i uruchamiaj testy z `tests/`.
