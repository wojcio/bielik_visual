# bielik_visual

wizualuzacja bielika do szkolenia z llm

## Szybki start

```bash
# 1. Instalacja środowiska (.venv + zależności + inicjalizacja bazy)
./install.sh

# 2. Uruchomienie aplikacji w tle (domyślny port: 5009)
./start.sh

# 3. Sprawdzenie statusu / logów / zatrzymanie
./status.sh
./start_webapp.sh logs
./stop.sh
```

Aplikacja WebApp nasłuchuje domyślnie na wszystkich interfejsach sieciowych: `http://0.0.0.0:5009` (lokalnie np. `http://127.0.0.1:5009`, z sieci LAN `http://<IP_HOSTA>:5009`).

## Skrypty operacyjne

- `./start.sh` / `./stop.sh` / `./status.sh` — podstawowe sterowanie usługą (obsługiwane przez `port_registry`).
- `./start_webapp.sh {start|stop|restart|status|logs}` — zbiorczy wrapper zarządzania usługą.
- `./install.sh` — instalacja na macOS (na Linuxie automatycznie przekierowuje do `ubuntuinstall.sh` lub `redhatinstall.sh`).
- `./ubuntuinstall.sh` / `./redhatinstall.sh` — instalatory serwerowe Linux (pakiety systemowe, `.venv`, firewall dla portu `5009`).
- `./update.sh` — pobranie zmian z Git, aktualizacja `requirements.txt` i restart usługi.
- `./move_data.sh create` / `./move_data.sh restore` — tworzenie i odtwarzanie paczek migracyjnych ZIP (`dataset/`).

## Konfiguracja

Skopiuj `.env.example` do `.env` (opcjonalnie) lub edytuj ustawienia bezpośrednio w WebApp pod adresem `/config`:

| Zmienna | Domyślnie | Opis |
|---|---|---|
| `BIELIK_VISUAL_WEB_HOST` | `0.0.0.0` | Adres nasłuchiwania Flask |
| `BIELIK_VISUAL_WEB_PORT` | `5009` | Port usługi (zarejestrowany w `port_registry`) |
| `BIELIK_VISUAL_SECRET_KEY` | dev-key | Klucz sesji Flask |
| `BIELIK_VISUAL_DEBUG` | `0` | Tryb debug (`1` aby włączyć) |

## Testy

```bash
./.venv/bin/python3 -m unittest discover -s tests -v
```
