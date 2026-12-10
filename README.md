# bielik_visual — Edukacyjny Wizualizator Logit Lens (Bielik-11B + MLX-LM)

Przeglądarkowe laboratorium dydaktyczne do szkoleń i warsztatów z dużych modeli językowych (LLM), wizualizujące warstwa po warstwie strumień rezydualny polskiego modelu **SpeakLeash Bielik-11B-v3.0-Instruct-MLX-8bit** przy użyciu metody **Logit Lens** oraz natywnej biblioteki **`mlx-lm`** (Apple Silicon GPU, bez oMLX i bez LM Studio).

## Co wizualizuje aplikacja?

1. **Pełna Macierz Logit Lens (Embedding + 50 warstw Transformera × pozycje tokenów):**
   - Projekcja stanów ukrytych $h^{(\ell)} \in \mathbb{R}^{4096}$ przez końcowe `RMSNorm` i macierz `lm_head` (słownik 32 128 sub-tokenów SentencePiece).
   - 4 tryby kolorowania mapy ciepła: pewność `Top-1 P(t₁)`, zbieżność z warstwą 50 `P(t_L50)`, **entropia Shannona** `H(P)` w bitach oraz **ranga finalnego tokenu** `#1..32128`.
   - Boczny **Inspektor Komórki** prezentujący rozkład `Top-K`, surowe logity, dywergencję Kullbacka–Leiblera $D_{\text{KL}}(P_{50} \| P_\ell)$ oraz normę wektora rezydualnego.
2. **Dwuprzebiegowy Wyścig Kandydatów przez 50 Warstw (Logit / Probability / Log-Rank Race):**
   - **Przebieg 1:** odczytuje właściwą odpowiedź wygenerowaną przez model (np. `Warszawa`).
   - **Dobór kontr-kandydatów przez Bielika (Instruct):** prosi sam model Bielik w trybie ChatML o dopisanie **2 błędnych, ale zbliżonych semantycznie i gramatycznie alternatyw** (np. `Kraków`, `Poznań`) o różnych sub-tokenach początkowych.
   - **Przebieg 2:** rysuje na lokalnym wykresie SVG (zero zewnętrznych CDN) wyścig odpowiedzi modelu z obydwoma kontr-kandydatami przez warstwy `L00..L50`, z możliwością ręcznej edycji obu pól lub wylosowania kolejnej pary.
3. **Graf Przepływu Wag i Myśli — `Graph of Thoughts × Matches Logit Lens` (Punkt 4):**
   - Struktura DAG oparta na architekturze [spcl/graph-of-thoughts](https://github.com/spcl/graph-of-thoughts) (`Thought`, `Generate → Aggregate → Score → KeepBestN` + eksport `output_graph.json`).
   - Pokazuje najbardziej trafne wagi tokenów wejściowych po przejściu przez wszystkie 50 warstw (`α · ‖V‖₂` z 32 głów uwagi GQA, odporne na zjawisko *Attention Sink* na `<s>`), 3 fazy agregacji warstw, zliczenia trafień **Matches Logit Lens** (w tym ukryte hipotezy warstw pośrednich, np. `·Berlin` w `L36–L40`) oraz selekcję zwycięskiej gałęzi `KeepBestN(N=1)`.
4. **Dekompozycja Strumienia Rezydualnego: Self-Attention vs MLP (SwiGLU):**
   - Rozbicie każdej warstwy `L01..L50` na wkład pod-warstwy **Self-Attention** ($\Delta z_{\text{attn}}$ — kopiowanie informacji z kontekstu, *Induction Heads*) oraz sieci **MLP SwiGLU** ($\Delta z_{\text{mlp}}$ — pamięć faktograficzna wag modelu).
5. **9 gotowych scenariuszy warsztatowych dla języka polskiego + Przewodnik Szkoleniowy (`/guide`):**
   - Wiedza faktograficzna, fleksja i rodzaj gramatyczny w języku polskim, głowy indukcyjne, wielojęzyczne pojęcia (`Au → złoto`), kolejność działań matematycznych oraz porównanie trybu `Raw Completion` vs `ChatML Instruct`.

## Wymagania sprzętowe

| Parametr | Minimalna konfiguracja | Zalecana (proponowana) konfiguracja |
|---|---|---|
| **Platforma** | Mac Apple Silicon (`arm64`: M1 / M2 / M3 / M4) | Mac Apple Silicon (M2 / M3 / M4 Pro, Max lub Ultra) |
| **Pamięć zunifikowana RAM** | **24 GB RAM** *(minimum dla 11B 8-bit + macOS)* | **32 GB RAM lub więcej** *(pełen komfort podczas analiz Logit Lens)* |
| **Miejsce na dysku** | ok. **12 GB** wolnego miejsca na wagi modelu | **15 GB+** (model + historia analiz SQLite i paczki migracyjne) |

> Model `Bielik-11B-v3.0-Instruct-MLX-8bit` zajmuje ~11,3 GB zunifikowanej pamięci GPU w `mlx-lm`. Przy 24 GB RAM pozostaje zapas na macOS, przeglądarkę i aktywacje 50 warstw, natomiast **32 GB RAM** jest rekomendowaną konfiguracją do płynnej pracy szkoleniowej bez użycia pamięci swap.

## Szybki start

```bash
# 1. Instalacja środowiska (.venv + Flask + mlx + mlx-lm + SQLite WAL)
#    Skrypt automatycznie wykrywa lokalny model; jeśli go brak,
#    pobiera speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit z Hugging Face do katalogu model/
./install.sh

# 2. Uruchomienie aplikacji w tle (domyślny bind: 0.0.0.0:5009)
./start.sh

# 3. Sprawdzenie statusu / logów / zatrzymanie
./status.sh
./start_webapp.sh logs
./stop.sh
```

Aplikacja nasłuchuje domyślnie na wszystkich interfejsach sieciowych: `http://0.0.0.0:5009` (lokalnie `http://127.0.0.1:5009`, w sieci LAN sali szkoleniowej `http://<IP_HOSTA>:5009`).

## Konfiguracja i detekcja modelu

Skrypt `./install.sh` (oraz `model_manager.py`) automatycznie szuka lokalnego modelu w kolejności:
1. zmienna `BIELIK_MODEL_PATH` (lub ścieżka zapisana w `/config`),
2. lokalny katalog projektu `./model/Bielik-11B-v3.0-Instruct-MLX-8bit` (lub `./model/`),
3. zewnętrzny dysk `/Volumes/Seagate_Expansion_Drive/LLM/speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit`.

Jeśli żaden lokalny model nie zostanie znaleziony, `./install.sh` automatycznie pobiera go z Hugging Face (`speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit`) i instaluje w katalogu `model/` (można to pominąć flagą `./install.sh --skip-model-download`).

Możesz też zmienić ścieżkę w zakładce `/config` (zapis w SQLite WAL `webapp/bielik_visual.db`) lub przez zmienne środowiskowe:

| Zmienna | Domyślnie | Opis |
|---|---|---|
| `BIELIK_VISUAL_WEB_HOST` | `0.0.0.0` | Adres nasłuchiwania Flask (wszystkie interfejsy LAN) |
| `BIELIK_VISUAL_WEB_PORT` | `5009` | Port usługi (zarejestrowany w `port_registry`) |
| `BIELIK_MODEL_PATH` | autodetekcja (`./model/` lub dysk zewn.) | Lokalny katalog modelu MLX |
| `BIELIK_HF_REPO` | `speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit` | Repozytorium Hugging Face używane przez `./install.sh` |
| `BIELIK_VISUAL_SECRET_KEY` | dev-key | Klucz sesji Flask |
| `BIELIK_VISUAL_DEBUG` | `0` | Tryb debug (`1` aby włączyć) |

## Skrypty operacyjne i migracja danych

- `./start.sh` / `./stop.sh` / `./status.sh` / `./start_webapp.sh` — zarządzanie usługą kompatybilne z `port_registry` (`http://127.0.0.1:5010`).
- `./move_data.sh create` / `./move_data.sh restore` — pakowanie migawki bazy SQLite oraz zapisanych analiz z `data/analyses/` do `dataset/*.zip`.

## Testy

```bash
./.venv/bin/python3 -m unittest discover -s tests -v
```
