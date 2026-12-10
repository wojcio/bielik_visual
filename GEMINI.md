# Antigravity Project Instructions: bielik_visual

> **Standard technologiczny:** Ten projekt korzysta ze zunifikowanego stacku przestrzeni `Devel` (Python + Flask + SQLite WAL + Dark Theme + skrypty `.sh` + `port_registry`). Pełne wytyczne znajdziesz w [`AGENTS.md`](AGENTS.md) — przestrzegaj ich przy każdej rozbudowie.

## 📌 Cel i Przegląd Projektu
Edukacyjna aplikacja przeglądarkowa do szkoleń z dużych modeli językowych (LLM), wizualizująca działanie polskiego modelu **Bielik-11B-v3.0-Instruct-MLX-8bit** (`/Volumes/Seagate_Expansion_Drive/LLM/speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit`) przy użyciu techniki **Logit Lens** i bezpośredniego silnika **`mlx-lm`** (bez oMLX i bez LM Studio).

- **Nazwa / slug:** `bielik_visual` (`bielik_visual`)
- **Domyślny bind i port WebApp:** `0.0.0.0:5009` — nasłuchiwanie na wszystkich interfejsach sieciowych (`BIELIK_VISUAL_WEB_HOST=0.0.0.0`, `BIELIK_VISUAL_WEB_PORT=5009`), zarejestrowany w `port_registry` pod `http://127.0.0.1:5010`
- **Data utworzenia:** 2026-12-06

## 🏗️ Architektura i Decyzje
- **Silnik domenowy MLX (`bielik_visual/`):**
  - `bielik_visual/model_manager.py`: bezpieczny wątkowo (`RLock`) menedżer ładowania i utrzymywania modelu `Bielik-11B-v3.0-Instruct-MLX-8bit` w zunifikowanej pamięci Apple Silicon przez `mlx_lm.load(...)`, z inspekcją `config.json` i telemetrią pamięci Metal GPU (`mx.get_active_memory()`).
  - `bielik_visual/logit_lens.py`: pełne przejście w przód przez warstwę Embedding oraz 50 bloków `TransformerBlock` (`LlamaModel`), projekcja Logit Lens (`RMSNorm` + `lm_head`), wyliczanie rozkładów `Top-K`, entropii Shannona $H(P_\ell)$ w bitach, dywergencji $D_{\text{KL}}(P_{50} \| P_\ell)$, rangi słownikowej `#1..32128`, zachłannej kontynuacji wielotokenowej oraz dekompozycji pod-warstw **Self-Attention vs MLP (SwiGLU)**.
  - `bielik_visual/got_graph.py`: implementacja struktury **Graph of Thoughts** wzorowanej na `spcl/graph-of-thoughts` (`Thought`, `Generate`, `Aggregate`, `Score`, `KeepBestN`, `GraphOfOperations`, eksport `output_graph.json`), łącząca rzeczywiste skumulowane wagi uwagi tokenów wejściowych z 50 warstw ($\alpha \cdot \|V\|_2$ oraz surowy Softmax $\alpha$) z trafieniami **Matches Logit Lens** i selekcją końcową `KeepBestN(N=1)`.
  - `bielik_visual/distractors.py`: dwuprzebiegowy dobór kontr-kandydatów — po 1. przebiegu odpytuje sam model `Bielik-11B-v3.0-Instruct` (szablon ChatML) o **2 błędne, lecz zbliżone semantycznie i gramatycznie alternatywy** o unikalnych pierwszych sub-tokenach, aby w 2. przebiegu prześledzić ich wyścig przez wszystkie 50 warstw.
  - `bielik_visual/token_fmt.py`: dekodowanie i czytelne formatowanie sub-tokenów SentencePiece (`▁` → `·`, tokeny bajtowe `<0x..>`, znaczniki `<s>` i ChatML `<|im_start|>`, rozróżnianie tokenów ze spacją poprzedzającą i kontynuacyjnych).
  - `bielik_visual/presets.py`: 9 polskojęzycznych scenariuszy dydaktycznych dla kursantów (fakty w MLP, polska rasa psa — owczarek podhalański, głowy indukcyjne w Attention, fleksja polska, transfer pojęć `Au → złoto`, kolejność działań, przysłowia, ChatML Instruct).
- **WebApp (Flask, `webapp/app.py`):**
  - Widoki HTML w ciemnym motywie Devel (zero zewnętrznych CDN, wykresy w czystym lokalnym SVG): `/` (Laboratorium Logit Lens), `/guide` (Przewodnik Szkoleniowy LLM), `/history` (Historia Eksperymentów), `/config` (Konfiguracja), `/health`.
  - Endpointy JSON API: `/api/model/status`, `/api/model/load`, `/api/model/unload`, `/api/presets`, `/api/suggest_candidates`, `/api/analyze`, `/api/analyses/<id>`, `/api/analyses/<id>/export`, `/api/analyses/<id>/delete`.
- **Baza danych (SQLite WAL, `webapp/db.py`):**
  - Tabele `settings`, `items` oraz `analyses` (archiwizacja pełnych przebiegów Logit Lens w SQLite + eksport kopii JSON do `data/analyses/` pod pakowanie przez `move_data.sh`).

## 📁 Struktura Plików
| Ścieżka / Plik | Rola |
|---|---|
| `AGENTS.md` | Uniwersalne wytyczne stacku technologicznego dla wszystkich modeli AI |
| `GEMINI.md` | Kontekst projektu i historia zmian |
| `CLAUDE.md` | Skrót instrukcji dla Claude Code |
| `bielik_visual/logit_lens.py` | Silnik Logit Lens, ekstrakcja wag 50 warstw (32 głowy GQA), entropii, KL i dekompozycji Attention/MLP w MLX |
| `bielik_visual/got_graph.py` | Graf Przepływu Wag i Myśli (`spcl/graph-of-thoughts`: `Generate → Aggregate → Score → KeepBestN` + `Matches Logit Lens`) |
| `bielik_visual/distractors.py` | Automatyczny dobór 2 błędnych/zbliżonych kandydatów przez Bielika (Instruct) do 2. przebiegu |
| `bielik_visual/model_manager.py` | Zarządzanie modelem Bielik-11B przez `mlx-lm` |
| `bielik_visual/token_fmt.py` | Formatowanie sub-tokenów SentencePiece i mapowanie kandydatów |
| `bielik_visual/presets.py` | Scenariusze edukacyjne na szkolenia LLM |
| `webapp/app.py` | Aplikacja webowa Flask i API JSON (port `5009`, host `0.0.0.0`) |
| `webapp/db.py` | Warstwa SQLite WAL (`settings`, `analyses`, `items`) |
| `webapp/templates/` | Szablony Jinja2 (`base.html`, `dashboard.html`, `guide.html`, `history.html`, `config.html`) |
| `tests/test_logit_lens.py` | Testy jednostkowe matematyki Logit Lens na modelu Llama w MLX |
| `tests/test_app.py` | Testy jednostkowe i integracyjne Flask + SQLite + brak zewnętrznych CDN |

## 🔄 Ostatnie Zmiany i Stan Projektu
- **2026-12-06 (Punkt 4: Graf Przepływu Wag i Myśli — `spcl/graph-of-thoughts` × `Matches Logit Lens`):**
  - Dodano ekstrakcję rzeczywistych wag uwagi z 32 głów GQA i 50 warstw w `bielik_visual/logit_lens.py` (zarówno surowego Softmaxu $\alpha$, jak i wpływu informacyjnego $\alpha \cdot \|V\|_2$ odpornego na Attention Sink `<s>`).
  - Zaimplementowano moduł `bielik_visual/got_graph.py` odwzorowujący architekturę `spcl/graph-of-thoughts` (`Thought`, `Generate`, `Aggregate`, `Score`, `KeepBestN`, `GraphOfOperations`, eksport `output_graph.json`) oraz interaktywny **Punkt 4** w `dashboard.html` (4-kolumnowy graf DAG SVG po macierzy Logit Lens, inspektor węzłów `Thought`, ranking najbardziej trafnych wag tokenów wejściowych po 50 warstwach oraz kompatybilność wsteczna dla zapisanych analiz).
- **2026-12-06 (Autodetekcja i pobieranie modelu z Hugging Face w `install.sh` + wymagania RAM):**
  - Rozbudowano `install.sh` o sprawdzenie pamięci RAM (komunikaty: **minimalnie 24 GB RAM**, **zalecane 32 GB RAM+**) oraz automatyczną detekcję lokalnego modelu (`BIELIK_MODEL_PATH`, `./model/Bielik-11B-v3.0-Instruct-MLX-8bit`, `./model/`, dysk zewnętrzny) z fallbackiem pobierania z Hugging Face (`speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit`) do katalogu `model/` przez `huggingface_hub.snapshot_download` (opcja `--skip-model-download`).
  - Zaktualizowano `bielik_visual/model_manager.py` (autodetekcja `./model/`), `.gitignore` (`model/`), `.env.example`, `README.md` oraz widoki `/guide` i `/config` o wymagania sprzętowe (min. 24 GB, zalecane 32 GB RAM).
- **2026-12-06 (Pełna obsługa wielotokenowych odpowiedzi, nazw wielowyrazowych i trybu Auto ChatML):**
  - Dodano `detect_effective_chat_mode` w `bielik_visual/logit_lens.py` automatycznie przełączający pytania, polecenia (`Odpowiedz...`, `Jaka...`) oraz krótkie hasła rzeczownikowe (`Polska rasa psa`) na zwięzły tryb ChatML z instrukcją systemową zapobiegającą powtarzaniu pytania.
  - Zwiększono domyślny podgląd sub-tokenów do 12 (domyślne `max_new_tokens=8` z automatycznym stopem na końcu odpowiedzi), dzięki czemu wielotokenowe polskie nazwy (np. `Owczarek podhalański` — 9 sub-tokenów) oraz wielowyrazowe kontr-kandydatury (`Gończy polski`, `Polski owczarek nizinny`) są odczytywane w całości.
  - Naprawiono baner odpowiedzi w `dashboard.html` (wyraźne oddzielenie zapytania od wygenerowanej odpowiedzi zamiast sklejania tekstu) i dodano preset „Polska rasa psa — Owczarek podhalański”.
- **2026-12-06 (Dwuprzebiegowe śledzenie kandydatów z auto-doborem przez Bielika Instruct):**
  - Dodano `bielik_visual/distractors.py` oraz endpoint `POST /api/suggest_candidates`: 1. przebieg wyznacza odpowiedź modelu (`answer_word`), następnie aplikacja prosi sam model Bielik w trybie ChatML o dopisanie 2 błędnych/zbliżonych alternatyw (z walidacją rozłączności pierwszego sub-tokenu) i wykonuje 2. przebieg Logit Lens.
  - Przebudowano `dashboard.html` o wizualny pasek 3 kroków, edytowalne pola obu kontr-kandydatów, przycisk ponownego 2. przebiegu, losowanie nowych par oraz podgląd zapytania Instruct.
- **2026-12-06 (Implementacja edukacyjnego wizualizatora Logit Lens dla Bielik-11B w MLX-LM):**
  - Skonfigurowano środowisko `.venv` (Python 3.12) z `Flask`, `mlx`, `mlx-lm` oraz `numpy`.
  - Zaimplementowano pakiet domenowy `bielik_visual/` realizujący pełną analizę 50 warstw modelu `Bielik-11B-v3.0-Instruct-MLX-8bit` (macierz Top-K, entropia Shannona, dywergencja KL, wyścig kandydatów, dekompozycja Self-Attention vs MLP SwiGLU, kontynuacja wielotokenowa).
  - Rozbudowano bazę SQLite WAL (`analyses`) oraz interfejs WebApp w ciemnym motywie (`dashboard.html`, `guide.html`, `history.html`, `config.html`) z interaktywnymi wykresami SVG bez zewnętrznych zależności CDN.
  - Dodano i zweryfikowano zestaw 11 testów jednostkowych (`test_logit_lens.py` i `test_app.py`).
- **2026-12-06 (Inicjalizacja):**
  - Utworzenie projektu ze szablonu `project_template`, rezerwacja portu `5009` w `port_registry`.
