"""Edukacyjne scenariusze szkoleniowe (presety) dla wizualizacji Logit Lens modelu Bielik."""

from __future__ import annotations

from typing import Any, Dict, List

EDUCATIONAL_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "factual_capital",
        "category": "Wiedza faktograficzna (MLP)",
        "title": "Stolica Polski — wydobywanie faktów z wag MLP",
        "prompt": "Stolicą Polski jest",
        "use_chat_template": False,
        "prompt_mode": "raw",
        "add_bos": True,
        "max_new_tokens": 5,
        "lesson": (
            "W 1. przebiegu model wygeneruje odpowiedź 'Warszawa' (sub-tokeny ·Wars + z + awa), po czym "
            "poproszony o 2 zbliżone błędne kandydatury sam dopisze inne polskie miasta (np. Kraków, Wrocław). "
            "W 2. przebiegu zobaczysz na wykresie wyścigu, jak w warstwach 38–42 bloki MLP wynoszą Warszawę na 1. miejsce."
        ),
    },
    {
        "id": "polish_dog_shepherd",
        "category": "Wiedza faktograficzna (MLP)",
        "title": "Polska rasa psa — Owczarek podhalański",
        "prompt": "Polską rasą psa pasterskiego z Tatr jest owczarek",
        "use_chat_template": False,
        "prompt_mode": "raw",
        "add_bos": True,
        "max_new_tokens": 6,
        "lesson": (
            "Po słowie 'owczarek' w kontekście Tatr i Polski model składa wielotokenowy przymiotnik "
            "'podhalański' (·pod + h + ala + ński), a w 2. przebiegu zestawia go z innymi rasami pasterskimi "
            "(np. berneński, kaukaski). Wypróbuj też wpisanie pełnego pytania 'Jaka jest polska rasa psa?' w trybie Auto!"
        ),
    },
    {
        "id": "factual_mickiewicz",
        "category": "Wiedza faktograficzna (MLP)",
        "title": "Kultura polska — autor Pana Tadeusza",
        "prompt": "Epopeję narodową Pan Tadeusz napisał Adam",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 3,
        "lesson": (
            "Po odczytaniu odpowiedzi 'Mickiewicz' w 1. przebiegu Bielik sam dobierze nazwiska innych "
            "wieszczów epoki romantyzmu (np. Słowacki, Krasiński). Drugi przebieg pokaże, jak wcześnie "
            "tytuł 'Pan Tadeusz' oraz imię 'Adam' eliminują pozostałych poetów."
        ),
    },
    {
        "id": "induction_code",
        "category": "Głowy indukcyjne (Attention)",
        "title": "Kopiowanie z kontekstu (Induction Heads)",
        "prompt": "Tajny identyfikator przesyłki to: KRAK-749. Powtarzam, tajny identyfikator przesyłki to: KRAK-",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 3,
        "lesson": (
            "Liczba '749' nie pochodzi z wiedzy encyklopedycznej wag MLP — zostaje skopiowana bezpośrednio "
            "z wcześniejszego kontekstu przez głowy indukcyjne (Self-Attention). W 2. przebiegu porównasz jej "
            "trajektorię z dwiema innymi trzycyfrowymi liczbami zaproponowanymi przez model."
        ),
    },
    {
        "id": "polish_grammar",
        "category": "Fleksja i składnia polska",
        "title": "Uzgodnienie rodzaju gramatycznego w języku polskim",
        "prompt": "Rano poszedłem do piekarni i kupiłem świeże, chrupiące",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 3,
        "lesson": (
            "Przymiotniki 'świeże, chrupiące' wymuszają formę rodzaju nijakiego ('pieczywo') lub niemęskoosobową "
            "('bułki', 'rogaliki'). Możesz także ręcznie wpisać w polu kontr-kandydata słowo 'chleb' (rodzaj męski) "
            "i uruchomić 2. przebieg, aby zobaczyć w której warstwie gramatyka odrzuca 'chleb'."
        ),
    },
    {
        "id": "multilingual_au",
        "category": "Reprezentacje pojęciowe",
        "title": "Symbol chemiczny Au → polskie słowo 'złoto'",
        "prompt": "Pierwiastkiem chemicznym o symbolu Au i liczbie atomowej 79 jest",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 3,
        "lesson": (
            "Dla odpowiedzi 'złoto' Bielik dopisze inne metale szlachetne (np. srebro, platyna). "
            "Na wykresie wyścigu w 2. przebiegu sprawdzisz, w których warstwach sieć odróżnia złoto "
            "od pozostałych metali na podstawie symbolu Au i liczby atomowej 79."
        ),
    },
    {
        "id": "math_order",
        "category": "Rozumowanie i heurystyki",
        "title": "Kolejność wykonywania działań: 2 + 2 * 2",
        "prompt": "Wynik działania matematycznego 2 + 2 * 2 wynosi dokładnie",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 2,
        "lesson": (
            "Sprawdź, czy odpowiedź modelu ('6') w środkowych warstwach konkuruje z błędnymi wynikami "
            "(takimi jak '8' z liczenia od lewej do prawej lub sąsiednimi liczbami dobranymi przez Bielika)."
        ),
    },
    {
        "id": "idiom_six_cooks",
        "category": "Frazeologia i pamięć sekwencyjna",
        "title": "Polskie przysłowie — niska entropia zakończenia",
        "prompt": "Znane polskie przysłowie mówi: gdzie kucharek sześć, tam nie ma co",
        "use_chat_template": False,
        "add_bos": True,
        "max_new_tokens": 2,
        "lesson": (
            "W utrwalonym związku frazeologicznym słowo 'jeść' całkowicie dominuje nad zbliżonymi "
            "czasownikami (np. 'gotować', 'robić') znacznie wcześniej niż w otwartych zdaniach."
        ),
    },
    {
        "id": "instruct_river",
        "category": "Tryb instrukcyjny (ChatML)",
        "title": "Bielik Instruct — odpowiedź jednowyrazowa w szablonie ChatML",
        "prompt": "Odpowiedz jednym słowem (mianownik): jak nazywa się najdłuższa rzeka w Polsce?",
        "use_chat_template": True,
        "prompt_mode": "chat",
        "add_bos": True,
        "max_new_tokens": 8,
        "lesson": (
            "W trybie ChatML model odpowiada 'Wisła', po czym sam dobiera dwie inne polskie rzeki "
            "(np. Odra, Warta) do porównania w drugim przebiegu Logit Lens."
        ),
    },
]


def get_presets() -> List[Dict[str, Any]]:
    return list(EDUCATIONAL_PRESETS)


def get_preset_by_id(preset_id: str) -> Dict[str, Any] | None:
    for p in EDUCATIONAL_PRESETS:
        if p["id"] == preset_id:
            return dict(p)
    return None
