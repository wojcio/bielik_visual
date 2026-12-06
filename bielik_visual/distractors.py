"""Automatyczne generowanie 2 błędnych / zbliżonych kontr-kandydatów przez model Bielik (Instruct)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

import mlx.core as mx

from .model_manager import BielikModelManager
from .model_manager import manager as default_manager
from .token_fmt import describe_token, get_raw_token, resolve_candidate_tokens

CLEAN_ITEM_RE = re.compile(r"^[\s\-\*•0-9\.\)\"„”'`]+|[\s\.\,\;\:\!\?\"„”'`]+$")


def _clean_candidate_word(raw_item: str) -> str:
    cleaned = CLEAN_ITEM_RE.sub("", raw_item or "").strip()
    # Zachowaj nazwy jedno- oraz wieloczłonowe (do 4 słów, np. 'Gończy polski', 'Polski owczarek nizinny')
    words = cleaned.split()
    if len(words) > 4:
        cleaned = " ".join(words[:4])
    return CLEAN_ITEM_RE.sub("", cleaned).strip()


def _generate_chat_reply(
    model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    max_tokens: int = 28,
) -> tuple[str, str]:
    """Wykonuje szybkie generowanie odpowiedzi w trybie ChatML na załadowanym modelu MLX."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if hasattr(inner, "apply_chat_template"):
        formatted_chat = inner.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted_chat = (
            "<s>"
            + "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            + "<|im_start|>assistant\n"
        )

    try:
        prompt_ids = list(inner.encode(formatted_chat, add_special_tokens=False))
    except TypeError:
        prompt_ids = list(tokenizer.encode(formatted_chat))

    if not prompt_ids:
        return "", formatted_chat

    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
    eos_single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_single, int):
        eos_ids.add(eos_single)

    cache = model.make_cache() if hasattr(model, "make_cache") else None
    gen_ids: List[int] = []

    if cache is not None:
        inp = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(inp, cache=cache)
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        for _ in range(max_tokens):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            # Zatrzymaj wcześnie po znaku nowej linii (lista po przecinku mieści się w 1 wierszu)
            raw_tok = get_raw_token(tokenizer, next_tok)
            if raw_tok in {"<0x0A>", "\n", "Ċ"} and len(gen_ids) >= 4:
                break
            inp = mx.array([[next_tok]], dtype=mx.int32)
            logits = model(inp, cache=cache)
            next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    else:
        seq = list(prompt_ids)
        for _ in range(max_tokens):
            inp = mx.array([seq], dtype=mx.int32)
            logits = model(inp)
            next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            seq.append(next_tok)

    decoded = tokenizer.decode(gen_ids).strip() if gen_ids else ""
    return decoded, formatted_chat


def suggest_distractor_candidates(
    prompt: str,
    answer_word: str,
    winner_token_id: Optional[int] = None,
    exclude_words: Optional[List[str]] = None,
    count: int = 2,
    model_path: Optional[str] = None,
    mgr: Optional[BielikModelManager] = None,
) -> Dict[str, Any]:
    """Prosi model Bielik (Instruct) o podanie `count` (domyślnie 2) błędnych lub zbliżonych
    semantycznie kandydatów względem jego własnej odpowiedzi z 1. przebiegu.

    Gwarantuje, że wybrane kontr-kandydatury zaczynają się od innego sub-tokenu niż
    zwycięski token modelu, dzięki czemu w 2. przebiegu Logit Lens śledzone są rozłączne ścieżki.
    """
    prompt_clean = (prompt or "").strip()
    ans_clean = _clean_candidate_word(answer_word) or (answer_word or "").strip()
    if not prompt_clean:
        raise ValueError("Prompt nie może być pusty.")

    excl_list = [_clean_candidate_word(w) for w in (exclude_words or []) if _clean_candidate_word(w)]
    excl_lower = {w.lower() for w in excl_list}
    if ans_clean:
        excl_lower.add(ans_clean.lower())

    excl_sentence = ""
    if excl_list:
        excl_sentence = f" Nie powtarzaj: {', '.join(excl_list)}."

    diff_letter_hint = (
        f', zaczynające się od innej litery niż "{ans_clean[0]}"' if ans_clean else ""
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś pomocnikiem dydaktycznym na szkoleniu z modeli LLM. "
                "Zwracasz wyłącznie krótką listę 4 nazw lub słów oddzielonych przecinkami, "
                "bez numeracji, bez kropek i bez żadnych wyjaśnień."
            ),
        },
        {
            "role": "user",
            "content": (
                f'Zapytanie / zdanie: "{prompt_clean}"\n'
                f'Odpowiedź modelu: "{ans_clean}"\n'
                f"Podaj dokładnie 4 błędne lub konkurencyjne, bardzo zbliżone kategorycznie alternatywy "
                f'w tej samej formie gramatycznej co "{ans_clean}"{diff_letter_hint}.{excl_sentence} '
                f"Odpowiedz samymi nazwami po przecinku:"
            ),
        },
    ]

    target_mgr = mgr or default_manager
    t0 = time.perf_counter()

    with target_mgr.lock:
        model, tokenizer = target_mgr.ensure_loaded(model_path)

        # Ustal ID sub-tokenu odpowiedzi modelu, aby nie dobrać fleksyjnego wariantu tego samego rdzenia
        expect_space = True
        forbidden_ids = set()
        if winner_token_id is not None:
            forbidden_ids.add(int(winner_token_id))
            expect_space = bool(describe_token(tokenizer, int(winner_token_id))["has_space"])
        if ans_clean:
            for rc in resolve_candidate_tokens(tokenizer, [ans_clean], expect_leading_space=expect_space):
                forbidden_ids.add(rc["token_id"])
        for ew in excl_list:
            for rc in resolve_candidate_tokens(tokenizer, [ew], expect_leading_space=expect_space):
                forbidden_ids.add(rc["token_id"])

        raw_reply, formatted_chat = _generate_chat_reply(model, tokenizer, messages, max_tokens=36)

        # Parsowanie listy po przecinkach / średnikach / nowych liniach
        raw_parts = re.split(r"[,;\n]+", raw_reply)
        picked_words: List[str] = []
        picked_resolved: List[Dict[str, Any]] = []

        for part in raw_parts:
            cand = _clean_candidate_word(part)
            if not cand or cand.lower() in excl_lower:
                continue
            resolved = resolve_candidate_tokens(
                tokenizer, [cand], expect_leading_space=expect_space
            )
            if not resolved:
                continue
            r_info = resolved[0]
            if r_info["token_id"] in forbidden_ids:
                continue
            forbidden_ids.add(r_info["token_id"])
            excl_lower.add(cand.lower())
            picked_words.append(cand)
            picked_resolved.append(r_info)
            if len(picked_words) >= count:
                break

        # Awaryjny fallback (np. gdy krótki mock model w testach nie zna ChatML lub zwrócił <2 unikalne rdzenie):
        # dobieramy najsilniejszych konkurentów bezpośrednio z rozkładu logitów ostatniej warstwy dla promptu
        if len(picked_words) < count:
            inner = getattr(tokenizer, "_tokenizer", tokenizer)
            try:
                p_ids = list(inner.encode(prompt_clean, add_special_tokens=False))
            except TypeError:
                p_ids = list(tokenizer.encode(prompt_clean))
            bos_id = getattr(tokenizer, "bos_token_id", None)
            if bos_id is not None and (not p_ids or p_ids[0] != bos_id):
                p_ids = [int(bos_id)] + p_ids
            logits = model(mx.array([p_ids], dtype=mx.int32))[0, -1, :].astype(mx.float32)
            top_indices = mx.argsort(-logits)[:30].tolist()
            for tid in top_indices:
                tid = int(tid)
                if tid in forbidden_ids:
                    continue
                raw_t = get_raw_token(tokenizer, tid)
                if raw_t.startswith("<") or not any(ch.isalnum() for ch in raw_t):
                    continue
                clean_fallback = raw_t.lstrip("▁Ġ ").strip()
                if not clean_fallback or clean_fallback.lower() in excl_lower:
                    continue
                res_fb = resolve_candidate_tokens(
                    tokenizer, [clean_fallback], expect_leading_space=expect_space
                )
                if not res_fb or res_fb[0]["token_id"] in forbidden_ids:
                    continue
                forbidden_ids.add(res_fb[0]["token_id"])
                excl_lower.add(clean_fallback.lower())
                picked_words.append(clean_fallback)
                picked_resolved.append(res_fb[0])
                if len(picked_words) >= count:
                    break

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "distractors": picked_words[:count],
        "resolved": picked_resolved[:count],
        "answer_word": ans_clean,
        "raw_model_reply": raw_reply,
        "instruct_prompt": formatted_chat,
        "suggest_ms": elapsed_ms,
    }
