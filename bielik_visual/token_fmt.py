"""Narzędzia do czytelnego formatowania tokenów SentencePiece / BPE modelu Bielik."""

from __future__ import annotations

import re
from typing import Any, Dict, List

HEX_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def get_raw_token(tokenizer: Any, token_id: int) -> str:
    """Zwraca surowy zapis sub-tokenu ze słownika (np. '▁Wars', '<s>', '<0x0A>')."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    if hasattr(inner, "convert_ids_to_tokens"):
        raw = inner.convert_ids_to_tokens(int(token_id))
        if isinstance(raw, str):
            return raw
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return f"<id:{token_id}>"


def format_token_display(raw_token: str, decoded: str = "") -> str:
    """Buduje czytelną etykietę tokenu do siatki wizualizacji Logit Lens."""
    if not raw_token:
        return "∅"

    # Specjalne tokeny sterujące (BOS, EOS, ChatML)
    if raw_token in {"<s>", "</s>", "<unk>"} or (
        raw_token.startswith("<|") and raw_token.endswith("|>")
    ):
        return raw_token

    # Tokeny bajtowe UTF-8 SentencePiece np. <0x0A> -> ↵
    m = HEX_BYTE_RE.match(raw_token)
    if m:
        byte_val = int(m.group(1), 16)
        if byte_val == 0x0A:
            return "↵ (\\n)"
        if byte_val == 0x09:
            return "⇥ (\\t)"
        if byte_val == 0x20:
            return "␣"
        if 0x21 <= byte_val <= 0x7E:
            return chr(byte_val)
        return f"0x{m.group(1).upper()}"

    # SentencePiece używa '▁' (U+2581) na oznaczenie spacji poprzedzającej słowo
    text = raw_token
    text = text.replace("\n", "↵").replace("\r", "␍").replace("\t", "⇥")
    if text == "▁":
        return "␣"
    if text.startswith("▁"):
        return "·" + text[1:]
    # Tokenizery BPE oparte o GPT-2 używają 'Ġ' / 'Ċ'
    if text.startswith("Ġ"):
        return "·" + text[1:]
    if text == "Ċ":
        return "↵"
    return text or decoded or "∅"


def describe_token(tokenizer: Any, token_id: int) -> Dict[str, Any]:
    """Zwraca pełny opis pojedynczego tokenu (id, raw, display, text, has_leading_space)."""
    tid = int(token_id)
    raw = get_raw_token(tokenizer, tid)
    try:
        decoded = tokenizer.decode([tid])
    except Exception:
        decoded = ""
    has_space = raw.startswith(("▁", "Ġ", " "))
    return {
        "id": tid,
        "raw": raw,
        "display": format_token_display(raw, decoded),
        "text": (" " + decoded if has_space and decoded and not decoded.startswith(" ") else decoded),
        "has_space": has_space,
    }


def resolve_candidate_tokens(
    tokenizer: Any,
    candidates: List[str],
    expect_leading_space: bool = True,
) -> List[Dict[str, Any]]:
    """Mapuje listę słów/fraz kandydujących (np. ['Warszawa', 'Kraków']) na pierwsze sub-tokeny."""
    resolved: List[Dict[str, Any]] = []
    seen_ids = set()
    inner = getattr(tokenizer, "_tokenizer", tokenizer)

    dash_prefix_ids: List[int] = []
    if not expect_leading_space:
        try:
            dash_prefix_ids = list(inner.encode("-", add_special_tokens=False))
        except TypeError:
            dash_prefix_ids = []

    for item in candidates:
        word = item.strip()
        if not word:
            continue
        ids: List[int] = []
        if not expect_leading_space and dash_prefix_ids:
            try:
                pref_ids = list(inner.encode("-" + word, add_special_tokens=False))
                if len(pref_ids) > len(dash_prefix_ids) and pref_ids[: len(dash_prefix_ids)] == dash_prefix_ids:
                    ids = pref_ids[len(dash_prefix_ids) :]
            except TypeError:
                ids = []

        if not ids:
            try:
                # W Bieliku (SentencePiece z add_prefix_space=True) encode bez BOS zwraca sub-token z '▁'
                ids = list(inner.encode(word, add_special_tokens=False))
            except TypeError:
                ids = list(tokenizer.encode(word))
                bos_id = getattr(tokenizer, "bos_token_id", None)
                if bos_id is not None and ids and ids[0] == bos_id:
                    ids = ids[1:]

        if not ids:
            continue

        first_id = int(ids[0])
        if first_id in seen_ids:
            continue
        seen_ids.add(first_id)

        info = describe_token(tokenizer, first_id)
        all_pieces = [get_raw_token(tokenizer, i) for i in ids]
        resolved.append(
            {
                "query": word,
                "token_id": first_id,
                "raw": info["raw"],
                "display": info["display"],
                "full_subwords": all_pieces,
                "is_multi_token": len(ids) > 1,
            }
        )
    return resolved
