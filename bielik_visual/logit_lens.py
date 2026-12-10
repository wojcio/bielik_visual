"""Silnik edukacyjny Logit Lens oparty bezpośrednio o mlx i mlx-lm dla modelu Bielik."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np

from .got_graph import build_logit_lens_got_graph
from .model_manager import BielikModelManager
from .model_manager import manager as default_manager
from .token_fmt import describe_token, get_raw_token, resolve_candidate_tokens

MAX_PROMPT_TOKENS = 128
MAX_NEW_TOKENS_LIMIT = 20
MAX_TOP_K = 15

DEFAULT_CONCISE_SYSTEM_PROMPT = (
    "Odpowiadaj wyłącznie samą nazwą lub krótkim hasłem (1–3 słowa w mianowniku), "
    "bez powtarzania treści pytania, bez wstępu i bez pełnych zdań."
)

QUESTION_STARTERS = {
    "odpowiedz",
    "podaj",
    "wymień",
    "wskaż",
    "napisz",
    "nazwij",
    "określ",
    "wyjaśnij",
    "jak",
    "jaka",
    "jaki",
    "jakie",
    "kto",
    "co",
    "gdzie",
    "kiedy",
    "ile",
    "który",
    "która",
    "które",
    "czy",
    "czym",
    "kogo",
    "komu",
    "dlaczego",
}

COMPLETION_CUES = {
    "jest",
    "są",
    "był",
    "była",
    "było",
    "byli",
    "to",
    "wynosi",
    "dokładnie",
    "równy",
    "równa",
    "napisał",
    "napisała",
    "stworzył",
    "odkrył",
    "kupiłem",
    "kupiłam",
    "poszedłem",
    "ma",
    "mają",
    "mówi",
    "brzmi",
    "nazywa",
    "oznacza",
}


def detect_effective_chat_mode(prompt: str, prompt_mode: str, use_chat_template: bool) -> bool:
    """Rozstrzyga czy użyć zwięzłego szablonu ChatML (dla pytań, poleceń i haseł bez czasownika),
    czy surowego dopełniania tekstu (dla niedokończonych zdań typu 'Stolicą Polski jest')."""
    mode = (prompt_mode or "").strip().lower()
    if mode == "chat":
        return True
    if mode == "raw":
        return False
    if mode != "auto":
        return bool(use_chat_template)

    if use_chat_template:
        return True

    txt = (prompt or "").strip()
    if not txt:
        return False
    if "?" in txt:
        return True

    # Niedokończony prefiks typu 'KRAK-' lub '2 + 2 =' to zawsze surowe dopełnienie
    if txt.endswith(("-", "=", "+", "*", "/")):
        return False

    words = [w.strip(".,;:!()\"„”'") for w in txt.lower().split()]
    words = [w for w in words if w]
    if not words:
        return False

    if words[0] in QUESTION_STARTERS:
        return True

    # Krótkie hasło rzeczownikowe bez żadnego czasownika/łącznika dopełnienia (np. 'Polska rasa psa')
    if len(words) <= 5 and not any(w in COMPLETION_CUES for w in words) and ":" not in txt:
        return True

    return False


@dataclass
class LogitLensOptions:
    prompt: str
    use_chat_template: bool = False
    prompt_mode: str = "auto"  # auto | raw | chat
    system_prompt: str = ""
    add_bos: bool = True
    top_k: int = 5
    max_new_tokens: int = 8
    apply_final_norm: bool = True
    candidates: Optional[List[str]] = None
    model_path: Optional[str] = None


def _project_to_logits(model: Any, h_state: mx.array, apply_final_norm: bool = True) -> mx.array:
    """Rzutuje ukrytą reprezentację h_state -> logity słownika przez końcowe RMSNorm i lm_head."""
    backbone = getattr(model, "model", model)
    x = backbone.norm(h_state) if (apply_final_norm and hasattr(backbone, "norm")) else h_state
    tie = getattr(getattr(model, "args", None), "tie_word_embeddings", False)
    if tie or not hasattr(model, "lm_head"):
        logits = backbone.embed_tokens.as_linear(x)
    else:
        logits = model.lm_head(x)
    return logits.astype(mx.float32)


def _create_causal_masks(backbone: Any, h: mx.array) -> tuple[Any, Any]:
    """Tworzy maski przyczynowe identycznie jak LlamaModel.__call__ w mlx-lm."""
    from mlx_lm.models.base import create_attention_mask

    fa_mask = create_attention_mask(h, None)
    swa_mask = None
    if getattr(backbone, "swa_idx", None) is not None:
        swa_mask = create_attention_mask(
            h, None, window_size=getattr(backbone, "sliding_window", None)
        )
    return fa_mask, swa_mask


def _run_attention_with_focus_weights(
    attn: Any,
    normed_x: mx.array,
    mask: Any,
    focus_pos: int,
    prompt_len: int,
) -> tuple[mx.array, Optional[mx.array], Optional[mx.array]]:
    """Wykonuje pod-warstwę Attention modelu Llama identycznie z mlx_lm.models.llama.Attention,
    zwracając dodatkowo wektor surowych wag Softmax (α) oraz wag efektywnych (α · ‖V‖₂)
    z pozycji decyzyjnej `focus_pos` do wszystkich tokenów wejściowych `0..prompt_len-1`."""
    if not (
        hasattr(attn, "q_proj")
        and hasattr(attn, "k_proj")
        and hasattr(attn, "v_proj")
        and hasattr(attn, "o_proj")
        and hasattr(attn, "rope")
    ):
        return attn(normed_x, mask, cache=None), None, None

    from mlx_lm.models.base import scaled_dot_product_attention

    bsz, seq_l, _ = normed_x.shape
    queries = attn.q_proj(normed_x)
    keys = attn.k_proj(normed_x)
    values = attn.v_proj(normed_x)

    queries = queries.reshape(bsz, seq_l, attn.n_heads, -1).transpose(0, 2, 1, 3)
    keys = keys.reshape(bsz, seq_l, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    values = values.reshape(bsz, seq_l, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

    queries = attn.rope(queries)
    keys = attn.rope(keys)

    output = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=attn.scale, mask=mask
    )
    output = output.transpose(0, 2, 1, 3).reshape(bsz, seq_l, -1)
    r_attn = attn.o_proj(output)

    # Wagi uwagi na wierszu focus_pos względem tokenów promptu (0 .. prompt_len - 1)
    q_f = queries[0, :, focus_pos : focus_pos + 1, :].astype(mx.float32)  # (H, 1, Dh)
    k_p = keys[0, :, :prompt_len, :].astype(mx.float32)  # (H_kv, P, Dh)
    v_p = values[0, :, :prompt_len, :].astype(mx.float32)  # (H_kv, P, Dh)

    repeats = max(1, int(attn.n_heads) // max(1, int(attn.n_kv_heads)))
    if repeats > 1:
        k_p = mx.repeat(k_p, repeats, axis=0)
    scores = (q_f @ k_p.transpose(0, 2, 1))[:, 0, :] * float(attn.scale)  # (H, P)
    alpha = mx.softmax(scores, axis=-1)  # (H, P)

    v_norm = mx.sqrt(mx.sum(v_p * v_p, axis=-1))  # (H_kv, P)
    if repeats > 1:
        v_norm = mx.repeat(v_norm, repeats, axis=0)

    raw_mean = mx.mean(alpha, axis=0)  # (P,)
    eff_unnorm = mx.mean(alpha * v_norm, axis=0)  # (P,)
    eff_norm = eff_unnorm / mx.maximum(mx.sum(eff_unnorm), 1e-8)
    return r_attn, raw_mean, eff_norm


def _prepare_token_ids(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool,
    system_prompt: str,
    add_bos: bool,
) -> tuple[List[int], str]:
    """Zamienia prompt na listę ID tokenów z opcjonalnym szablonem ChatML Bielika."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)

    if use_chat_template and hasattr(inner, "apply_chat_template"):
        sys_text = system_prompt.strip() or DEFAULT_CONCISE_SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": prompt},
        ]
        formatted_text = inner.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Szablon ChatML Bielika zaczyna się już od {{bos_token}} (<s>)
        try:
            token_ids = list(inner.encode(formatted_text, add_special_tokens=False))
        except TypeError:
            token_ids = list(tokenizer.encode(formatted_text))
        return token_ids, formatted_text

    try:
        token_ids = list(inner.encode(prompt, add_special_tokens=False))
    except TypeError:
        token_ids = list(tokenizer.encode(prompt))

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if add_bos and bos_id is not None:
        if not token_ids or token_ids[0] != bos_id:
            token_ids = [int(bos_id)] + token_ids
    elif not add_bos and bos_id is not None and token_ids and token_ids[0] == bos_id:
        token_ids = token_ids[1:]

    return token_ids, prompt


def _greedy_continuation(
    model: Any,
    tokenizer: Any,
    prompt_ids: List[int],
    max_new_tokens: int,
) -> List[int]:
    """Generuje deterministycznie (greedy, T=0) do N kolejnych tokenów w mlx."""
    if max_new_tokens <= 0:
        return []

    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
    eos_single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_single, int):
        eos_ids.add(eos_single)

    cache = model.make_cache() if hasattr(model, "make_cache") else None
    generated: List[int] = []

    def _should_stop_token(tok_id: int, already_have_content: bool) -> bool:
        if tok_id in eos_ids:
            return True
        raw_t = get_raw_token(tokenizer, tok_id)
        if raw_t in {"<0x0A>", "\n", "Ċ", "</s>", "<|im_end|>"}:
            return already_have_content
        if already_have_content and raw_t in {".", "!", "?", ";"}:
            return True
        return False

    if cache is not None:
        inp = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(inp, cache=cache)
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        for _ in range(max_new_tokens):
            if _should_stop_token(next_tok, len(generated) > 0):
                break
            generated.append(next_tok)
            if next_tok in eos_ids:
                break
            inp = mx.array([[next_tok]], dtype=mx.int32)
            logits = model(inp, cache=cache)
            next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    else:
        seq = list(prompt_ids)
        for _ in range(max_new_tokens):
            inp = mx.array([seq], dtype=mx.int32)
            logits = model(inp)
            next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            if _should_stop_token(next_tok, len(generated) > 0):
                break
            generated.append(next_tok)
            seq.append(next_tok)
            if next_tok in eos_ids:
                break

    return generated


def _extract_full_answer_word(
    tokenizer: Any,
    peek_ids: List[int],
    allow_multi_word: bool = False,
) -> str:
    """Składa pełne słowo (w trybie Raw) lub krótkie hasło 1–3 wyrazowe (w trybie ChatML)
    z wygenerowanych sub-tokenów SentencePiece, bez ucinania długich słów typu 'Owczarek podhalański'."""
    if not peek_ids:
        return ""

    if allow_multi_word:
        kept: List[int] = []
        for tid in peek_ids:
            raw = get_raw_token(tokenizer, tid)
            if raw.startswith("<") and raw.endswith(">"):
                break
            if raw in {"\n", "Ċ", ".", "!", "?", ";", ":"}:
                break
            kept.append(tid)
        text = tokenizer.decode(kept).strip().strip(".,;:!?\"'()[]{}")
        words = text.split()
        return " ".join(words[:4]) if words else ""

    word_ids: List[int] = []
    started = False
    for tid in peek_ids:
        raw = get_raw_token(tokenizer, tid)
        if raw.startswith("<") and raw.endswith(">"):
            if not started:
                continue
            break
        # Pomiń ewentualny wiodący przecinek/spację zanim zacznie się właściwe słowo
        stripped = raw.lstrip("▁Ġ ")
        if not started:
            if not stripped or not any(ch.isalnum() for ch in stripped):
                continue
            word_ids.append(tid)
            started = True
            continue

        # Kolejny sub-token należy do tego samego słowa tylko jeśli NIE zaczyna się od spacji ('▁'/'Ġ')
        if raw.startswith(("▁", "Ġ", " ", "\n", "\t")):
            break
        if not all(ch.isalnum() for ch in raw):
            break
        word_ids.append(tid)

    if not word_ids:
        return ""
    decoded = tokenizer.decode(word_ids).strip()
    return decoded.strip(".,;:!?\"'()[]{}")


def analyze_logit_lens(
    options: LogitLensOptions,
    mgr: Optional[BielikModelManager] = None,
) -> Dict[str, Any]:
    """Przeprowadza pełną wielowarstwową analizę Logit Lens na modelu Bielik (mlx-lm).

    Zwraca kompletną strukturę JSON gotową do wizualizacji i archiwizacji w SQLite:
      - metadane tokenów wejściowych i wygenerowanej kontynuacji,
      - macierz Logit Lens dla warstwy Embedding (0) oraz wszystkich warstw Transformera (1..L):
        * top-K predykowanych tokenów z prawdopodobieństwami i logitami,
        * entropię Shannona H(P_l) w bitach,
        * dywergencję Kullbacka-Leiblera D_KL(P_L || P_l) względem ostatniej warstwy,
        * rangę (1..V) i prawdopodobieństwo finalnego tokenu modelu w każdej warstwie,
      - dekompozycję strumienia rezydualnego na pod-warstwy Self-Attention vs MLP (SwiGLU)
        dla kluczowej pozycji predykcyjnej (ostatniego tokenu promptu),
      - wyścig prawdopodobieństw i rang wskazanych przez użytkownika kandydatów po warstwach.
    """
    prompt_clean = (options.prompt or "").strip()
    if not prompt_clean:
        raise ValueError("Prompt nie może być pusty.")

    top_k = max(1, min(int(options.top_k), MAX_TOP_K))
    max_new = max(0, min(int(options.max_new_tokens), MAX_NEW_TOKENS_LIMIT))
    effective_chat = detect_effective_chat_mode(
        options.prompt, options.prompt_mode, options.use_chat_template
    )
    target_mgr = mgr or default_manager

    t_start = time.perf_counter()
    with target_mgr.lock:
        model, tokenizer = target_mgr.ensure_loaded(options.model_path)
        t_after_load = time.perf_counter()

        prompt_ids, formatted_prompt = _prepare_token_ids(
            tokenizer=tokenizer,
            prompt=prompt_clean,
            use_chat_template=effective_chat,
            system_prompt=options.system_prompt,
            add_bos=options.add_bos,
        )

        if not prompt_ids:
            raise ValueError("Tokenizer zwrócił pustą sekwencję tokenów dla podanego tekstu.")

        truncated = False
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            prompt_ids = prompt_ids[-MAX_PROMPT_TOKENS:]
            truncated = True

        prompt_len = len(prompt_ids)
        focus_pos = prompt_len - 1  # Ostatni token promptu — główne miejsce predykcji następnego słowa

        # Podglądamy do 12 sub-tokenów, aby zawsze zrekonstruować pełną odpowiedź (np. 'Owczarek podhalański' = 9 tokenów)
        peek_count = max(max_new, 12)
        peek_ids = _greedy_continuation(model, tokenizer, prompt_ids, peek_count)
        generated_ids = peek_ids[:max_new]
        answer_word = _extract_full_answer_word(
            tokenizer, peek_ids, allow_multi_word=effective_chat
        )
        full_generated_preview = tokenizer.decode(peek_ids).strip() if peek_ids else ""
        all_ids = prompt_ids + generated_ids
        seq_len = len(all_ids)

        inputs = mx.array([all_ids], dtype=mx.int32)
        backbone = getattr(model, "model", model)
        layers = list(getattr(backbone, "layers", getattr(model, "layers", [])))
        num_layers = len(layers)
        vocab_size = int(getattr(backbone, "vocab_size", getattr(model.args, "vocab_size", 32128)))
        max_entropy_bits = round(math.log2(max(vocab_size, 2)), 3)

        # Krok 1: Przejście w przód (Forward Pass) z rejestracją strumienia rezydualnego
        h = backbone.embed_tokens(inputs)  # (1, seq_len, hidden_size)
        fa_mask, swa_mask = _create_causal_masks(backbone, h)

        hidden_states: List[mx.array] = [h]  # indeks 0 = Embedding, 1..num_layers = po blokach Transformera
        mid_attn_focus_states: List[mx.array] = []  # stan po Self-Attention (przed MLP) na pozycji focus_pos
        attn_raw_rows_mx: List[mx.array] = []
        attn_eff_rows_mx: List[mx.array] = []
        layer_geometry: List[Dict[str, float]] = [
            {
                "layer_idx": 0,
                "resid_norm": float(mx.sqrt(mx.sum(h[0, focus_pos].astype(mx.float32) ** 2)).item()),
                "attn_norm": 0.0,
                "mlp_norm": 0.0,
                "cosine_prev": 1.0,
            }
        ]

        for l_idx, layer in enumerate(layers, start=1):
            mask = swa_mask if getattr(layer, "use_sliding", False) else fa_mask
            h_in = h
            raw_w_row = None
            eff_w_row = None
            if (
                hasattr(layer, "self_attn")
                and hasattr(layer, "mlp")
                and hasattr(layer, "input_layernorm")
                and hasattr(layer, "post_attention_layernorm")
            ):
                r_attn, raw_w_row, eff_w_row = _run_attention_with_focus_weights(
                    layer.self_attn,
                    layer.input_layernorm(h_in),
                    mask,
                    focus_pos=focus_pos,
                    prompt_len=prompt_len,
                )
                h_mid = h_in + r_attn
                r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
                h_out = h_mid + r_mlp
            else:
                h_out = layer(h_in, mask, cache=None)
                r_attn = mx.zeros_like(h_out)
                r_mlp = h_out - h_in
                h_mid = h_in

            if raw_w_row is None or eff_w_row is None:
                uniform_w = mx.full((prompt_len,), 1.0 / max(1, prompt_len), dtype=mx.float32)
                raw_w_row = uniform_w
                eff_w_row = uniform_w

            attn_raw_rows_mx.append(raw_w_row)
            attn_eff_rows_mx.append(eff_w_row)

            # Wymuszamy ewaluację co kilka warstw, aby graf obliczeniowy MLX pozostał płytki i szybki
            if l_idx % 8 == 0 or l_idx == num_layers:
                mx.eval(h_out, h_mid, raw_w_row, eff_w_row)

            hidden_states.append(h_out)
            mid_attn_focus_states.append(h_mid[:, focus_pos : focus_pos + 1, :])

            # Statystyki geometryczne strumienia rezydualnego na pozycji predykcyjnej (focus_pos)
            v_in = h_in[0, focus_pos].astype(mx.float32)
            v_out = h_out[0, focus_pos].astype(mx.float32)
            v_attn = r_attn[0, focus_pos].astype(mx.float32)
            v_mlp = r_mlp[0, focus_pos].astype(mx.float32)

            in_norm = mx.sqrt(mx.sum(v_in * v_in))
            out_norm = mx.sqrt(mx.sum(v_out * v_out))
            attn_norm = mx.sqrt(mx.sum(v_attn * v_attn))
            mlp_norm = mx.sqrt(mx.sum(v_mlp * v_mlp))
            cos_sim = mx.sum(v_in * v_out) / mx.maximum(in_norm * out_norm, 1e-8)
            mx.eval(out_norm, attn_norm, mlp_norm, cos_sim)

            layer_geometry.append(
                {
                    "layer_idx": l_idx,
                    "resid_norm": round(float(out_norm.item()), 3),
                    "attn_norm": round(float(attn_norm.item()), 3),
                    "mlp_norm": round(float(mlp_norm.item()), 3),
                    "cosine_prev": round(float(cos_sim.item()), 5),
                }
            )
            h = h_out

        # Krok 2: Rozkład referencyjny z ostatniej warstwy L (zawsze z finalnym normem dla prawdy referencyjnej modelu)
        final_true_logits = _project_to_logits(model, hidden_states[-1], apply_final_norm=True)[0]  # (T, V)
        final_log_probs = final_true_logits - mx.logsumexp(final_true_logits, axis=-1, keepdims=True)
        final_probs = mx.exp(final_log_probs)
        final_top1_ids = mx.argmax(final_true_logits, axis=-1)  # (T,)
        mx.eval(final_log_probs, final_probs, final_top1_ids)

        final_top1_ids_list = [int(x) for x in final_top1_ids.tolist()]
        focus_winner_id = final_top1_ids_list[focus_pos]

        # Kandydaci do śledzenia ("wyścig tokenów" na focus_pos)
        winner_desc = describe_token(tokenizer, focus_winner_id)
        raw_candidates = list(options.candidates or [])
        resolved_candidates = resolve_candidate_tokens(
            tokenizer, raw_candidates, expect_leading_space=bool(winner_desc["has_space"])
        )
        # Upewnijmy się, że zwycięzca modelu jest zawsze na pierwszym miejscu listy śledzonych kandydatów
        winner_label_word = answer_word or winner_desc["display"]
        tracked_tokens: List[Dict[str, Any]] = [
            {
                "query": f"★ Odpowiedź modelu: {winner_label_word} ({winner_desc['display']})",
                "token_id": focus_winner_id,
                "raw": winner_desc["raw"],
                "display": winner_desc["display"],
                "full_subwords": [winner_desc["raw"]],
                "is_multi_token": False,
                "is_winner": True,
            }
        ]
        seen_tracked = {focus_winner_id}
        for rc in resolved_candidates:
            if rc["token_id"] not in seen_tracked:
                rc_copy = dict(rc)
                rc_copy["is_winner"] = False
                tracked_tokens.append(rc_copy)
                seen_tracked.add(rc["token_id"])
            else:
                # Uzupełnij informację, że zwycięzca pokrywa się z kandydatem użytkownika
                tracked_tokens[0]["query"] = f"★ {rc['query']} ({winner_desc['display']})"
                tracked_tokens[0]["full_subwords"] = rc["full_subwords"]
                tracked_tokens[0]["is_multi_token"] = rc["is_multi_token"]

        tracked_ids = [t["token_id"] for t in tracked_tokens]
        tracked_trajectories: Dict[int, Dict[str, List[float]]] = {
            tid: {"probs": [], "logits": [], "ranks": []} for tid in tracked_ids
        }

        # Krok 3: Projekcja Logit Lens dla wszystkich stanów (0..num_layers) w porcjach (niskie zużycie RAM)
        inv_ln2 = 1.0 / math.log(2.0)
        pos_indices = mx.arange(seq_len)
        layers_output: List[Dict[str, Any]] = []

        # Cache opisów tokenów, aby nie dekodować wielokrotnie tych samych ID (np. częstych spójników)
        token_desc_cache: Dict[int, Dict[str, Any]] = {}

        def cached_token_desc(tid: int) -> Dict[str, Any]:
            if tid not in token_desc_cache:
                token_desc_cache[tid] = describe_token(tokenizer, tid)
            return token_desc_cache[tid]

        chunk_size = 6
        total_states = len(hidden_states)
        for start_idx in range(0, total_states, chunk_size):
            end_idx = min(start_idx + chunk_size, total_states)
            h_chunk = mx.concatenate(hidden_states[start_idx:end_idx], axis=0)  # (C, T, D)
            logits_chunk = _project_to_logits(
                model, h_chunk, apply_final_norm=options.apply_final_norm
            )  # (C, T, V)
            log_probs_chunk = logits_chunk - mx.logsumexp(logits_chunk, axis=-1, keepdims=True)
            probs_chunk = mx.exp(log_probs_chunk)

            # Entropia Shannona w bitach: (C, T)
            entropy_terms = mx.where(probs_chunk > 0, probs_chunk * (log_probs_chunk * inv_ln2), 0.0)
            entropy_chunk = -mx.sum(entropy_terms, axis=-1)

            # Dywergencja KL D_KL(P_final || P_layer) w bitach: (C, T)
            kl_terms = mx.where(
                final_probs[None, :, :] > 0,
                final_probs[None, :, :] * ((final_log_probs[None, :, :] - log_probs_chunk) * inv_ln2),
                0.0,
            )
            kl_bits_chunk = mx.sum(kl_terms, axis=-1)

            # Ranga i prawdopodobieństwo finalnego zwycięzcy danej kolumny (C, T)
            target_logits = logits_chunk[:, pos_indices, final_top1_ids]  # (C, T)
            target_probs = probs_chunk[:, pos_indices, final_top1_ids]  # (C, T)
            target_ranks = mx.sum(logits_chunk > target_logits[:, :, None], axis=-1) + 1  # (C, T)

            # Top-K tokenów na każdej pozycji (C, T, top_k)
            part_idx = mx.argpartition(-logits_chunk, kth=min(top_k - 1, vocab_size - 1), axis=-1)[
                ..., :top_k
            ]
            part_logits = mx.take_along_axis(logits_chunk, part_idx, axis=-1)
            order_in_k = mx.argsort(-part_logits, axis=-1)
            topk_ids_mx = mx.take_along_axis(part_idx, order_in_k, axis=-1)
            topk_logits_mx = mx.take_along_axis(part_logits, order_in_k, axis=-1)
            topk_probs_mx = mx.take_along_axis(
                mx.take_along_axis(probs_chunk, part_idx, axis=-1), order_in_k, axis=-1
            )

            # Śledzeni kandydaci na pozycji focus_pos (C, num_tracked)
            focus_logits_chunk = logits_chunk[:, focus_pos, :]  # (C, V)
            focus_probs_chunk = probs_chunk[:, focus_pos, :]  # (C, V)
            tracked_ids_mx = mx.array(tracked_ids, dtype=mx.int32)
            cand_logits_mx = mx.take(focus_logits_chunk, tracked_ids_mx, axis=-1)  # (C, M)
            cand_probs_mx = mx.take(focus_probs_chunk, tracked_ids_mx, axis=-1)  # (C, M)
            cand_ranks_mx = (
                mx.sum(focus_logits_chunk[:, None, :] > cand_logits_mx[:, :, None], axis=-1) + 1
            )  # (C, M)

            mx.eval(
                entropy_chunk,
                kl_bits_chunk,
                target_probs,
                target_ranks,
                topk_ids_mx,
                topk_logits_mx,
                topk_probs_mx,
                cand_logits_mx,
                cand_probs_mx,
                cand_ranks_mx,
            )

            entropy_np = np.asarray(entropy_chunk)
            kl_np = np.asarray(kl_bits_chunk)
            t_probs_np = np.asarray(target_probs)
            t_ranks_np = np.asarray(target_ranks)
            topk_ids_np = np.asarray(topk_ids_mx)
            topk_logits_np = np.asarray(topk_logits_mx)
            topk_probs_np = np.asarray(topk_probs_mx)
            cand_logits_np = np.asarray(cand_logits_mx)
            cand_probs_np = np.asarray(cand_probs_mx)
            cand_ranks_np = np.asarray(cand_ranks_mx)

            for local_i, state_idx in enumerate(range(start_idx, end_idx)):
                for m_idx, tid in enumerate(tracked_ids):
                    tracked_trajectories[tid]["logits"].append(
                        round(float(cand_logits_np[local_i, m_idx]), 3)
                    )
                    tracked_trajectories[tid]["probs"].append(
                        round(float(cand_probs_np[local_i, m_idx]), 6)
                    )
                    tracked_trajectories[tid]["ranks"].append(int(cand_ranks_np[local_i, m_idx]))

                cells: List[Dict[str, Any]] = []
                for pos in range(seq_len):
                    top_list: List[Dict[str, Any]] = []
                    for k_i in range(top_k):
                        tok_id = int(topk_ids_np[local_i, pos, k_i])
                        tdesc = cached_token_desc(tok_id)
                        top_list.append(
                            {
                                "token_id": tok_id,
                                "display": tdesc["display"],
                                "raw": tdesc["raw"],
                                "prob": round(float(topk_probs_np[local_i, pos, k_i]), 5),
                                "logit": round(float(topk_logits_np[local_i, pos, k_i]), 3),
                            }
                        )

                    top1_id = top_list[0]["token_id"]
                    cells.append(
                        {
                            "pos": pos,
                            "top1_id": top1_id,
                            "top1_display": top_list[0]["display"],
                            "top1_prob": top_list[0]["prob"],
                            "top1_logit": top_list[0]["logit"],
                            "matches_final": top1_id == final_top1_ids_list[pos],
                            "final_token_prob": round(float(t_probs_np[local_i, pos]), 5),
                            "final_token_rank": int(t_ranks_np[local_i, pos]),
                            "entropy_bits": round(max(0.0, float(entropy_np[local_i, pos])), 3),
                            "kl_to_final_bits": round(max(0.0, float(kl_np[local_i, pos])), 3),
                            "top_k": top_list,
                        }
                    )

                layer_label = "Emb (0)" if state_idx == 0 else f"L{state_idx:02d}"
                layers_output.append(
                    {
                        "layer_idx": state_idx,
                        "label": layer_label,
                        "is_embedding": state_idx == 0,
                        "is_final": state_idx == num_layers,
                        "geometry": layer_geometry[state_idx],
                        "cells": cells,
                    }
                )

        # Krok 4: Dekompozycja pod-warstw Self-Attention vs MLP (SwiGLU) na pozycji focus_pos
        sublayer_decomposition: List[Dict[str, Any]] = []
        if mid_attn_focus_states:
            mid_stack = mx.concatenate(mid_attn_focus_states, axis=0)  # (L, 1, D)
            mid_logits = _project_to_logits(
                model, mid_stack, apply_final_norm=options.apply_final_norm
            )[:, 0, :]  # (L, V)
            mid_log_probs = mid_logits - mx.logsumexp(mid_logits, axis=-1, keepdims=True)
            mid_probs = mx.exp(mid_log_probs)
            mid_top1_ids = mx.argmax(mid_logits, axis=-1)
            mid_top1_probs = mx.max(mid_probs, axis=-1)
            mid_winner_logits = mid_logits[:, focus_winner_id]
            mid_winner_probs = mid_probs[:, focus_winner_id]
            mx.eval(mid_top1_ids, mid_top1_probs, mid_winner_logits, mid_winner_probs)

            mid_top1_ids_list = [int(x) for x in mid_top1_ids.tolist()]
            mid_top1_probs_np = np.asarray(mid_top1_probs)
            mid_w_logits_np = np.asarray(mid_winner_logits)
            mid_w_probs_np = np.asarray(mid_winner_probs)

            winner_logits_by_state = tracked_trajectories[focus_winner_id]["logits"]
            winner_probs_by_state = tracked_trajectories[focus_winner_id]["probs"]

            for i in range(num_layers):
                l_num = i + 1
                prev_w_logit = winner_logits_by_state[l_num - 1]
                after_attn_w_logit = float(mid_w_logits_np[i])
                after_mlp_w_logit = winner_logits_by_state[l_num]

                prev_w_prob = winner_probs_by_state[l_num - 1]
                after_attn_w_prob = float(mid_w_probs_np[i])
                after_mlp_w_prob = winner_probs_by_state[l_num]

                attn_top_desc = cached_token_desc(mid_top1_ids_list[i])
                mlp_top_cell = layers_output[l_num]["cells"][focus_pos]

                sublayer_decomposition.append(
                    {
                        "layer_idx": l_num,
                        "label": f"L{l_num:02d}",
                        "after_attn_top1": attn_top_desc["display"],
                        "after_attn_top1_prob": round(float(mid_top1_probs_np[i]), 5),
                        "after_mlp_top1": mlp_top_cell["top1_display"],
                        "after_mlp_top1_prob": mlp_top_cell["top1_prob"],
                        "attn_logit_delta": round(after_attn_w_logit - prev_w_logit, 3),
                        "mlp_logit_delta": round(after_mlp_w_logit - after_attn_w_logit, 3),
                        "attn_prob_delta": round(after_attn_w_prob - prev_w_prob, 5),
                        "mlp_prob_delta": round(after_mlp_w_prob - after_attn_w_prob, 5),
                        "attn_norm": layer_geometry[l_num]["attn_norm"],
                        "mlp_norm": layer_geometry[l_num]["mlp_norm"],
                    }
                )

        # Opisy kolumn (tokenów wejściowych + wygenerowanych) oraz prawdy końcowej warstwy
        tokens_meta: List[Dict[str, Any]] = []
        for pos, tid in enumerate(all_ids):
            tdesc = cached_token_desc(tid)
            f_desc = cached_token_desc(final_top1_ids_list[pos])
            # Pierwsza warstwa, od której token jest już nieprzerwanie zgody z finalną decyzją modelu
            crystallized_at = num_layers
            for rev_l in range(num_layers, -1, -1):
                if layers_output[rev_l]["cells"][pos]["matches_final"]:
                    crystallized_at = rev_l
                else:
                    break

            tokens_meta.append(
                {
                    "pos": pos,
                    "token_id": tid,
                    "raw": tdesc["raw"],
                    "display": tdesc["display"],
                    "text": tdesc["text"],
                    "is_prompt": pos < prompt_len,
                    "is_focus": pos == focus_pos,
                    "is_generated": pos >= prompt_len,
                    "next_actual_token_id": all_ids[pos + 1] if pos + 1 < seq_len else None,
                    "next_actual_display": cached_token_desc(all_ids[pos + 1])["display"]
                    if pos + 1 < seq_len
                    else None,
                    "final_pred_id": final_top1_ids_list[pos],
                    "final_pred_display": f_desc["display"],
                    "final_pred_prob": layers_output[-1]["cells"][pos]["top1_prob"],
                    "crystallized_layer": crystallized_at,
                }
            )

        generated_text = tokenizer.decode(generated_ids) if generated_ids else ""

        for item in tracked_tokens:
            tid = item["token_id"]
            item["logits"] = tracked_trajectories[tid]["logits"]
            item["probs"] = tracked_trajectories[tid]["probs"]
            item["ranks"] = tracked_trajectories[tid]["ranks"]
            item["final_prob"] = tracked_trajectories[tid]["probs"][-1]
            item["final_rank"] = tracked_trajectories[tid]["ranks"][-1]

        if attn_raw_rows_mx:
            raw_stack = mx.stack(attn_raw_rows_mx, axis=0)
            eff_stack = mx.stack(attn_eff_rows_mx, axis=0)
            mx.eval(raw_stack, eff_stack)
            attn_raw_matrix = np.round(np.asarray(raw_stack), 5).tolist()
            attn_eff_matrix = np.round(np.asarray(eff_stack), 5).tolist()
        else:
            attn_raw_matrix = []
            attn_eff_matrix = []

        t_end = time.perf_counter()

    # Kluczowe wnioski edukacyjne wyliczane automatycznie dla wybranego promptu
    focus_crystallized = tokens_meta[focus_pos]["crystallized_layer"]
    max_attn_boost = (
        max(sublayer_decomposition, key=lambda r: r["attn_prob_delta"])
        if sublayer_decomposition
        else None
    )
    max_mlp_boost = (
        max(sublayer_decomposition, key=lambda r: r["mlp_prob_delta"])
        if sublayer_decomposition
        else None
    )

    summary = {
        "prompt": prompt_clean,
        "formatted_prompt": formatted_prompt,
        "use_chat_template": effective_chat,
        "prompt_mode": options.prompt_mode,
        "add_bos": options.add_bos,
        "apply_final_norm": options.apply_final_norm,
        "truncated_prompt": truncated,
        "num_layers": num_layers,
        "vocab_size": vocab_size,
        "max_entropy_bits": max_entropy_bits,
        "prompt_token_count": prompt_len,
        "generated_token_count": len(generated_ids),
        "total_token_count": seq_len,
        "focus_pos": focus_pos,
        "focus_input_token": tokens_meta[focus_pos]["display"],
        "answer_word": answer_word or winner_desc["display"].lstrip("·"),
        "full_generated_preview": full_generated_preview,
        "winner_token": winner_desc["display"],
        "winner_raw": winner_desc["raw"],
        "winner_token_id": focus_winner_id,
        "winner_final_prob": layers_output[-1]["cells"][focus_pos]["top1_prob"],
        "winner_final_entropy_bits": layers_output[-1]["cells"][focus_pos]["entropy_bits"],
        "crystallized_layer": focus_crystallized,
        "generated_text": generated_text,
        "load_ms": round((t_after_load - t_start) * 1000, 1),
        "compute_ms": round((t_end - t_after_load) * 1000, 1),
        "total_ms": round((t_end - t_start) * 1000, 1),
        "peak_attn_layer": max_attn_boost["label"] if max_attn_boost else None,
        "peak_attn_delta": round(max_attn_boost["attn_prob_delta"] * 100, 1) if max_attn_boost else 0.0,
        "peak_mlp_layer": max_mlp_boost["label"] if max_mlp_boost else None,
        "peak_mlp_delta": round(max_mlp_boost["mlp_prob_delta"] * 100, 1) if max_mlp_boost else 0.0,
    }

    got_graph = build_logit_lens_got_graph(
        tokens_meta=tokens_meta,
        layers_output=layers_output,
        tracked_candidates=tracked_tokens,
        sublayers_focus=sublayer_decomposition,
        attn_raw_matrix=attn_raw_matrix,
        attn_eff_matrix=attn_eff_matrix,
        summary=summary,
    )

    return {
        "summary": summary,
        "tokens": tokens_meta,
        "layers": layers_output,
        "tracked_candidates": tracked_tokens,
        "sublayers_focus": sublayer_decomposition,
        "got_graph": got_graph,
    }
