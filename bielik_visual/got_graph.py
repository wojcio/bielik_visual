"""Graf Przepływu Wag i Myśli (Graph of Thoughts × Matches Logit Lens).

Implementacja struktur grafowych wzorowana bezpośrednio na projekcie:
  ETH Zürich SPCL — Graph of Thoughts (`https://github.com/spcl/graph-of-thoughts`,
  Besta et al., "Graph of Thoughts: Solving Elaborate Problems with Large Language Models",
  AAAI 2024, licencja MIT):
    - `Thought` (stan pojedynczego węzła myśli, punktacja `score`, walidacja `valid`, selekcja `kept`),
    - `Operation` (`Generate`, `Aggregate`, `Score`, `KeepBestN`),
    - `GraphOfOperations` oraz serializacja `output_graph` (schemat Graph Reasoning State).

W `bielik_visual` graf operacji jest zasilany rzeczywistymi wagami uwagi (32 głowy × 50 warstw)
oraz trafieniami `Matches Logit Lens` wyekstrahowanymi z modelu Bielik-11B w `mlx-lm`.
"""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class OperationType(str, Enum):
    generate = "generate"
    aggregate = "aggregate"
    score = "score"
    keep_best_n = "keep_best_n"


class Thought:
    """Pojedyncza jednostka informacyjna (węzeł myśli) zgodna z `graph_of_thoughts/operations/thought.py`."""

    _ids: int = 0

    @classmethod
    def reset_ids(cls) -> None:
        cls._ids = 0

    def __init__(
        self,
        state: Optional[Dict[str, Any]] = None,
        parent_ids: Optional[List[int]] = None,
    ) -> None:
        self.id: int = Thought._ids
        Thought._ids += 1
        self.state: Dict[str, Any] = dict(state or {})
        self.parent_ids: List[int] = list(parent_ids or [])
        self._score: float = 0.0
        self.scored: bool = False
        self.valid: bool = True
        self.validated: bool = True
        self.kept: bool = True

    @classmethod
    def from_thought(cls, other: "Thought") -> "Thought":
        clone = cls(state=dict(other.state), parent_ids=[other.id])
        clone._score = other._score
        clone.scored = other.scored
        clone.valid = other.valid
        clone.validated = other.validated
        clone.kept = other.kept
        return clone

    @property
    def score(self) -> float:
        return self._score

    @score.setter
    def score(self, value: float) -> None:
        self._score = float(value)
        self.scored = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "parent_ids": self.parent_ids,
            "state": self.state,
            "score": round(self._score, 5),
            "scored": self.scored,
            "valid": self.valid,
            "validated": self.validated,
            "kept": self.kept,
        }


class Operation:
    """Bazowa klasa operacji w `GraphOfOperations` (`spcl/graph-of-thoughts`)."""

    _ids: int = 0

    @classmethod
    def reset_ids(cls) -> None:
        cls._ids = 0

    def __init__(self, op_type: OperationType, name: str = "") -> None:
        self.id: int = Operation._ids
        Operation._ids += 1
        self.operation_type: OperationType = op_type
        self.name: str = name or op_type.value
        self.predecessors: List["Operation"] = []
        self.successors: List["Operation"] = []
        self.thoughts: List[Thought] = []
        self.executed: bool = False

    def add_predecessor(self, op: "Operation") -> None:
        if op not in self.predecessors:
            self.predecessors.append(op)
        if self not in op.successors:
            op.successors.append(self)

    def get_previous_thoughts(self) -> List[Thought]:
        out: List[Thought] = []
        for pred in self.predecessors:
            out.extend(pred.get_thoughts())
        return out

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts


class Generate(Operation):
    """Operacja `Generate`: tworzy początkowe lub rozgałęzione węzły `Thought`."""

    def __init__(self, name: str = "Generate", num_branches: int = 1) -> None:
        super().__init__(OperationType.generate, name=name)
        self.num_branches = num_branches

    def execute_from_states(self, states: List[Dict[str, Any]]) -> List[Thought]:
        prev_ids = [t.id for t in self.get_previous_thoughts()]
        self.thoughts = [Thought(state=s, parent_ids=prev_ids) for s in states]
        self.executed = True
        return self.thoughts


class Aggregate(Operation):
    """Operacja `Aggregate`: łączy ważone sygnały z poprzednich węzłów w zintegrowane reprezentacje."""

    def __init__(self, name: str = "Aggregate") -> None:
        super().__init__(OperationType.aggregate, name=name)

    def execute_aggregation(self, aggregated_states: List[Dict[str, Any]]) -> List[Thought]:
        prev_ids = [t.id for t in self.get_previous_thoughts()]
        self.thoughts = []
        for st in aggregated_states:
            p_ids = st.get("source_thought_ids", prev_ids)
            t = Thought(state=st, parent_ids=p_ids)
            if "score" in st:
                t.score = float(st["score"])
            self.thoughts.append(t)
        self.executed = True
        return self.thoughts


class Score(Operation):
    """Operacja `Score`: przypisuje każdemu węzłowi `Thought` wynik jakościowy `score`."""

    def __init__(
        self,
        scoring_fn: Callable[[Thought], float],
        name: str = "Score",
    ) -> None:
        super().__init__(OperationType.score, name=name)
        self.scoring_fn = scoring_fn

    def execute(self) -> List[Thought]:
        self.thoughts = []
        for prev_t in self.get_previous_thoughts():
            cloned = Thought.from_thought(prev_t)
            cloned.score = self.scoring_fn(cloned)
            self.thoughts.append(cloned)
        self.executed = True
        return self.thoughts


class KeepBestN(Operation):
    """Operacja `KeepBestN`: sortuje myśli wg `score` i zachowuje `N` najlepszych gałęzi."""

    def __init__(self, n: int = 1, higher_is_better: bool = True, name: str = "KeepBestN") -> None:
        super().__init__(OperationType.keep_best_n, name=name)
        self.n = max(1, int(n))
        self.higher_is_better = higher_is_better
        self.all_evaluated: List[Thought] = []

    def execute(self) -> List[Thought]:
        prev = self.get_previous_thoughts()
        ordered = sorted(prev, key=lambda t: t.score, reverse=self.higher_is_better)
        self.thoughts = []
        self.all_evaluated = []
        for idx, t in enumerate(ordered):
            cloned = Thought.from_thought(t)
            cloned.kept = idx < self.n
            self.all_evaluated.append(cloned)
            if cloned.kept:
                self.thoughts.append(cloned)
        self.executed = True
        return self.thoughts


class GraphOfOperations:
    """Graf operacji (`GraphOfOperations` z `spcl/graph-of-thoughts`) z eksportem `output_graph`."""

    def __init__(self) -> None:
        self.operations: List[Operation] = []
        self.roots: List[Operation] = []

    def append_operation(self, operation: Operation) -> None:
        if self.operations:
            for leaf in [op for op in self.operations if not op.successors]:
                operation.add_predecessor(leaf)
        else:
            self.roots.append(operation)
        self.operations.append(operation)

    def add_operation(self, operation: Operation) -> None:
        if not operation.predecessors:
            self.roots.append(operation)
        self.operations.append(operation)

    def output_graph(self, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Serializuje przebieg dokładnie w konwencji `Controller.output_graph()` z `spcl/graph-of-thoughts`."""
        output: List[Dict[str, Any]] = []
        for op in self.operations:
            thoughts_for_dump = (
                op.all_evaluated if isinstance(op, KeepBestN) and op.all_evaluated else op.get_thoughts()
            )
            op_serialized: Dict[str, Any] = {
                "operation": op.operation_type.value,
                "operation_name": op.name,
                "operation_id": op.id,
                "predecessors": [p.id for p in op.predecessors],
                "successors": [s.id for s in op.successors],
                "thoughts": [t.state for t in thoughts_for_dump],
                "thought_ids": [t.id for t in thoughts_for_dump],
                "scores": [round(t.score, 5) for t in thoughts_for_dump],
                "validated": [t.validated for t in thoughts_for_dump],
                "validity": [t.valid for t in thoughts_for_dump],
                "kept": [t.kept for t in thoughts_for_dump],
            }
            output.append(op_serialized)
        if metadata:
            output.append({"metadata": metadata})
        return output


def _detect_user_content_positions(prompt_tokens: List[Dict[str, Any]]) -> List[int]:
    """Wyodrębnia indeksy właściwych tokenów treści użytkownika (pomijając ramkę BOS / ChatML)."""
    n = len(prompt_tokens)
    raws = [t["raw"] for t in prompt_tokens]

    # Jeśli użyto szablonu ChatML (<|im_start|>user\n ... <|im_end|>), wytnij dokładnie środek sekcji user
    user_start = None
    user_end = None
    for i in range(n - 1):
        if raws[i] == "<|im_start|>" and raws[i + 1].lstrip("▁ ") == "user":
            j = i + 2
            while j < n and raws[j] in {"<0x0A>", "\n", "Ċ", "▁"}:
                j += 1
            user_start = j
            for k in range(j, n):
                if raws[k] == "<|im_end|>":
                    user_end = k
                    break
            break

    if user_start is not None and user_end is not None and user_end > user_start:
        return list(range(user_start, user_end))

    # Tryb Raw: pomiń jedynie otwierający token specjalny <s>
    content = [
        i
        for i, r in enumerate(raws)
        if not (r in {"<s>", "</s>", "<unk>"} or (r.startswith("<|") and r.endswith("|>")))
    ]
    return content or list(range(n))


def build_logit_lens_got_graph(
    tokens_meta: List[Dict[str, Any]],
    layers_output: List[Dict[str, Any]],
    tracked_candidates: List[Dict[str, Any]],
    sublayers_focus: List[Dict[str, Any]],
    attn_raw_matrix: List[List[float]],
    attn_eff_matrix: List[List[float]],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Buduje kompletny 4-etapowy graf DAG `Graph of Thoughts × Matches Logit Lens`
    na podstawie rzeczywistych wag uwagi z 50 warstw Bielika oraz projekcji słownikowych."""
    Thought.reset_ids()
    Operation.reset_ids()

    prompt_len = int(summary.get("prompt_token_count", 1))
    focus_pos = int(summary.get("focus_pos", prompt_len - 1))
    num_layers = int(summary.get("num_layers", max(1, len(layers_output) - 1)))
    prompt_tokens = tokens_meta[:prompt_len]

    # Zabezpieczenie wymiarów macierzy wag uwagi (L x prompt_len)
    if not attn_eff_matrix or len(attn_eff_matrix) != num_layers:
        uniform = [round(1.0 / max(1, prompt_len), 5)] * prompt_len
        attn_eff_matrix = [list(uniform) for _ in range(num_layers)]
        attn_raw_matrix = [list(uniform) for _ in range(num_layers)]

    content_positions = set(_detect_user_content_positions(prompt_tokens))

    # Średnie wagi każdego tokenu wejściowego po wszystkich 50 warstwach
    token_influence_table: List[Dict[str, Any]] = []
    content_eff_sum = 0.0
    content_raw_sum = 0.0
    for pos in range(prompt_len):
        eff_mean = sum(attn_eff_matrix[l][pos] for l in range(num_layers)) / max(1, num_layers)
        raw_mean = sum(attn_raw_matrix[l][pos] for l in range(num_layers)) / max(1, num_layers)
        is_content = pos in content_positions
        if is_content:
            content_eff_sum += eff_mean
            content_raw_sum += raw_mean
        token_influence_table.append(
            {
                "pos": pos,
                "token_id": prompt_tokens[pos]["token_id"],
                "display": prompt_tokens[pos]["display"],
                "raw": prompt_tokens[pos]["raw"],
                "is_content": is_content,
                "is_focus": pos == focus_pos,
                "eff_weight_global": round(eff_mean, 5),
                "raw_weight_global": round(raw_mean, 5),
            }
        )

    for item in token_influence_table:
        if item["is_content"] and content_eff_sum > 1e-9:
            item["eff_share_content"] = round(item["eff_weight_global"] / content_eff_sum, 5)
        else:
            item["eff_share_content"] = 0.0
        if item["is_content"] and content_raw_sum > 1e-9:
            item["raw_share_content"] = round(item["raw_weight_global"] / content_raw_sum, 5)
        else:
            item["raw_share_content"] = 0.0

    # Wybierz do 8 najsilniejszych tokenów treści (zachowując ich naturalną kolejność w zdaniu)
    content_items = [x for x in token_influence_table if x["is_content"]]
    if len(content_items) > 8:
        top_pos_set = {
            x["pos"]
            for x in sorted(content_items, key=lambda r: r["eff_weight_global"], reverse=True)[:8]
        }
        top_pos_set.add(content_items[-1]["pos"])
        selected_input_items = [x for x in content_items if x["pos"] in top_pos_set][:8]
    else:
        selected_input_items = list(content_items)

    framing_items = [x for x in token_influence_table if not x["is_content"]]

    # -----------------------------------------------------------------------
    # Budowa formalnego GraphOfOperations (spcl/graph-of-thoughts)
    # -----------------------------------------------------------------------
    goo = GraphOfOperations()

    # ETAP 0: Generate (Tokeny wejściowe i ich skumulowane wagi po 50 warstwach)
    op_gen_inputs = Generate(name="Generate(InputTokens_50L_Weights)", num_branches=len(selected_input_items))
    input_states: List[Dict[str, Any]] = []
    for item in selected_input_items:
        input_states.append(
            {
                "kind": "input_token",
                "pos": item["pos"],
                "label": item["display"],
                "raw_token": item["raw"],
                "token_id": item["token_id"],
                "eff_weight_50l": item["eff_weight_global"],
                "raw_weight_50l": item["raw_weight_global"],
                "content_share_eff": item["eff_share_content"],
                "content_share_raw": item["raw_share_content"],
            }
        )
    if framing_items:
        fr_eff = round(sum(x["eff_weight_global"] for x in framing_items), 5)
        fr_raw = round(sum(x["raw_weight_global"] for x in framing_items), 5)
        input_states.append(
            {
                "kind": "framing_sink",
                "pos": -1,
                "label": "<s> / Ramka" if len(framing_items) > 1 else framing_items[0]["display"],
                "raw_token": "BOS+ChatML",
                "token_id": framing_items[0]["token_id"],
                "positions": [x["pos"] for x in framing_items],
                "eff_weight_50l": fr_eff,
                "raw_weight_50l": fr_raw,
                "content_share_eff": 0.0,
                "content_share_raw": 0.0,
            }
        )

    input_thoughts = op_gen_inputs.execute_from_states(input_states)
    for t in input_thoughts:
        t.score = float(t.state["eff_weight_50l"])
    goo.add_operation(op_gen_inputs)

    # ETAP 1: Aggregate (3 fazy głębokości sieci: Wczesna, Środkowa, Późna)
    b1 = max(1, num_layers // 3)
    b2 = max(b1 + 1, (2 * num_layers) // 3) if num_layers >= 3 else num_layers
    phase_defs = [
        ("early", 1, b1, f"Faza I: L01–L{b1:02d}", "Składnia i n-gramy"),
        ("mid", min(b1 + 1, num_layers), b2, f"Faza II: L{min(b1+1, num_layers):02d}–L{b2:02d}", "Integracja pojęć"),
        ("late", min(b2 + 1, num_layers), num_layers, f"Faza III: L{min(b2+1, num_layers):02d}–L{num_layers:02d}", "Wiedza i decyzja"),
    ]
    if num_layers < 3:
        phase_defs = [("all", 1, num_layers, f"Warstwy L01–L{num_layers:02d}", "Transformacja")]

    op_agg_phases = Aggregate(name="Aggregate(LayerPhases_Attention_MLP)")
    op_agg_phases.add_predecessor(op_gen_inputs)

    phase_states: List[Dict[str, Any]] = []
    phase_edges_temp: List[Dict[str, Any]] = []

    for phase_key, l_start, l_end, phase_title, phase_role in phase_defs:
        span_len = max(1, l_end - l_start + 1)
        top1_counter: Counter[str] = Counter()
        matches_final_cnt = 0
        avg_entropy = 0.0
        for l_num in range(l_start, l_end + 1):
            c = layers_output[l_num]["cells"][focus_pos]
            top1_counter[c["top1_display"]] += 1
            if c["matches_final"]:
                matches_final_cnt += 1
            avg_entropy += c["entropy_bits"]
        avg_entropy /= span_len
        dominant_tok, dominant_cnt = top1_counter.most_common(1)[0]

        attn_delta_sum = 0.0
        mlp_delta_sum = 0.0
        for s_item in sublayers_focus:
            if l_start <= s_item["layer_idx"] <= l_end:
                attn_delta_sum += s_item["attn_prob_delta"] * 100.0
                mlp_delta_sum += s_item["mlp_prob_delta"] * 100.0

        # Wagi z węzłów wejściowych do tej fazy warstw
        in_weights_for_phase: List[tuple[int, float, float, str]] = []
        for inp_t in input_thoughts:
            st = inp_t.state
            if st["kind"] == "framing_sink":
                positions = st.get("positions", [0])
                w_eff = sum(
                    sum(attn_eff_matrix[l_num - 1][p] for p in positions)
                    for l_num in range(l_start, l_end + 1)
                ) / span_len
                w_raw = sum(
                    sum(attn_raw_matrix[l_num - 1][p] for p in positions)
                    for l_num in range(l_start, l_end + 1)
                ) / span_len
            else:
                p = int(st["pos"])
                w_eff = sum(attn_eff_matrix[l_num - 1][p] for l_num in range(l_start, l_end + 1)) / span_len
                w_raw = sum(attn_raw_matrix[l_num - 1][p] for l_num in range(l_start, l_end + 1)) / span_len
            in_weights_for_phase.append((inp_t.id, round(w_eff, 5), round(w_raw, 5), st["label"]))

        phase_states.append(
            {
                "kind": "layer_phase",
                "phase_key": phase_key,
                "label": phase_title,
                "subtitle": phase_role,
                "layer_start": l_start,
                "layer_end": l_end,
                "dominant_token": dominant_tok,
                "dominant_count": dominant_cnt,
                "span_layers": span_len,
                "matches_final_count": matches_final_cnt,
                "avg_entropy_bits": round(avg_entropy, 2),
                "attn_prob_delta_pct": round(attn_delta_sum, 1),
                "mlp_prob_delta_pct": round(mlp_delta_sum, 1),
                "score": round(matches_final_cnt / span_len, 4),
                "source_thought_ids": [x[0] for x in in_weights_for_phase],
                "top_inputs": [
                    {"label": x[3], "eff": x[1], "raw": x[2]}
                    for x in sorted(in_weights_for_phase, key=lambda r: r[1], reverse=True)[:4]
                ],
            }
        )
        phase_edges_temp.append({"phase_key": phase_key, "in_weights": in_weights_for_phase})

    phase_thoughts = op_agg_phases.execute_aggregation(phase_states)
    goo.add_operation(op_agg_phases)

    # ETAP 2: Generate + Score (Kandydaci i hipotezy wyłonione w Matches Logit Lens po 50 warstwach)
    # Zliczamy w ilu spośród (num_layers + 1) stanów każdy token był Top-1 na pozycji focus_pos
    top1_layers_by_tid: Dict[int, List[str]] = {}
    top1_display_by_tid: Dict[int, str] = {}
    for l_obj in layers_output:
        cell = l_obj["cells"][focus_pos]
        tid = int(cell["top1_id"])
        top1_layers_by_tid.setdefault(tid, []).append(l_obj["label"])
        top1_display_by_tid[tid] = cell["top1_display"]

    hypothesis_states: List[Dict[str, Any]] = []
    seen_hyp_ids = set()

    for idx_c, tc in enumerate(tracked_candidates[:4]):
        tid = int(tc["token_id"])
        seen_hyp_ids.add(tid)
        matched_lbls = top1_layers_by_tid.get(tid, [])
        best_rank = min(tc["ranks"]) if tc.get("ranks") else tc.get("final_rank", 9999)
        best_rank_layer = (
            layers_output[tc["ranks"].index(best_rank)]["label"]
            if tc.get("ranks") and best_rank in tc["ranks"]
            else f"L{num_layers:02d}"
        )
        # Udział prawdopodobieństwa w każdej z 3 faz warstw
        phase_probs: Dict[str, float] = {}
        for p_key, l_s, l_e, _, _ in phase_defs:
            probs_slice = tc["probs"][l_s : l_e + 1] if tc.get("probs") else [0.0]
            phase_probs[p_key] = round(sum(probs_slice) / max(1, len(probs_slice)), 5)

        clean_title = tc["query"].replace("★ Odpowiedź modelu: ", "").strip()
        hypothesis_states.append(
            {
                "kind": "candidate_hypothesis",
                "token_id": tid,
                "label": clean_title,
                "token_display": tc["display"],
                "is_winner": bool(tc.get("is_winner")),
                "origin": "winner" if tc.get("is_winner") else f"distractor_{idx_c}",
                "matches_count": len(matched_lbls),
                "total_states": len(layers_output),
                "matched_layers": matched_lbls,
                "final_prob": round(float(tc.get("final_prob", 0.0)), 5),
                "final_rank": int(tc.get("final_rank", 9999)),
                "best_rank": int(best_rank),
                "best_rank_layer": best_rank_layer,
                "phase_probs": phase_probs,
            }
        )

    # Dodaj najciekawszą ukrytą hipotezę pośrednią z warstw środkowych/późnych (np. ·Berlin w L36-L40),
    # która realnie zajmowała 1. miejsce w Matches Logit Lens, a nie była wśród śledzonych kandydatów!
    latent_contenders = sorted(
        [
            (tid, lbls)
            for tid, lbls in top1_layers_by_tid.items()
            if tid not in seen_hyp_ids
            and any(not l.startswith("Emb") and int(l[1:]) >= max(1, num_layers // 2) for l in lbls if l.startswith("L"))
        ],
        key=lambda kv: len(kv[1]),
        reverse=True,
    )
    if latent_contenders and len(hypothesis_states) < 5:
        lat_tid, lat_lbls = latent_contenders[0]
        final_cell_top_map = {
            x["token_id"]: x["prob"] for x in layers_output[-1]["cells"][focus_pos]["top_k"]
        }
        lat_final_prob = float(final_cell_top_map.get(lat_tid, 0.0))
        phase_probs_lat: Dict[str, float] = {}
        for p_key, l_s, l_e, _, _ in phase_defs:
            hits_in_phase = sum(
                1
                for l_num in range(l_s, l_e + 1)
                if layers_output[l_num]["cells"][focus_pos]["top1_id"] == lat_tid
            )
            phase_probs_lat[p_key] = round(hits_in_phase / max(1, l_e - l_s + 1), 5)

        hypothesis_states.append(
            {
                "kind": "latent_thought",
                "token_id": lat_tid,
                "label": f"Hipoteza pośrednia ({top1_display_by_tid[lat_tid]})",
                "token_display": top1_display_by_tid[lat_tid],
                "is_winner": False,
                "origin": "latent_logit_lens",
                "matches_count": len(lat_lbls),
                "total_states": len(layers_output),
                "matched_layers": lat_lbls,
                "final_prob": round(lat_final_prob, 5),
                "final_rank": 0,
                "best_rank": 1,
                "best_rank_layer": lat_lbls[-1],
                "phase_probs": phase_probs_lat,
            }
        )

    op_gen_hyps = Generate(name="Generate(LogitLens_Hypotheses)", num_branches=len(hypothesis_states))
    op_gen_hyps.add_predecessor(op_agg_phases)
    op_gen_hyps.execute_from_states(hypothesis_states)
    goo.add_operation(op_gen_hyps)

    # Operacja Score (ważona ocena: 70% prawdopodobieństwo w L50 + 30% udział Matches Logit Lens w 50 warstwach)
    def _got_score_fn(t: Thought) -> float:
        st = t.state
        p_final = float(st.get("final_prob", 0.0))
        match_ratio = float(st.get("matches_count", 0)) / max(1, int(st.get("total_states", 51)))
        return round(0.7 * p_final + 0.3 * match_ratio, 5)

    op_score = Score(scoring_fn=_got_score_fn, name="Score(FinalProb_70 + MatchesLogitLens_30)")
    op_score.add_predecessor(op_gen_hyps)
    op_score.execute()
    goo.add_operation(op_score)

    # ETAP 3: KeepBestN (N=1 — selekcja zwycięskiej myśli po 50. warstwie)
    op_keep = KeepBestN(n=1, higher_is_better=True, name="KeepBestN(n=1_After_Layer50)")
    op_keep.add_predecessor(op_score)
    kept_thoughts = op_keep.execute()
    goo.add_operation(op_keep)

    # -----------------------------------------------------------------------
    # Złożenie struktury wizualnej DAG (węzły w 4 kolumnach + krawędzie z wagami)
    # -----------------------------------------------------------------------
    visual_nodes: List[Dict[str, Any]] = []
    visual_edges: List[Dict[str, Any]] = []

    # Kolumna 0: Tokeny wejściowe
    for inp_t in input_thoughts:
        st = inp_t.state
        visual_nodes.append(
            {
                "node_id": f"in_{inp_t.id}",
                "thought_id": inp_t.id,
                "col": 0,
                "op_badge": "Input / Generate",
                "title": st["label"],
                "subtitle": (
                    f"Wpływ 50L: {(st['content_share_eff'] * 100):.1f}%"
                    if st["kind"] == "input_token"
                    else f"Uwaga α: {(st['raw_weight_50l'] * 100):.1f}%"
                ),
                "weight_eff": st["eff_weight_50l"],
                "weight_raw": st["raw_weight_50l"],
                "share_eff": st["content_share_eff"],
                "share_raw": st["content_share_raw"],
                "kind": st["kind"],
                "details": st,
            }
        )

    # Kolumna 1: 3 Fazy warstw (Aggregate)
    phase_node_id_by_key: Dict[str, str] = {}
    for ph_t, edge_info in zip(phase_thoughts, phase_edges_temp):
        st = ph_t.state
        nid = f"ph_{ph_t.id}"
        phase_node_id_by_key[st["phase_key"]] = nid
        visual_nodes.append(
            {
                "node_id": nid,
                "thought_id": ph_t.id,
                "col": 1,
                "op_badge": "Aggregate",
                "title": st["label"],
                "subtitle": f"Top: {st['dominant_token']} • Matches: {st['matches_final_count']}/{st['span_layers']}",
                "weight_eff": st["score"],
                "weight_raw": st["score"],
                "kind": "layer_phase",
                "details": st,
            }
        )
        for src_tid, w_eff, w_raw, _ in edge_info["in_weights"]:
            visual_edges.append(
                {
                    "from": f"in_{src_tid}",
                    "to": nid,
                    "weight_eff": w_eff,
                    "weight_raw": w_raw,
                    "kind": "input_to_phase",
                }
            )

    # Kolumna 2: Kandydaci i Hipotezy (Score + KeepBestN status)
    winner_eval_node_id: Optional[str] = None
    for ev_t in op_keep.all_evaluated:
        st = ev_t.state
        nid = f"hyp_{ev_t.id}"
        if ev_t.kept:
            winner_eval_node_id = nid
        rank_txt = f"#{st['final_rank']}" if st.get("final_rank") else f"szczyt {st['best_rank_layer']}"
        visual_nodes.append(
            {
                "node_id": nid,
                "thought_id": ev_t.id,
                "col": 2,
                "op_badge": "Score ✓" if ev_t.kept else "Pruned ✕",
                "title": st["label"],
                "subtitle": f"Matches: {st['matches_count']}/{st['total_states']} • P={st['final_prob']*100:.1f}% ({rank_txt})",
                "score": round(ev_t.score, 4),
                "kept": ev_t.kept,
                "is_winner": bool(st.get("is_winner")),
                "weight_eff": round(ev_t.score, 4),
                "weight_raw": round(ev_t.score, 4),
                "kind": st["kind"],
                "details": {**st, "got_score": round(ev_t.score, 4), "kept": ev_t.kept},
            }
        )
        for p_key, ph_nid in phase_node_id_by_key.items():
            p_val = float(st.get("phase_probs", {}).get(p_key, 0.0))
            visual_edges.append(
                {
                    "from": ph_nid,
                    "to": nid,
                    "weight_eff": max(0.02, p_val),
                    "weight_raw": max(0.02, p_val),
                    "kind": "phase_to_hyp",
                    "is_winning_path": bool(ev_t.kept and p_key == phase_defs[-1][0]),
                }
            )

    # Kolumna 3: Węzeł wyjściowy KeepBestN (N=1) + łańcuch sub-tokenów odpowiedzi
    gen_subtokens = [t["display"] for t in tokens_meta[prompt_len:]]
    ans_full = summary.get("answer_word") or summary.get("winner_token", "")
    kept_top = kept_thoughts[0] if kept_thoughts else None
    final_nid = "out_keep_best_1"
    visual_nodes.append(
        {
            "node_id": final_nid,
            "thought_id": kept_top.id if kept_top else -1,
            "col": 3,
            "op_badge": "KeepBestN (N=1)",
            "title": f"★ {ans_full}",
            "subtitle": (
                f"Sub-tokeny: {' → '.join(gen_subtokens)}"
                if gen_subtokens
                else f"Token L{num_layers}: {summary.get('winner_token', '')}"
            ),
            "score": round(kept_top.score, 4) if kept_top else 1.0,
            "kept": True,
            "is_winner": True,
            "weight_eff": 1.0,
            "weight_raw": 1.0,
            "kind": "final_output",
            "details": {
                "answer_word": ans_full,
                "winner_token": summary.get("winner_token"),
                "winner_prob": summary.get("winner_final_prob"),
                "crystallized_layer": summary.get("crystallized_layer"),
                "generated_subtokens": gen_subtokens,
                "got_score": round(kept_top.score, 4) if kept_top else 1.0,
            },
        }
    )

    if winner_eval_node_id:
        visual_edges.append(
            {
                "from": winner_eval_node_id,
                "to": final_nid,
                "weight_eff": 0.95,
                "weight_raw": 0.95,
                "kind": "keep_best_winner",
                "is_winning_path": True,
            }
        )

    got_export = goo.output_graph(
        metadata={
            "source_architecture": "https://github.com/spcl/graph-of-thoughts",
            "engine": "bielik_visual (mlx-lm Logit Lens + 50-Layer Attention Attribution)",
            "prompt": summary.get("prompt"),
            "answer_word": ans_full,
            "num_layers": num_layers,
        }
    )

    return {
        "nodes": visual_nodes,
        "edges": visual_edges,
        "token_weights": token_influence_table,
        "output_graph": got_export,
    }
