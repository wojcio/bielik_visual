"""Testy jednostkowe silnika Logit Lens (mlx-lm Llama) oraz formatowania tokenów."""

from __future__ import annotations

import unittest
from typing import Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm.models.llama import Model as LlamaCausalLM
from mlx_lm.models.llama import ModelArgs

from bielik_visual.distractors import suggest_distractor_candidates
from bielik_visual.logit_lens import (
    LogitLensOptions,
    analyze_logit_lens,
    detect_effective_chat_mode,
)
from bielik_visual.model_manager import BielikModelManager
from bielik_visual.presets import get_preset_by_id, get_presets
from bielik_visual.token_fmt import format_token_display, resolve_candidate_tokens


class DummyBielikTokenizer:
    """Lekki deterministyczny tokenizer imitujący słownik SentencePiece Bielika na potrzeby testów."""

    def __init__(self) -> None:
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.eos_token_ids = {2, 31}
        self._vocab: Dict[int, str] = {
            0: "<unk>",
            1: "<s>",
            2: "</s>",
            3: "▁St",
            4: "olic",
            5: "ą",
            6: "▁Pol",
            7: "ski",
            8: "▁jest",
            9: "▁Wars",
            10: "z",
            11: "awa",
            12: "▁Krak",
            13: "ów",
            14: "<0x0A>",
            30: "<|im_start|>",
            31: "<|im_end|>",
        }
        for i in range(15, 64):
            self._vocab.setdefault(i, f"▁tok{i}")
        self._rev = {v: k for k, v in self._vocab.items()}
        self._tokenizer = self

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self._vocab.get(int(token_id), f"▁tok{token_id}")

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        mapping = {
            "Stolicą Polski jest": [3, 4, 5, 6, 7, 8],
            "Warszawa": [9, 10, 11],
            "Kraków": [12, 13],
        }
        if text in mapping:
            ids = list(mapping[text])
        elif f"▁{text}" in self._rev:
            ids = [self._rev[f"▁{text}"]]
        elif text in self._rev:
            ids = [self._rev[text]]
        else:
            ids = [3 + (sum(ord(c) for c in text) % 25)]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: List[int]) -> str:
        pieces = []
        for tid in token_ids:
            raw = self.convert_ids_to_tokens(tid)
            if raw in {"<s>", "</s>", "<unk>", "<|im_start|>", "<|im_end|>"}:
                continue
            pieces.append(raw.replace("▁", " "))
        return "".join(pieces)

    def apply_chat_template(
        self, messages: List[Dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True
    ) -> str:
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            body += "<|im_start|>assistant\n"
        return "<s>" + body


def build_tiny_mlx_llama() -> tuple[LlamaCausalLM, DummyBielikTokenizer]:
    mx.random.seed(42)
    args = ModelArgs(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        tie_word_embeddings=False,
    )
    model = LlamaCausalLM(args)
    mx.eval(model.parameters())
    return model, DummyBielikTokenizer()


class TestLogitLensEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.model, self.tok = build_tiny_mlx_llama()
        self.mgr = BielikModelManager()
        self.mgr.set_mock_bundle(self.model, self.tok)

    def test_token_formatting(self) -> None:
        self.assertEqual(format_token_display("▁Wars"), "·Wars")
        self.assertEqual(format_token_display("<s>"), "<s>")
        self.assertEqual(format_token_display("<|im_start|>"), "<|im_start|>")
        self.assertEqual(format_token_display("<0x0A>"), "↵ (\\n)")

        resolved = resolve_candidate_tokens(self.tok, ["Warszawa", "Kraków"])
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0]["token_id"], 9)
        self.assertEqual(resolved[0]["display"], "·Wars")
        self.assertTrue(resolved[0]["is_multi_token"])

    def test_final_layer_matches_model_forward_pass(self) -> None:
        opts = LogitLensOptions(
            prompt="Stolicą Polski jest",
            add_bos=True,
            top_k=5,
            max_new_tokens=0,
            candidates=["Warszawa", "Kraków"],
        )
        res = analyze_logit_lens(opts, mgr=self.mgr)

        # Weryfikacja: 1 warstwa Embedding + 4 warstwy Transformera = 5 stanów
        self.assertEqual(len(res["layers"]), 5)
        self.assertEqual(res["summary"]["num_layers"], 4)

        token_ids = [t["token_id"] for t in res["tokens"]]
        ref_logits = self.model(mx.array([token_ids], dtype=mx.int32))[0].astype(mx.float32)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits)

        final_layer = res["layers"][-1]
        for pos, cell in enumerate(final_layer["cells"]):
            expected_top1 = int(np.argmax(ref_np[pos]))
            self.assertEqual(cell["top1_id"], expected_top1)
            self.assertAlmostEqual(cell["top1_logit"], float(ref_np[pos, expected_top1]), places=2)
            self.assertTrue(cell["matches_final"])
            self.assertEqual(cell["final_token_rank"], 1)
            self.assertAlmostEqual(cell["kl_to_final_bits"], 0.0, places=3)
            self.assertGreaterEqual(cell["entropy_bits"], 0.0)

    def test_sublayer_logit_deltas_sum_to_total_change(self) -> None:
        opts = LogitLensOptions(
            prompt="Stolicą Polski jest",
            add_bos=True,
            top_k=3,
            max_new_tokens=2,
            candidates=["Warszawa"],
        )
        res = analyze_logit_lens(opts, mgr=self.mgr)
        self.assertEqual(res["summary"]["generated_token_count"], 2)
        self.assertEqual(len(res["sublayers_focus"]), 4)

        winner_track = res["tracked_candidates"][0]
        emb_logit = winner_track["logits"][0]
        final_logit = winner_track["logits"][-1]
        sum_deltas = sum(
            s["attn_logit_delta"] + s["mlp_logit_delta"] for s in res["sublayers_focus"]
        )
        self.assertAlmostEqual(emb_logit + sum_deltas, final_logit, places=2)

    def test_presets_integrity(self) -> None:
        presets = get_presets()
        self.assertGreaterEqual(len(presets), 6)
        cap = get_preset_by_id("factual_capital")
        self.assertIsNotNone(cap)
        self.assertIn("Polski", cap["prompt"])

    def test_suggest_distractor_candidates_distinct_from_winner(self) -> None:
        pass1 = analyze_logit_lens(
            LogitLensOptions(prompt="Stolicą Polski jest", max_new_tokens=2),
            mgr=self.mgr,
        )
        winner_id = pass1["summary"]["winner_token_id"]
        ans_word = pass1["summary"]["answer_word"]

        sug = suggest_distractor_candidates(
            prompt="Stolicą Polski jest",
            answer_word=ans_word,
            winner_token_id=winner_id,
            count=2,
            mgr=self.mgr,
        )
        self.assertEqual(len(sug["distractors"]), 2)
        resolved_ids = [r["token_id"] for r in sug["resolved"]]
        self.assertEqual(len(set(resolved_ids)), 2)
        self.assertNotIn(winner_id, resolved_ids)

    def test_detect_effective_chat_mode(self) -> None:
        self.assertTrue(
            detect_effective_chat_mode(
                "Odpowiedz jednym słowem (mianownik): jaka jest polska rasa psa", "auto", False
            )
        )
        self.assertTrue(detect_effective_chat_mode("Polska rasa psa", "auto", False))
        self.assertTrue(detect_effective_chat_mode("Jaka jest polska rasa psa?", "auto", False))
        self.assertFalse(detect_effective_chat_mode("Stolicą Polski jest", "auto", False))
        self.assertFalse(
            detect_effective_chat_mode(
                "Polską rasą psa pasterskiego z Tatr jest owczarek", "auto", False
            )
        )
        self.assertFalse(
            detect_effective_chat_mode("Kod dostępu do sejfu to: KRAK-", "auto", False)
        )

    def test_got_graph_operations_and_50l_weights(self) -> None:
        res = analyze_logit_lens(
            LogitLensOptions(
                prompt="Stolicą Polski jest",
                prompt_mode="raw",
                candidates=["Warszawa", "Kraków"],
                max_new_tokens=2,
            ),
            mgr=self.mgr,
        )
        self.assertIn("got_graph", res)
        got = res["got_graph"]
        self.assertGreaterEqual(len(got["nodes"]), 5)
        self.assertGreaterEqual(len(got["edges"]), 4)

        # Suma udziałów wag efektywnych tokenów treści (po odjęciu BOS <s>) wynosi ~1.0
        content_shares = [t["eff_share_content"] for t in got["token_weights"] if t["is_content"]]
        self.assertAlmostEqual(sum(content_shares), 1.0, places=3)

        # Weryfikacja schematu output_graph zgodnego ze spcl/graph-of-thoughts
        out_ops = [x for x in got["output_graph"] if "operation" in x]
        op_types = [x["operation"] for x in out_ops]
        self.assertEqual(op_types, ["generate", "aggregate", "generate", "score", "keep_best_n"])

        keep_op = out_ops[-1]
        self.assertEqual(sum(1 for k in keep_op["kept"] if k), 1)
        self.assertGreaterEqual(len(keep_op["kept"]), 2)


if __name__ == "__main__":
    unittest.main()
