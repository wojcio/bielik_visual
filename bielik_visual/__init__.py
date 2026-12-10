"""Pakiet logiki domenowej bielik_visual (Logit Lens + Graph of Thoughts na modelu Bielik w mlx-lm)."""

from .distractors import suggest_distractor_candidates
from .got_graph import GraphOfOperations, Thought, build_logit_lens_got_graph
from .logit_lens import LogitLensOptions, analyze_logit_lens
from .model_manager import DEFAULT_MODEL_PATH, BielikModelManager, inspect_model_directory, manager
from .presets import EDUCATIONAL_PRESETS, get_preset_by_id, get_presets

__all__ = [
    "DEFAULT_MODEL_PATH",
    "EDUCATIONAL_PRESETS",
    "BielikModelManager",
    "GraphOfOperations",
    "LogitLensOptions",
    "Thought",
    "analyze_logit_lens",
    "build_logit_lens_got_graph",
    "get_preset_by_id",
    "get_presets",
    "inspect_model_directory",
    "manager",
    "suggest_distractor_candidates",
]
