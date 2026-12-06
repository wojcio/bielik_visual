"""Zarządzanie modelem Bielik w pamięci Apple Silicon (MLX / mlx-lm)."""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_MODEL_REPO = "speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit"
LOCAL_MODEL_DIR = PROJECT_ROOT / "model" / "Bielik-11B-v3.0-Instruct-MLX-8bit"
DEFAULT_MODEL_PATH = (
    "/Volumes/Seagate_Expansion_Drive/LLM/speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit"
)


def _has_valid_model_dir(path: str | Path | None) -> bool:
    if not path:
        return False
    p = Path(path)
    return p.is_dir() and (p / "config.json").is_file() and any(p.glob("*.safetensors"))


def inspect_model_directory(model_path: str | Path) -> Dict[str, Any]:
    """Odczytuje metadane modelu z dysku (config.json, rozmiar wag) bez ładowania do GPU."""
    p = Path(model_path)
    info: Dict[str, Any] = {
        "path": str(p),
        "name": p.name,
        "exists": p.exists() and p.is_dir(),
        "has_config": False,
        "safetensors_count": 0,
        "total_size_gb": 0.0,
        "architecture": None,
        "model_type": None,
        "num_hidden_layers": None,
        "hidden_size": None,
        "intermediate_size": None,
        "num_attention_heads": None,
        "num_key_value_heads": None,
        "vocab_size": None,
        "max_position_embeddings": None,
        "quantization": None,
    }
    if not info["exists"]:
        return info

    cfg_file = p / "config.json"
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            info["has_config"] = True
            archs = cfg.get("architectures") or []
            info["architecture"] = archs[0] if archs else cfg.get("model_type")
            info["model_type"] = cfg.get("model_type")
            info["num_hidden_layers"] = cfg.get("num_hidden_layers")
            info["hidden_size"] = cfg.get("hidden_size")
            info["intermediate_size"] = cfg.get("intermediate_size")
            info["num_attention_heads"] = cfg.get("num_attention_heads")
            info["num_key_value_heads"] = cfg.get("num_key_value_heads")
            info["vocab_size"] = cfg.get("vocab_size")
            info["max_position_embeddings"] = cfg.get("max_position_embeddings")
            info["quantization"] = cfg.get("quantization") or cfg.get("quantization_config")
        except (OSError, json.JSONDecodeError):
            pass

    try:
        st_files = list(p.glob("*.safetensors"))
        info["safetensors_count"] = len(st_files)
        total_bytes = sum(f.stat().st_size for f in st_files if f.is_file())
        info["total_size_gb"] = round(total_bytes / (1024**3), 2)
    except OSError:
        pass

    return info


def get_mlx_runtime_info() -> Dict[str, Any]:
    """Zwraca informacje o środowisku wykonawczym MLX i pamięci Metal GPU."""
    try:
        import mlx.core as mx
        import mlx_lm

        metal_ok = bool(hasattr(mx, "metal") and mx.metal.is_available())
        dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
        active_mb = round(mx.get_active_memory() / (1024**2), 1) if hasattr(mx, "get_active_memory") else 0.0
        peak_mb = round(mx.get_peak_memory() / (1024**2), 1) if hasattr(mx, "get_peak_memory") else 0.0
        cache_mb = round(mx.get_cache_memory() / (1024**2), 1) if hasattr(mx, "get_cache_memory") else 0.0
        return {
            "available": True,
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
            "metal_available": metal_ok,
            "device_name": dev_info.get("device_name", str(mx.default_device())),
            "architecture": dev_info.get("architecture", ""),
            "memory_size_gb": round(dev_info.get("memory_size", 0) / (1024**3), 1)
            if dev_info.get("memory_size")
            else None,
            "active_memory_mb": active_mb,
            "peak_memory_mb": peak_mb,
            "cache_memory_mb": cache_mb,
        }
    except Exception as exc:
        return {
            "available": False,
            "error": str(exc),
            "mlx_version": None,
            "mlx_lm_version": None,
            "metal_available": False,
        }


class BielikModelManager:
    """Bezpieczny wątkowo menedżer ładowania i współdzielenia modelu Bielik w mlx-lm."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_path: Optional[str] = None
        self._status: str = "unloaded"  # unloaded | loading | loaded | error
        self._last_error: Optional[str] = None
        self._load_seconds: Optional[float] = None
        self._loaded_at: Optional[str] = None

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def resolve_default_path(self, configured_path: Optional[str] = None) -> str:
        """Wybiera istniejącą ścieżkę modelu w kolejności: konfiguracja -> env -> ./model/ -> dysk zewnętrzny."""
        candidates = [
            configured_path.strip() if configured_path and configured_path.strip() else "",
            os.environ.get("BIELIK_MODEL_PATH", "").strip(),
            str(LOCAL_MODEL_DIR),
            str(PROJECT_ROOT / "model"),
            DEFAULT_MODEL_PATH,
        ]
        for cand in candidates:
            if _has_valid_model_dir(cand):
                return cand
        if configured_path and configured_path.strip():
            return configured_path.strip()
        env_path = os.environ.get("BIELIK_MODEL_PATH", "").strip()
        if env_path:
            return env_path
        return str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.parent.is_dir() else DEFAULT_MODEL_PATH

    def set_mock_bundle(self, model: Any, tokenizer: Any, path: str = "mock://bielik-tiny") -> None:
        """Wstrzykuje lekki model testowy (na potrzeby testów jednostkowych bez dysku 12 GB)."""
        with self._lock:
            self._model = model
            self._tokenizer = tokenizer
            self._loaded_path = path
            self._status = "loaded"
            self._last_error = None
            self._load_seconds = 0.0
            self._loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")

    def get_status(self, configured_path: Optional[str] = None) -> Dict[str, Any]:
        target_path = self.resolve_default_path(configured_path)
        disk_info = inspect_model_directory(
            self._loaded_path if (self._status == "loaded" and self._loaded_path and not self._loaded_path.startswith("mock://")) else target_path
        )
        runtime = get_mlx_runtime_info()
        return {
            "status": self._status,
            "is_loaded": self._status == "loaded" and self._model is not None,
            "loaded_path": self._loaded_path,
            "target_path": target_path,
            "load_seconds": self._load_seconds,
            "loaded_at": self._loaded_at,
            "last_error": self._last_error,
            "model_info": disk_info,
            "runtime": runtime,
        }

    def ensure_loaded(self, model_path: Optional[str] = None) -> Tuple[Any, Any]:
        """Zwraca krotkę (model, tokenizer), ładując model przez mlx_lm.load jeśli trzeba."""
        target = self.resolve_default_path(model_path)
        with self._lock:
            if (
                self._status == "loaded"
                and self._model is not None
                and self._tokenizer is not None
                and (self._loaded_path == target or (self._loaded_path or "").startswith("mock://"))
            ):
                return self._model, self._tokenizer

            p = Path(target)
            if not p.exists() or not p.is_dir():
                self._status = "error"
                self._last_error = (
                    f"Katalog modelu nie jest dostępny: {target}. "
                    "Upewnij się, że dysk zewnętrzny jest zamontowany lub zmień ścieżkę w /config."
                )
                raise FileNotFoundError(self._last_error)

            self._status = "loading"
            self._last_error = None
            t0 = time.perf_counter()
            try:
                import mlx_lm

                # Ładowanie lokalnego modelu MLX 8-bit bezpośrednio przez mlx-lm
                model, tokenizer = mlx_lm.load(str(p))
                self._model = model
                self._tokenizer = tokenizer
                self._loaded_path = str(p)
                self._load_seconds = round(time.perf_counter() - t0, 2)
                self._loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
                self._status = "loaded"
                return model, tokenizer
            except Exception as exc:
                self._model = None
                self._tokenizer = None
                self._status = "error"
                self._last_error = f"Błąd ładowania modelu przez mlx-lm: {exc}"
                raise RuntimeError(self._last_error) from exc

    def unload(self) -> Dict[str, Any]:
        """Zwalnia wagi modelu z pamięci RAM/GPU."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._loaded_path = None
            self._status = "unloaded"
            self._last_error = None
            self._load_seconds = None
            self._loaded_at = None
            gc.collect()
            try:
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            except Exception:
                pass
            return self.get_status()


# Domyślny singleton współdzielony w procesie aplikacji
manager = BielikModelManager()
