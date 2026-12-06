"""Warstwa SQLite (WAL) dla aplikacji WebApp bielik_visual."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from bielik_visual.model_manager import DEFAULT_MODEL_PATH

WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent
DB_PATH = WEBAPP_DIR / "bielik_visual.db"
DATA_ANALYSES_DIR = PROJECT_ROOT / "data" / "analyses"

DEFAULT_CONFIG: Dict[str, Any] = {
    "app_title": "Bielik Logit Lens",
    "environment": "dev",
    "notes": "Edukacyjny wizualizator Logit Lens modelu Bielik-11B-v3.0-Instruct-MLX-8bit (mlx-lm)",
    "model_path": DEFAULT_MODEL_PATH,
    "default_top_k": 5,
    "default_max_new_tokens": 8,
    "default_add_bos": True,
    "auto_save_history": True,
    "schema_v2": True,
}


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn(db_path: Path | str | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(target), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init_db(db_path: Path | str | None = None) -> None:
    con = get_conn(db_path)
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OK',
            details TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt TEXT NOT NULL,
            candidates TEXT NOT NULL DEFAULT '',
            use_chat_template INTEGER NOT NULL DEFAULT 0,
            add_bos INTEGER NOT NULL DEFAULT 1,
            apply_final_norm INTEGER NOT NULL DEFAULT 1,
            top_k INTEGER NOT NULL DEFAULT 5,
            max_new_tokens INTEGER NOT NULL DEFAULT 3,
            num_layers INTEGER NOT NULL DEFAULT 50,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            winner_token TEXT NOT NULL DEFAULT '',
            winner_prob REAL NOT NULL DEFAULT 0.0,
            crystallized_layer INTEGER NOT NULL DEFAULT 0,
            generated_text TEXT NOT NULL DEFAULT '',
            compute_ms REAL NOT NULL DEFAULT 0.0,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC, id DESC);
        """
    )
    row = con.execute("SELECT value FROM settings WHERE key = 'app_config'").fetchone()
    if row is None:
        con.execute(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
            ("app_config", json.dumps(DEFAULT_CONFIG, ensure_ascii=False), now_iso()),
        )
    else:
        try:
            saved = json.loads(row["value"])
            if isinstance(saved, dict) and not saved.get("schema_v2"):
                if saved.get("default_max_new_tokens") == 3:
                    saved["default_max_new_tokens"] = 8
                saved["schema_v2"] = True
                con.execute(
                    "UPDATE settings SET value = ?, updated_at = ? WHERE key = 'app_config'",
                    (json.dumps(saved, ensure_ascii=False), now_iso()),
                )
        except json.JSONDecodeError:
            pass
    con.commit()
    con.close()


def get_config(con: sqlite3.Connection | None = None) -> Dict[str, Any]:
    own = con is None
    if own:
        con = get_conn()
    cfg = dict(DEFAULT_CONFIG)
    row = con.execute("SELECT value FROM settings WHERE key = 'app_config'").fetchone()
    if row:
        try:
            saved = json.loads(row["value"])
            if isinstance(saved, dict):
                cfg.update(saved)
        except json.JSONDecodeError:
            pass
    if own:
        con.close()
    return cfg


def save_config(updates: Dict[str, Any], con: sqlite3.Connection | None = None) -> Dict[str, Any]:
    own = con is None
    if own:
        con = get_conn()
    cfg = get_config(con)
    cfg.update(updates)
    con.execute(
        """
        INSERT INTO settings (key, value, updated_at)
        VALUES ('app_config', ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (json.dumps(cfg, ensure_ascii=False), now_iso()),
    )
    con.commit()
    if own:
        con.close()
    return cfg


def list_items(limit: int = 50, con: sqlite3.Connection | None = None) -> List[Dict[str, Any]]:
    own = con is None
    if own:
        con = get_conn()
    rows = [
        dict(r)
        for r in con.execute(
            "SELECT * FROM items ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
    ]
    if own:
        con.close()
    return rows


def save_analysis(
    result: Dict[str, Any],
    candidates_str: str = "",
    top_k: int = 5,
    max_new_tokens: int = 3,
    con: sqlite3.Connection | None = None,
    export_to_data_dir: bool = True,
) -> int:
    """Zapisuje pełny przebieg eksperymentu Logit Lens w SQLite oraz opcjonalnie w data/analyses/."""
    own = con is None
    if own:
        con = get_conn()

    summary = result.get("summary") or {}
    created = now_iso()
    payload_str = json.dumps(result, ensure_ascii=False)

    cur = con.execute(
        """
        INSERT INTO analyses (
            prompt, candidates, use_chat_template, add_bos, apply_final_norm,
            top_k, max_new_tokens, num_layers, prompt_tokens,
            winner_token, winner_prob, crystallized_layer,
            generated_text, compute_ms, result_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            summary.get("prompt", ""),
            candidates_str,
            1 if summary.get("use_chat_template") else 0,
            1 if summary.get("add_bos", True) else 0,
            1 if summary.get("apply_final_norm", True) else 0,
            int(top_k),
            int(max_new_tokens),
            int(summary.get("num_layers", 0)),
            int(summary.get("prompt_token_count", 0)),
            str(summary.get("winner_token", "")),
            float(summary.get("winner_final_prob", 0.0)),
            int(summary.get("crystallized_layer", 0)),
            str(summary.get("generated_text", "")),
            float(summary.get("compute_ms", 0.0)),
            payload_str,
            created,
        ),
    )
    analysis_id = int(cur.lastrowid)
    con.commit()
    if own:
        con.close()

    if export_to_data_dir and DB_PATH == WEBAPP_DIR / "bielik_visual.db":
        try:
            DATA_ANALYSES_DIR.mkdir(parents=True, exist_ok=True)
            out_file = DATA_ANALYSES_DIR / f"analysis_{analysis_id:05d}.json"
            out_file.write_text(payload_str, encoding="utf-8")
        except OSError:
            pass

    return analysis_id


def list_analyses(limit: int = 50, con: sqlite3.Connection | None = None) -> List[Dict[str, Any]]:
    own = con is None
    if own:
        con = get_conn()
    rows = [
        dict(r)
        for r in con.execute(
            """
            SELECT id, prompt, candidates, use_chat_template, add_bos, apply_final_norm,
                   top_k, max_new_tokens, num_layers, prompt_tokens,
                   winner_token, winner_prob, crystallized_layer,
                   generated_text, compute_ms, created_at
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    ]
    if own:
        con.close()
    return rows


def get_analysis(
    analysis_id: int, con: sqlite3.Connection | None = None
) -> Optional[Dict[str, Any]]:
    own = con is None
    if own:
        con = get_conn()
    row = con.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if own:
        con.close()
    if row is None:
        return None
    d = dict(row)
    raw_json = d.pop("result_json", "{}")
    try:
        d["result"] = json.loads(raw_json)
    except json.JSONDecodeError:
        d["result"] = {}
    return d


def delete_analysis(analysis_id: int, con: sqlite3.Connection | None = None) -> bool:
    own = con is None
    if own:
        con = get_conn()
    cur = con.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    deleted = cur.rowcount > 0
    con.commit()
    if own:
        con.close()

    if deleted and DB_PATH == WEBAPP_DIR / "bielik_visual.db":
        try:
            f = DATA_ANALYSES_DIR / f"analysis_{analysis_id:05d}.json"
            if f.is_file():
                f.unlink()
        except OSError:
            pass
    return deleted


def count_analyses(con: sqlite3.Connection | None = None) -> int:
    own = con is None
    if own:
        con = get_conn()
    cnt = int(con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])
    if own:
        con.close()
    return cnt
