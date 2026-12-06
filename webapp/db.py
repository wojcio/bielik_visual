"""Warstwa SQLite (WAL) dla aplikacji WebApp bielik_visual."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

WEBAPP_DIR = Path(__file__).resolve().parent
DB_PATH = WEBAPP_DIR / "bielik_visual.db"

DEFAULT_CONFIG: Dict[str, Any] = {
    "app_title": "bielik_visual",
    "environment": "dev",
    "notes": "",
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
        """
    )
    row = con.execute("SELECT value FROM settings WHERE key = 'app_config'").fetchone()
    if row is None:
        con.execute(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
            ("app_config", json.dumps(DEFAULT_CONFIG, ensure_ascii=False), now_iso()),
        )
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
