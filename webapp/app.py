"""Aplikacja WebApp bielik_visual (Flask + SQLite WAL, port 5009)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp import db

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = int("5009") if "5009".isdigit() else 0

app = Flask(__name__)
app.secret_key = os.environ.get("BIELIK_VISUAL_SECRET_KEY", "bielik_visual-local-dev-secret-5009")

db.init_db()


@app.route("/health")
def health():
    host = os.environ.get("BIELIK_VISUAL_WEB_HOST", os.environ.get("HOST", DEFAULT_HOST))
    port = int(os.environ.get("BIELIK_VISUAL_WEB_PORT", os.environ.get("PORT", "5009")))
    return jsonify({"status": "ok", "service": "bielik_visual", "host": host, "port": port})


@app.route("/")
def dashboard():
    con = db.get_conn()
    cfg = db.get_config(con)
    items = db.list_items(limit=25, con=con)
    total = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    con.close()
    kpis = {
        "total": total,
        "env": cfg.get("environment", "dev").upper(),
        "port": os.environ.get("BIELIK_VISUAL_WEB_PORT", "5009"),
    }
    return render_template("dashboard.html", cfg=cfg, kpis=kpis, items=items)


@app.route("/config", methods=["GET", "POST"])
def config_page():
    con = db.get_conn()
    if request.method == "POST":
        updates = {
            "app_title": request.form.get("app_title", "bielik_visual").strip() or "bielik_visual",
            "environment": request.form.get("environment", "dev").strip() or "dev",
            "notes": request.form.get("notes", "").strip(),
        }
        db.save_config(updates, con)
        con.close()
        flash("Zapisano konfigurację.", "ok")
        return redirect(url_for("config_page"))

    cfg = db.get_config(con)
    con.close()
    return render_template("config.html", cfg=cfg)


if __name__ == "__main__":
    host = os.environ.get("BIELIK_VISUAL_WEB_HOST", os.environ.get("HOST", DEFAULT_HOST))
    port = int(os.environ.get("BIELIK_VISUAL_WEB_PORT", os.environ.get("PORT", "5009")))
    app.run(host=host, port=port, debug=os.environ.get("BIELIK_VISUAL_DEBUG") == "1")
