"""Aplikacja WebApp bielik_visual — Edukacyjny Logit Lens modelu Bielik (Flask + SQLite WAL, port 5009)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List

from flask import Flask, Response, flash, jsonify, redirect, render_template, request, url_for

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bielik_visual import (
    DEFAULT_MODEL_PATH,
    LogitLensOptions,
    analyze_logit_lens,
    build_logit_lens_got_graph,
    get_presets,
    manager,
    suggest_distractor_candidates,
)
from webapp import db

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = int("5009") if "5009".isdigit() else 0

app = Flask(__name__)
app.secret_key = os.environ.get(
    "BIELIK_VISUAL_SECRET_KEY", "bielik_visual-local-dev-secret-5009"
)

db.init_db()


def _parse_candidates(raw: str | List[str] | None) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [part.strip() for part in str(raw).split(",") if part.strip()]


@app.route("/health")
def health():
    host = os.environ.get("BIELIK_VISUAL_WEB_HOST", os.environ.get("HOST", DEFAULT_HOST))
    port = int(os.environ.get("BIELIK_VISUAL_WEB_PORT", os.environ.get("PORT", "5009")))
    cfg = db.get_config()
    st = manager.get_status(cfg.get("model_path"))
    return jsonify(
        {
            "status": "ok",
            "service": "bielik_visual",
            "host": host,
            "port": port,
            "model_status": st["status"],
            "model_loaded": st["is_loaded"],
            "mlx_available": st["runtime"].get("available", False),
        }
    )


@app.route("/")
def dashboard():
    con = db.get_conn()
    cfg = db.get_config(con)
    recent_analyses = db.list_analyses(limit=12, con=con)
    total_analyses = db.count_analyses(con)
    con.close()

    model_status = manager.get_status(cfg.get("model_path"))
    presets = get_presets()
    initial_analysis_id = request.args.get("analysis_id", type=int)

    kpis = {
        "total": total_analyses,
        "env": cfg.get("environment", "dev").upper(),
        "port": os.environ.get("BIELIK_VISUAL_WEB_PORT", "5009"),
    }
    return render_template(
        "dashboard.html",
        cfg=cfg,
        kpis=kpis,
        model_status=model_status,
        presets=presets,
        recent_analyses=recent_analyses,
        initial_analysis_id=initial_analysis_id,
    )


@app.route("/guide")
def guide_page():
    cfg = db.get_config()
    model_status = manager.get_status(cfg.get("model_path"))
    presets = get_presets()
    return render_template("guide.html", cfg=cfg, model_status=model_status, presets=presets)


@app.route("/history")
def history_page():
    con = db.get_conn()
    cfg = db.get_config(con)
    analyses = db.list_analyses(limit=100, con=con)
    total = db.count_analyses(con)
    con.close()
    return render_template("history.html", cfg=cfg, analyses=analyses, total=total)


@app.route("/config", methods=["GET", "POST"])
def config_page():
    con = db.get_conn()
    existing = db.get_config(con)
    if request.method == "POST":
        top_k_raw = request.form.get("default_top_k", str(existing.get("default_top_k", 5)))
        max_new_raw = request.form.get(
            "default_max_new_tokens", str(existing.get("default_max_new_tokens", 3))
        )
        try:
            default_top_k = max(1, min(15, int(top_k_raw)))
        except ValueError:
            default_top_k = 5
        try:
            default_max_new = max(0, min(16, int(max_new_raw)))
        except ValueError:
            default_max_new = 3

        # Obsługa checkboxów formularza z zachowaniem kompatybilności wstecznej dla prostych POST-ów testowych
        has_extended_form = "model_path" in request.form
        model_path_val = (
            request.form.get("model_path", "").strip() or DEFAULT_MODEL_PATH
            if has_extended_form
            else existing.get("model_path", DEFAULT_MODEL_PATH)
        )
        add_bos_val = (
            request.form.get("default_add_bos") == "1"
            if has_extended_form
            else bool(existing.get("default_add_bos", True))
        )
        auto_save_val = (
            request.form.get("auto_save_history") == "1"
            if has_extended_form
            else bool(existing.get("auto_save_history", True))
        )

        updates = {
            "app_title": request.form.get("app_title", "bielik_visual").strip() or "bielik_visual",
            "environment": request.form.get("environment", "dev").strip() or "dev",
            "notes": request.form.get("notes", "").strip(),
            "model_path": model_path_val,
            "default_top_k": default_top_k,
            "default_max_new_tokens": default_max_new,
            "default_add_bos": add_bos_val,
            "auto_save_history": auto_save_val,
        }
        db.save_config(updates, con)
        con.close()
        flash("Zapisano konfigurację.", "ok")
        return redirect(url_for("config_page"))

    cfg = db.get_config(con)
    con.close()
    model_status = manager.get_status(cfg.get("model_path"))
    return render_template("config.html", cfg=cfg, model_status=model_status)


# ---------------------------------------------------------------------------
# Endpointy API (JSON) dla interaktywnego wizualizatora Logit Lens
# ---------------------------------------------------------------------------


@app.route("/api/presets")
def api_presets():
    return jsonify({"presets": get_presets()})


@app.route("/api/model/status")
def api_model_status():
    cfg = db.get_config()
    return jsonify(manager.get_status(cfg.get("model_path")))


@app.route("/api/model/load", methods=["POST"])
def api_model_load():
    cfg = db.get_config()
    body = request.get_json(silent=True) or {}
    path = (body.get("model_path") or "").strip() or cfg.get("model_path") or DEFAULT_MODEL_PATH
    try:
        manager.ensure_loaded(path)
        return jsonify({"ok": True, **manager.get_status(path)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), **manager.get_status(path)}), 400


@app.route("/api/model/unload", methods=["POST"])
def api_model_unload():
    st = manager.unload()
    return jsonify({"ok": True, **st})


@app.route("/api/suggest_candidates", methods=["POST"])
def api_suggest_candidates():
    cfg = db.get_config()
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    answer_word = (data.get("answer_word") or "").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "Brak promptu do wygenerowania kontr-kandydatów."}), 400

    winner_token_id = data.get("winner_token_id")
    try:
        winner_token_id = int(winner_token_id) if winner_token_id is not None else None
    except (TypeError, ValueError):
        winner_token_id = None

    exclude_words = _parse_candidates(data.get("exclude"))

    try:
        suggestion = suggest_distractor_candidates(
            prompt=prompt,
            answer_word=answer_word,
            winner_token_id=winner_token_id,
            exclude_words=exclude_words,
            count=2,
            model_path=cfg.get("model_path") or DEFAULT_MODEL_PATH,
            mgr=manager,
        )
        return jsonify({"ok": True, **suggestion})
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Błąd generowania kontr-kandydatów: {exc}"}), 500


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    cfg = db.get_config()
    data = request.get_json(silent=True)
    if data is None:
        data = request.form.to_dict()

    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "Wpisz tekst promptu do analizy Logit Lens."}), 400

    candidates_raw = data.get("candidates", "")
    candidates_list = _parse_candidates(candidates_raw)
    candidates_str = ", ".join(candidates_list)

    try:
        top_k = max(1, min(15, int(data.get("top_k", cfg.get("default_top_k", 5)))))
    except (TypeError, ValueError):
        top_k = 5

    try:
        max_new_tokens = max(
            0, min(20, int(data.get("max_new_tokens", cfg.get("default_max_new_tokens", 8))))
        )
    except (TypeError, ValueError):
        max_new_tokens = 8

    raw_mode = str(data.get("prompt_mode") or "").strip().lower()
    use_chat_template = bool(data.get("use_chat_template", False))
    if isinstance(data.get("use_chat_template"), str):
        use_chat_template = data["use_chat_template"].lower() in {"1", "true", "yes", "on"}

    if raw_mode in {"auto", "raw", "chat"}:
        prompt_mode = raw_mode
    elif "use_chat_template" in data:
        prompt_mode = "chat" if use_chat_template else "raw"
    else:
        prompt_mode = "auto"

    add_bos = data.get("add_bos", cfg.get("default_add_bos", True))
    if isinstance(add_bos, str):
        add_bos = add_bos.lower() in {"1", "true", "yes", "on"}

    apply_final_norm = data.get("apply_final_norm", True)
    if isinstance(apply_final_norm, str):
        apply_final_norm = apply_final_norm.lower() in {"1", "true", "yes", "on"}

    save_to_db = data.get("save_history", cfg.get("auto_save_history", True))
    if isinstance(save_to_db, str):
        save_to_db = save_to_db.lower() in {"1", "true", "yes", "on"}

    opts = LogitLensOptions(
        prompt=prompt,
        use_chat_template=bool(use_chat_template),
        prompt_mode=prompt_mode,
        system_prompt=str(data.get("system_prompt") or ""),
        add_bos=bool(add_bos),
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        apply_final_norm=bool(apply_final_norm),
        candidates=candidates_list,
        model_path=cfg.get("model_path") or DEFAULT_MODEL_PATH,
    )

    try:
        result = analyze_logit_lens(opts, mgr=manager)
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Błąd wykonania Logit Lens: {exc}"}), 500

    analysis_id = None
    if save_to_db:
        analysis_id = db.save_analysis(
            result=result,
            candidates_str=candidates_str,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
        )

    return jsonify(
        {
            "ok": True,
            "analysis_id": analysis_id,
            "result": result,
            "model_status": manager.get_status(cfg.get("model_path")),
        }
    )


@app.route("/api/analyses/<int:analysis_id>")
def api_get_analysis(analysis_id: int):
    rec = db.get_analysis(analysis_id)
    if rec is None:
        return jsonify({"ok": False, "error": f"Nie znaleziono analizy #{analysis_id}."}), 404
    res = rec.get("result") or {}
    if "got_graph" not in res and res.get("layers") and res.get("tokens"):
        res["got_graph"] = build_logit_lens_got_graph(
            tokens_meta=res.get("tokens", []),
            layers_output=res.get("layers", []),
            tracked_candidates=res.get("tracked_candidates", []),
            sublayers_focus=res.get("sublayers_focus", []),
            attn_raw_matrix=[],
            attn_eff_matrix=[],
            summary=res.get("summary", {}),
        )
    return jsonify({"ok": True, "analysis": rec})


@app.route("/api/analyses/<int:analysis_id>/export")
def api_export_analysis(analysis_id: int):
    rec = db.get_analysis(analysis_id)
    if rec is None:
        flash(f"Nie znaleziono analizy #{analysis_id}.", "error")
        return redirect(url_for("history_page"))
    payload = json.dumps(rec["result"], ensure_ascii=False, indent=2)
    return Response(
        payload,
        mimetype="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="bielik_logit_lens_{analysis_id:04d}.json"'
        },
    )


@app.route("/api/analyses/<int:analysis_id>/delete", methods=["POST"])
def api_delete_analysis(analysis_id: int):
    deleted = db.delete_analysis(analysis_id)
    if request.accept_mimetypes.best == "application/json" or request.is_json:
        return jsonify({"ok": deleted})
    flash(
        f"Usunięto zapis analizy #{analysis_id}." if deleted else "Rekord nie istniał.",
        "ok" if deleted else "error",
    )
    return redirect(url_for("history_page"))


if __name__ == "__main__":
    host = os.environ.get("BIELIK_VISUAL_WEB_HOST", os.environ.get("HOST", DEFAULT_HOST))
    port = int(os.environ.get("BIELIK_VISUAL_WEB_PORT", os.environ.get("PORT", "5009")))
    app.run(host=host, port=port, debug=os.environ.get("BIELIK_VISUAL_DEBUG") == "1")
