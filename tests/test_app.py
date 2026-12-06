"""Testy jednostkowe i API dla WebApp bielik_visual (Flask + SQLite WAL + Logit Lens)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.test_logit_lens import build_tiny_mlx_llama
from webapp import app as webapp_module
from webapp import db


class TestWebApp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = db.DB_PATH
        db.DB_PATH = Path(self._tmp.name) / "test.db"
        db.init_db()
        model, tok = build_tiny_mlx_llama()
        webapp_module.manager.set_mock_bundle(model, tok)
        webapp_module.app.config["TESTING"] = True
        self.client = webapp_module.app.test_client()

    def tearDown(self) -> None:
        webapp_module.manager.unload()
        db.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "bielik_visual")
        self.assertEqual(data["host"], "0.0.0.0")
        self.assertTrue(data["model_loaded"])

    def test_default_bind_all_interfaces(self) -> None:
        self.assertEqual(webapp_module.DEFAULT_HOST, "0.0.0.0")

    def test_pages_render_without_external_cdn(self) -> None:
        for route in ("/", "/guide", "/history", "/config"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Błąd renderowania {route}")
            html = resp.data.decode("utf-8")
            self.assertIn("bielik_visual", html)
            self.assertNotIn("https://cdn.", html)
            self.assertNotIn("unpkg.com", html)
            self.assertNotIn("jsdelivr.net", html)

    def test_config_roundtrip(self) -> None:
        resp = self.client.post(
            "/config",
            data={"app_title": "Test Title", "environment": "test", "notes": "hello"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Test Title", resp.data)

    def test_api_analyze_and_sqlite_history_lifecycle(self) -> None:
        # Przebieg 1 (bez kandydatów) -> odczyt odpowiedzi modelu
        p1_resp = self.client.post(
            "/api/analyze",
            json={
                "prompt": "Stolicą Polski jest",
                "candidates": [],
                "top_k": 4,
                "max_new_tokens": 2,
                "add_bos": True,
                "save_history": False,
            },
        )
        self.assertEqual(p1_resp.status_code, 200)
        p1 = p1_resp.get_json()
        self.assertTrue(p1["ok"])
        self.assertIsNone(p1["analysis_id"])

        # Dobór 2 błędnych/zbliżonych kandydatów przez model
        sug_resp = self.client.post(
            "/api/suggest_candidates",
            json={
                "prompt": "Stolicą Polski jest",
                "answer_word": p1["result"]["summary"]["answer_word"],
                "winner_token_id": p1["result"]["summary"]["winner_token_id"],
            },
        )
        self.assertEqual(sug_resp.status_code, 200)
        sug = sug_resp.get_json()
        self.assertTrue(sug["ok"])
        self.assertEqual(len(sug["distractors"]), 2)

        # Przebieg 2 (ze śledzeniem 2 kontr-kandydatów między warstwami i zapisem do SQLite)
        resp = self.client.post(
            "/api/analyze",
            json={
                "prompt": "Stolicą Polski jest",
                "candidates": sug["distractors"],
                "top_k": 4,
                "max_new_tokens": 2,
                "add_bos": True,
                "save_history": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["ok"])
        analysis_id = payload["analysis_id"]
        self.assertIsInstance(analysis_id, int)
        self.assertEqual(payload["result"]["summary"]["num_layers"], 4)
        self.assertEqual(len(payload["result"]["tracked_candidates"]), 3)

        # Odczyt zapisanej analizy z SQLite
        get_resp = self.client.get(f"/api/analyses/{analysis_id}")
        self.assertEqual(get_resp.status_code, 200)
        saved = get_resp.get_json()
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["analysis"]["prompt"], "Stolicą Polski jest")

        # Eksport pliku JSON
        exp_resp = self.client.get(f"/api/analyses/{analysis_id}/export")
        self.assertEqual(exp_resp.status_code, 200)
        self.assertIn("application/json", exp_resp.content_type)

        # Usunięcie z bazy
        del_resp = self.client.post(
            f"/api/analyses/{analysis_id}/delete", headers={"Accept": "application/json"}
        )
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.get_json()["ok"])


if __name__ == "__main__":
    unittest.main()
