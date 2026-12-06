"""Podstawowe testy smoke dla WebApp bielik_visual."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from webapp import app as webapp_module
from webapp import db


class TestWebApp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = db.DB_PATH
        db.DB_PATH = Path(self._tmp.name) / "test.db"
        db.init_db()
        webapp_module.app.config["TESTING"] = True
        self.client = webapp_module.app.test_client()

    def tearDown(self) -> None:
        db.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "bielik_visual")
        self.assertEqual(data["host"], "0.0.0.0")

    def test_default_bind_all_interfaces(self) -> None:
        self.assertEqual(webapp_module.DEFAULT_HOST, "0.0.0.0")

    def test_dashboard(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"bielik_visual", resp.data)

    def test_config_roundtrip(self) -> None:
        resp = self.client.post(
            "/config",
            data={"app_title": "Test Title", "environment": "test", "notes": "hello"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Test Title", resp.data)


if __name__ == "__main__":
    unittest.main()
