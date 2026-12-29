"""Tests for Milestone 15B: Daily Utility Dashboard UI Panels."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.config import Config  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


class _FakeClient:
    def chat_stream(self, *_a, **_kw):
        raise RuntimeError("unused")


def _http_get(url: str) -> tuple[int, str]:
    with urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post_json(url: str, body: dict, token: str) -> tuple[int, dict]:
    req = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Companion-Token": token},
        method="POST",
    )
    with urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestMilestone15B(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.extra = Path(self._tmp.name) / "extra_kb"
        self.root.mkdir(parents=True)
        self.extra.mkdir(parents=True)
        self.cfg = Config(workspace_root=self.root, knowledge_roots=(self.root.resolve(), self.extra.resolve()))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_static_html_js_css_served_and_guarded(self) -> None:
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=_FakeClient())
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            code, html = _http_get(f"{base}/")
            self.assertEqual(code, 200)
            for token in (
                'id="health-pill"',
                'data-drawer-tab="knowledge"',
                'data-drawer-tab="audit"',
                'id="tab-knowledge"',
                'id="tab-audit"',
                'id="mem-search-input"',
                'id="mem-filter-cat"',
                'id="kb-reindex-btn"',
                'src="/static/utility_panels.js"',
            ):
                self.assertIn(token, html)

            code, js = _http_get(f"{base}/static/utility_panels.js")
            self.assertEqual(code, 200)
            self.assertLessEqual(len(js.splitlines()), 260)
            self.assertIsNone(re.search(r"https?://", js), "External URL found in utility_panels.js")
            self.assertIn("document.hidden", js)
            self.assertIn("visibilitychange", js)
            self.assertIn("X-Companion-Token", js)
            self.assertNotIn("innerHTML", js)
            self.assertIn("/api/system/health", js)
            self.assertIn("/api/kb/roots", js)
            self.assertIn("/api/kb/search", js)
            self.assertIn("/api/audit", js)

            code, css = _http_get(f"{base}/static/layout.css")
            self.assertEqual(code, 200)
            self.assertIn(".health-pill.throttled", css)
            self.assertIn(".kb-root-path", css)
            m15b_css = css.split("/* Milestone 15B:", 1)[1]
            self.assertNotIn("backdrop-filter", m15b_css)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)

    def test_post_api_index_indexes_all_approved_roots(self) -> None:
        (self.root / "alpha.md").write_text("# Alpha\nPrimary workspace note zulu.\n", encoding="utf-8")
        (self.extra / "beta.md").write_text("# Beta\nSecondary folder note yankee.\n", encoding="utf-8")

        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=_FakeClient())
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with mock.patch.object(srv.bridge, "confirm", return_value=True):
                code, out = _http_post_json(f"{base}/api/index", {}, srv.bridge.token)
            self.assertEqual(code, 200)
            self.assertTrue(out["ok"], out)
            self.assertIn("Indexed: 2", str(out["result"]))

            with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots) as kb:
                self.assertTrue(kb.search("zulu"))
                self.assertTrue(kb.search("yankee"))
                st = kb.stats()
                self.assertEqual(st["per_root"][str(self.root.resolve())], 1)
                self.assertEqual(st["per_root"][str(self.extra.resolve())], 1)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
