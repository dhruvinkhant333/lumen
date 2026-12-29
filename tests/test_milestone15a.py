"""Tests for Milestone 15A: Daily Utility Backend & APIs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.actions.tools import get_system_health, register_default_tools  # noqa: E402
from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config, validate_knowledge_root  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex, pdf_supported  # noqa: E402
from assistant.permissions.registry import PermissionRegistry  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


class _FakeClient:
    def chat_stream(self, *_a, **_kw):
        raise RuntimeError("unused")


def _http_json(url: str, *, method: str = "GET", body: dict | None = None, token: str | None = None) -> tuple[int, dict]:
    headers: dict[str, str] = {}
    data: bytes | None = None
    if token is not None:
        headers["X-Companion-Token"] = token
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestMilestone15A(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.extra = Path(self._tmp.name) / "extra_proj"
        self.outside = Path(self._tmp.name) / "outside_proj"
        self.root.mkdir(parents=True)
        self.extra.mkdir(parents=True)
        self.outside.mkdir(parents=True)
        self.cfg = Config(workspace_root=self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_guardrails_line_count_and_prompt_words(self) -> None:
        server_lines = len((REPO_ROOT / "src" / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 700)
        prompt = build_system_prompt(self.cfg)
        self.assertLessEqual(len(prompt.split()), 220)
        self.assertIn("save_note {title, content}", prompt)

    def test_get_system_health_parsing_and_throttle_flags(self) -> None:
        def _fake_run(cmd, cwd=None):
            if cmd[0] == "free":
                return 0, "              total used free\nMem:          16000 8000 4000", ""
            if cmd[0] == "df":
                return 0, "Filesystem Size Used Avail Use% Mounted on\n/dev/nvme0n1 200G 120G 80G 60% /home", ""
            if cmd[0] == "nvidia-smi":
                return 0, "P5, 810 MHz, 3214 MiB, 6144 MiB, 54.4", ""
            return None, "", "n/a"

        with mock.patch("assistant.actions.tools._run_cmd", side_effect=_fake_run):
            h = get_system_health(self.cfg)

        self.assertEqual(h["ram"]["used_mb"], 8000)
        self.assertEqual(h["ram"]["total_mb"], 16000)
        self.assertEqual(h["disk"]["used"], "120G")
        self.assertEqual(h["disk"]["avail"], "80G")
        self.assertEqual(h["disk"]["pct"], "60%")
        self.assertTrue(h["gpu"]["available"])
        self.assertEqual(h["gpu"]["pstate"], "P5")
        self.assertEqual(h["gpu"]["mem_clk_mhz"], 810)
        self.assertEqual(h["gpu"]["vram_used_mib"], 3214)
        self.assertEqual(h["gpu"]["vram_total_mib"], 6144)
        self.assertEqual(h["gpu"]["temp_c"], 54)
        self.assertTrue(h["gpu"]["throttled"])
        self.assertTrue(bool(h["gpu"]["warning"]))

        # Healthy P0 / 7001 MHz clock is not throttled.
        def _healthy_run(cmd, cwd=None):
            if cmd[0] == "nvidia-smi":
                return 0, "P0, 7001 MHz, 2100 MiB, 6144 MiB, 48", ""
            return _fake_run(cmd, cwd=cwd)

        with mock.patch("assistant.actions.tools._run_cmd", side_effect=_healthy_run):
            ok_h = get_system_health(self.cfg)
        self.assertFalse(ok_h["gpu"]["throttled"])
        self.assertEqual(ok_h["gpu"]["warning"], "")

        # P2 with 810 MHz memory clock still flags throttle.
        with mock.patch(
            "assistant.actions.tools._run_cmd",
            side_effect=lambda cmd, cwd=None: (0, "P2, 810 MHz, 2000 MiB, 6144 MiB, 50", "") if cmd[0] == "nvidia-smi" else _fake_run(cmd, cwd=cwd),
        ):
            low_clk = get_system_health(self.cfg)
        self.assertTrue(low_clk["gpu"]["throttled"])

        # Missing nvidia-smi gracefully reports available=False.
        with mock.patch(
            "assistant.actions.tools._run_cmd",
            side_effect=lambda cmd, cwd=None: (None, "", "n/a") if cmd[0] == "nvidia-smi" else _fake_run(cmd, cwd=cwd),
        ):
            no_gpu = get_system_health(self.cfg)
        self.assertFalse(no_gpu["gpu"]["available"])
        self.assertFalse(no_gpu["gpu"]["throttled"])

    def test_validate_knowledge_root_and_config_merge(self) -> None:
        a_file = self.root / "file.txt"
        a_file.write_text("hi", encoding="utf-8")
        ssh_dir = Path(self._tmp.name) / ".ssh"
        ssh_dir.mkdir()
        env_dir = Path(self._tmp.name) / ".env"
        env_dir.mkdir()

        for bad in (
            "/",
            str(Path.home()),
            str(ssh_dir),
            str(env_dir),
            str(Path(self._tmp.name) / ".gnupg"),
            str(Path(self._tmp.name) / ".aws"),
            str(a_file),
            str(Path(self._tmp.name) / "does_not_exist"),
            "",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                validate_knowledge_root(bad)

        self.assertEqual(validate_knowledge_root(self.extra), self.extra.resolve())

        (self.root / "data").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "companion.json").write_text(
            json.dumps({"knowledge": {"roots": [str(self.extra), str(Path.home())]}}),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"COMPANION_KNOWLEDGE_ROOTS": str(self.outside)}):
            merged_cfg = Config(workspace_root=self.root)
        self.assertEqual(merged_cfg.knowledge_roots[0], self.root.resolve())
        self.assertIn(self.extra.resolve(), merged_cfg.knowledge_roots)
        self.assertIn(self.outside.resolve(), merged_cfg.knowledge_roots)
        self.assertNotIn(Path.home().resolve(), merged_cfg.knowledge_roots)

    def test_knowledge_index_pdf_mocked_skip_and_multi_root(self) -> None:
        (self.root / "README.md").write_text("# RootDoc\nWorkspace unique alpha.\n", encoding="utf-8")
        (self.extra / "README.md").write_text("# ExtraDoc\nSecondary unique beta.\n", encoding="utf-8")
        pdf_file = self.root / "guide.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 fake bytes")

        # When pdftotext is absent, PDFs are skipped gracefully with zero error.
        with mock.patch("assistant.knowledge.index.shutil.which", return_value=None):
            self.assertFalse(pdf_supported())
            with KnowledgeIndex(self.cfg.knowledge_db_path, (self.root, self.extra)) as kb:
                self.assertFalse(kb.pdf_supported())
                res = kb.index_all_roots()
                self.assertEqual(res["roots_indexed"], 2)
                self.assertEqual(res["indexed"], 2)
                st = kb.stats()
                self.assertEqual(st["per_root"][str(self.root.resolve())], 1)
                self.assertEqual(st["per_root"][str(self.extra.resolve())], 1)
                self.assertFalse(st["pdf_supported"])
                self.assertTrue(kb.search("alpha"))
                self.assertTrue(kb.search("beta"))

        # When pdftotext is present, extracted text is chunked and indexed.
        fake_proc = subprocess.CompletedProcess(
            args=["/usr/bin/pdftotext"],
            returncode=0,
            stdout="Quarterly roadmap zephyr milestone details.\n",
            stderr="",
        )
        with (
            mock.patch("assistant.knowledge.index.shutil.which", return_value="/usr/bin/pdftotext"),
            mock.patch("assistant.knowledge.index.subprocess.run", return_value=fake_proc) as run_mock,
        ):
            self.assertTrue(pdf_supported())
            with KnowledgeIndex(self.cfg.knowledge_db_path, (self.root, self.extra)) as kb:
                res = kb.index_path(self.root)
                self.assertEqual(res["indexed"], 1)
                self.assertTrue(run_mock.called)
                call_args = run_mock.call_args
                self.assertEqual(call_args.args[0], ["/usr/bin/pdftotext", "-layout", str(pdf_file.resolve()), "-"])
                self.assertFalse(call_args.kwargs.get("shell"))
                hits = kb.search("zephyr")
                self.assertTrue(any(h["path"] == "guide.pdf" for h in hits))

        # Timeout or empty output skips cleanly with zero error.
        empty_pdf = self.extra / "empty.pdf"
        empty_pdf.write_bytes(b"%PDF-1.4 empty")
        with (
            mock.patch("assistant.knowledge.index.shutil.which", return_value="/usr/bin/pdftotext"),
            mock.patch("assistant.knowledge.index.subprocess.run", side_effect=subprocess.TimeoutExpired("pdftotext", 15)),
        ):
            with KnowledgeIndex(self.cfg.knowledge_db_path, (self.root, self.extra)) as kb:
                res = kb.index_path(self.extra)
                self.assertEqual(res["indexed"], 0)

    def test_save_note_confirm_traversal_and_multi_root_git_status(self) -> None:
        cfg = Config(workspace_root=self.root, knowledge_roots=(self.root.resolve(), self.extra.resolve()))
        previews: list[str] = []

        def _deny(preview: str) -> bool:
            previews.append(preview)
            return False

        reg = PermissionRegistry(cfg.workspace_root, cfg.audit_log, confirm_cb=_deny)
        register_default_tools(reg, cfg)

        # Denied save_note shows preview with rel path, title, byte size, and writes nothing.
        denied = reg.execute("save_note", {"title": "Sprint Planning!!", "content": "Ship Milestone 15A."})
        self.assertEqual(denied["status"], "denied")
        self.assertEqual(len(previews), 1)
        expected_date = datetime.now().strftime("%Y-%m-%d")
        expected_rel = f"data/notes/{expected_date}_sprint-planning.md"
        self.assertIn(expected_rel, previews[0])
        self.assertIn("Sprint Planning!!", previews[0])
        self.assertIn("bytes", previews[0])
        self.assertFalse((cfg.workspace_root / expected_rel).exists())

        # Traversal in title is blocked.
        trav = reg.execute("save_note", {"title": "../../evil", "content": "nope"}, confirm_cb=lambda _p: True)
        self.assertEqual(trav["status"], "denied")

        # Approved save_note writes dated markdown file under data/notes/.
        approved = reg.execute("save_note", {"title": "Sprint Planning!!", "content": "Ship Milestone 15A."}, confirm_cb=lambda _p: True)
        self.assertTrue(approved["ok"])
        saved_file = cfg.workspace_root / expected_rel
        self.assertTrue(saved_file.is_file())
        self.assertIn("# Sprint Planning!!", saved_file.read_text(encoding="utf-8"))
        self.assertIn("Ship Milestone 15A.", saved_file.read_text(encoding="utf-8"))

        # Multi-root git_status allows approved extra root and rejects outside root.
        with mock.patch("assistant.actions.tools._git_status", return_value="Status:\n## main") as gs:
            ok_git = reg.execute("git_status", {"path": str(self.extra)})
        self.assertTrue(ok_git["ok"])
        gs.assert_called_once_with(self.extra.resolve())

        bad_git = reg.execute("git_status", {"path": str(self.outside)})
        self.assertEqual(bad_git["status"], "denied")

    def test_http_endpoints_health_kb_roots_search_and_audit(self) -> None:
        (self.root / "notes.md").write_text("# Daily\nOrchestrate local utility endpoints.\n", encoding="utf-8")
        with KnowledgeIndex(self.cfg.knowledge_db_path, (self.root,)) as kb:
            kb.index_all_roots()

        reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
        for i in range(110):
            reg.log_audit("test_tool", "read_only", {"token": "super-secret", "i": i}, "allowed", "ok")

        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=_FakeClient())
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            # GET /api/system/health uses 5-second TTL cache.
            with mock.patch(
                "assistant.actions.tools.get_system_health",
                return_value={"ram": {"used_mb": 1, "total_mb": 2, "summary": "1/2 MB"}, "disk": {"used": "1G", "avail": "2G", "pct": "33%", "summary": "1G"}, "gpu": {"available": True, "pstate": "P0", "mem_clk_mhz": 7001, "vram_used_mib": 500, "vram_total_mib": 6144, "temp_c": 45, "throttled": False, "warning": ""}},
            ) as h_mock:
                code1, h1 = _http_json(f"{base}/api/system/health")
                code2, h2 = _http_json(f"{base}/api/system/health")
                self.assertEqual((code1, code2), (200, 200))
                self.assertEqual(h1, h2)
                self.assertEqual(h_mock.call_count, 1)

            # GET /api/kb/roots reports workspace root, total_entries, pdf_supported.
            code, roots_data = _http_json(f"{base}/api/kb/roots")
            self.assertEqual(code, 200)
            self.assertEqual(len(roots_data["roots"]), 1)
            self.assertTrue(roots_data["roots"][0]["is_workspace"])
            self.assertGreaterEqual(roots_data["total_entries"], 1)
            self.assertIn("pdf_supported", roots_data)

            # POST /api/kb/roots requires CSRF token.
            code, _ = _http_json(f"{base}/api/kb/roots", method="POST", body={"action": "add", "path": str(self.extra)})
            self.assertEqual(code, 403)

            # POST /api/kb/roots blocks invalid root and removing workspace_root.
            code, _ = _http_json(f"{base}/api/kb/roots", method="POST", body={"action": "add", "path": "/"}, token=srv.bridge.token)
            self.assertEqual(code, 400)
            code, _ = _http_json(f"{base}/api/kb/roots", method="POST", body={"action": "remove", "path": str(self.root)}, token=srv.bridge.token)
            self.assertEqual(code, 400)

            # POST /api/kb/roots add persists to data/companion.json and updates live cfg.
            code, added = _http_json(f"{base}/api/kb/roots", method="POST", body={"action": "add", "path": str(self.extra)}, token=srv.bridge.token)
            self.assertEqual(code, 200)
            self.assertTrue(added["ok"])
            self.assertEqual(len(added["roots"]), 2)
            persisted = json.loads((self.root / "data" / "companion.json").read_text(encoding="utf-8"))
            self.assertIn(str(self.extra.resolve()), persisted["knowledge"]["roots"])
            self.assertIn(self.extra.resolve(), srv.bridge.cfg.knowledge_roots)

            # POST /api/kb/roots remove deletes extra root cleanly.
            code, removed = _http_json(f"{base}/api/kb/roots", method="POST", body={"action": "remove", "path": str(self.extra)}, token=srv.bridge.token)
            self.assertEqual(code, 200)
            self.assertEqual(len(removed["roots"]), 1)

            # GET /api/kb/search returns query + hits.
            code, sr = _http_json(f"{base}/api/kb/search?q=Orchestrate&limit=5")
            self.assertEqual(code, 200)
            self.assertEqual(sr["query"], "Orchestrate")
            self.assertTrue(any(h["path"] == "notes.md" for h in sr["hits"]))

            # GET /api/audit caps at 100 entries and preserves redaction.
            code, aud = _http_json(f"{base}/api/audit?limit=500")
            self.assertEqual(code, 200)
            self.assertEqual(len(aud["entries"]), 100)
            self.assertEqual(aud["entries"][-1]["args"]["token"], "[REDACTED]")
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
