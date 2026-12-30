"""Milestone 19 tests: Student Study Mode & safe drop-in custom tool loader."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.actions.custom_tools import load_custom_tools, register_custom_tools, validate_manifest  # noqa: E402
from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.permissions.registry import PermissionRegistry  # noqa: E402
from assistant.ui.chat_pipeline import STUDY_MODES, build_study_mode_note, normalize_study_mode  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


def _http_json(method: str, url: str, body: dict | None = None, token: str | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if token:
        headers["X-Companion-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_sse(url: str, body: dict, token: str) -> tuple[int, list[tuple[str, dict]]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Companion-Token": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            events: list[tuple[str, dict]] = []
            ev_name = "message"
            for line in raw.splitlines():
                if line.startswith("event: "):
                    ev_name = line[7:].strip()
                elif line.startswith("data: "):
                    events.append((ev_name, json.loads(line[6:].strip())))
            return resp.status, events
    except urllib.error.HTTPError as err:
        return err.code, [("error", json.loads(err.read().decode("utf-8")))]


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


class _RecordingStreamOllama:
    def __init__(self, reply: str = "Here is the grounded answer.") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat_stream(self, messages, on_token=None, think=False, **_kw):
        self.calls.append(list(messages))
        if on_token is not None:
            on_token(self.reply)
        return OllamaResult(ok=True, content=self.reply, model="qwen3.5:4b")

    def chat(self, messages, **_kw):
        self.calls.append(list(messages))
        return OllamaResult(ok=True, content='{"speak_mode":"none","camera":"keep","move_place":null,"move_anchor":null}', model="qwen3.5:4b")


class TestMilestone19(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = Config(
            workspace_root=self.root,
            knowledge_roots=(self.root,),
            feature_worlds_3d=False,
            feature_life_routines=False,
            feature_auto_lessons=False,
        )
        self.data_dir = self.cfg.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _start_server(self, client=None):
        srv = create_server(self.cfg, port=0, client=client)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th, f"http://127.0.0.1:{srv.server_port}", srv.bridge.token

    def _stop_server(self, srv, th) -> None:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    def test_study_mode_notes_and_system_prompt_budget(self) -> None:
        self.assertLessEqual(len(build_system_prompt().split()), 220)
        self.assertEqual(normalize_study_mode("off"), "off")
        self.assertEqual(normalize_study_mode("QUIZ"), "quiz")
        self.assertEqual(normalize_study_mode("invalid"), "off")
        self.assertEqual(build_study_mode_note("off"), "")
        for mode in ("explore", "quiz", "debug"):
            self.assertIn(mode, STUDY_MODES)
            note = build_study_mode_note(mode)
            self.assertTrue(note)
            self.assertLessEqual(len(note.split()), 35)

    def test_chat_study_mode_injection_and_persistence(self) -> None:
        sample = self.root / "algo.py"
        sample.write_text("def binary_search(arr, target):\n    return -1\n", encoding="utf-8")
        kb = KnowledgeIndex(self.cfg.knowledge_db_path, (self.root,))
        try:
            kb.index_all_roots()
        finally:
            kb.close()

        client = _RecordingStreamOllama("Let us check algo.py:1.")
        srv, th, base, tok = self._start_server(client=client)
        try:
            # Invalid study_mode rejected
            code, err = _http_json("POST", f"{base}/api/chat", {"message": "hi", "study_mode": "chaos"}, token=tok)
            self.assertEqual(code, 400)
            self.assertFalse(err["ok"])

            # Normal casual chat ("off") has zero study mode note
            code, _evs = _http_sse(f"{base}/api/chat", {"message": "hey there", "study_mode": "off"}, tok)
            self.assertEqual(code, 200)
            sys_static_off = client.calls[-1][0]["content"]
            turn_rule_off = client.calls[-1][-2]["content"]
            self.assertNotIn("Study mode", sys_static_off)
            self.assertNotIn("Study mode", turn_rule_off)

            # Explore injects transient note AFTER static system prompt (KB present in user content)
            code, _evs = _http_sse(f"{base}/api/chat", {"message": "explain binary_search in algo.py", "study_mode": "explore"}, tok)
            self.assertEqual(code, 200)
            self.assertNotIn("Study mode", client.calls[-1][0]["content"])
            self.assertIn("Study mode (Explore):", client.calls[-1][-2]["content"])

            # Quiz persists when omitted & suppresses anti-question note
            code, evs = _http_sse(f"{base}/api/chat", {"message": "quiz me", "study_mode": "quiz"}, tok)
            self.assertEqual(code, 200)
            self.assertIn("Study mode (Quiz):", client.calls[-1][-2]["content"])
            self.assertNotIn("Do NOT include a question mark", client.calls[-1][-2]["content"])
            done_data = next(d for e, d in evs if e == "done")
            self.assertEqual(done_data.get("study_mode"), "quiz")

            code, _evs = _http_sse(f"{base}/api/chat", {"message": "my answer is O(log n)"}, tok)
            self.assertEqual(code, 200)
            self.assertIn("Study mode (Quiz):", client.calls[-1][-2]["content"])

            # Debug mode
            code, _evs = _http_sse(f"{base}/api/chat", {"message": "debug binary_search", "study_mode": "debug"}, tok)
            self.assertEqual(code, 200)
            self.assertIn("Study mode (Debug):", client.calls[-1][-2]["content"])

            # New session resets study_mode back to off
            code, _ = _http_json("POST", f"{base}/api/session/new", {}, token=tok)
            self.assertEqual(code, 200)
            code, _evs = _http_sse(f"{base}/api/chat", {"message": "hey again"}, tok)
            self.assertEqual(code, 200)
            self.assertNotIn("Study mode", client.calls[-1][-2]["content"])
        finally:
            self._stop_server(srv, th)

    def test_custom_tools_validation_and_missing_dir(self) -> None:
        self.assertEqual(load_custom_tools(self.data_dir), ([], []))

        bad_cases = [
            {"name": "git_status", "description": "collide", "command": ["echo", "ok"], "level": "read_only"},
            {"name": "bad-name!", "description": "bad", "command": ["echo", "ok"], "level": "read_only"},
            {"name": "too_long", "description": "x" * 161, "command": ["echo", "ok"], "level": "read_only"},
            {"name": "auto_ok", "description": "bad level", "command": ["echo", "ok"], "level": "auto_allow"},
            {"name": "sh_c", "description": "shell -c", "command": ["bash", "-c", "ls"], "level": "read_only"},
            {"name": "sh_lc", "description": "shell -lc", "command": ["/bin/sh", "-lc", "ls"], "level": "read_only"},
            {"name": "env_sh", "description": "env bash -c", "command": ["env", "bash", "-c", "ls"], "level": "read_only"},
            {"name": "use_sudo", "description": "sudo", "command": ["sudo", "ls"], "level": "confirm_write"},
            {"name": "use_rm", "description": "rm", "command": ["rm", "-rf", "/tmp/x"], "level": "confirm_write"},
            {"name": "use_dd", "description": "dd", "command": ["dd", "if=/dev/zero"], "level": "confirm_write"},
            {"name": "use_mkfs", "description": "mkfs", "command": ["mkfs.ext4", "/dev/sda1"], "level": "confirm_write"},
            {"name": "env_rm", "description": "env rm", "command": ["env", "rm", "foo"], "level": "confirm_write"},
            {"name": "str_cmd", "description": "not list", "command": "echo hi", "level": "read_only"},
        ]
        for case in bad_cases:
            spec, err = validate_manifest(case)
            self.assertIsNone(spec, f"Should reject {case}")
            self.assertTrue(err)

        ok_low, _ = validate_manifest({"name": "t_low", "description": "ok", "command": ["echo", "1"], "level": "read_only", "timeout_s": 0})
        ok_hi, _ = validate_manifest({"name": "t_hi", "description": "ok", "command": ["echo", "1"], "level": "read_only", "timeout_s": 99})
        ok_def, _ = validate_manifest({"name": "t_def", "description": "ok", "command": ["echo", "1"], "level": "read_only"})
        self.assertEqual(ok_low["timeout_s"], 1)
        self.assertEqual(ok_hi["timeout_s"], 15)
        self.assertEqual(ok_def["timeout_s"], 8)

    def test_custom_tools_register_execute_audit_and_api(self) -> None:
        tdir = self.data_dir / "custom_tools"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "01_echo.json").write_text(json.dumps({
            "name": "secret_echo",
            "description": "Print a test value with secret redaction.",
            "command": [sys.executable, "-c", "print('ok sk-1234567890abcdefghijklmnop')"],
            "level": "read_only",
            "timeout_s": 5,
        }), encoding="utf-8")
        (tdir / "02_write.json").write_text(json.dumps({
            "name": "confirm_echo",
            "description": "Write-tier test custom tool.",
            "command": [sys.executable, "-c", "print('confirmed')"],
            "level": "confirm_write",
        }), encoding="utf-8")
        (tdir / "03_bad_sudo.json").write_text(json.dumps({
            "name": "evil_sudo",
            "description": "Blocked command.",
            "command": ["sudo", "whoami"],
            "level": "confirm_write",
        }), encoding="utf-8")
        (tdir / "04_dup.json").write_text(json.dumps({
            "name": "secret_echo",
            "description": "Duplicate name.",
            "command": ["echo", "dup"],
            "level": "read_only",
        }), encoding="utf-8")

        reg = PermissionRegistry(self.root, self.cfg.audit_log)
        specs, warnings = register_custom_tools(reg, self.cfg)
        self.assertEqual([s["name"] for s in specs], ["secret_echo", "confirm_echo"])
        self.assertEqual(len(warnings), 2)

        # Verify shell=False is passed strictly and secret stdout is redacted
        import subprocess
        orig_run = subprocess.run
        seen_shell = []
        def _spy_run(*args, **kwargs):
            seen_shell.append(kwargs.get("shell"))
            return orig_run(*args, **kwargs)

        with mock.patch("assistant.actions.custom_tools.subprocess.run", side_effect=_spy_run):
            res_ro = reg.execute("secret_echo")
        self.assertTrue(res_ro["ok"])
        self.assertEqual(seen_shell, [False])
        self.assertIn("[REDACTED", res_ro["result"])
        self.assertNotIn("sk-1234567890", res_ro["result"])

        # Confirm-write enforces approval gate
        denied = reg.execute("confirm_echo", confirm_cb=lambda _p: False)
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["status"], "denied")
        allowed = reg.execute("confirm_echo", confirm_cb=lambda _p: "once")
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["result"], "confirmed")

        # Audit log records executions
        audit_entries = reg.read_audit(limit=10)
        self.assertTrue(any(e["tool"] == "secret_echo" and e["outcome"] == "ok" for e in audit_entries))
        self.assertTrue(any(e["tool"] == "confirm_echo" and e["decision"] == "denied" for e in audit_entries))
        self.assertTrue(any(e["tool"] == "confirm_echo" and e["decision"] == "allowed_once" for e in audit_entries))

        # GET /api/tools/custom exposes name/description/level + warnings (no raw command)
        srv, th, base, _tok = self._start_server()
        try:
            code, data = _http_json("GET", f"{base}/api/tools/custom")
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(len(data["tools"]), 2)
            self.assertEqual(set(data["tools"][0].keys()), {"name", "description", "level"})
            self.assertEqual(len(data["warnings"]), 2)
        finally:
            self._stop_server(srv, th)

    def test_ui_contracts_and_guardrails(self) -> None:
        html = (REPO_ROOT / "src/assistant/ui/static/index.html").read_text(encoding="utf-8")
        hv_js = (REPO_ROOT / "src/assistant/ui/static/hybrid_vision.js").read_text(encoding="utf-8")
        app_js = (REPO_ROOT / "src/assistant/ui/static/app.js").read_text(encoding="utf-8")
        settings_js = (REPO_ROOT / "src/assistant/ui/static/settings.js").read_text(encoding="utf-8")
        css = (REPO_ROOT / "src/assistant/ui/static/layout.css").read_text(encoding="utf-8")

        for needle in (
            'id="chat-tools-popover"',
            'data-study-mode="off"',
            'data-study-mode="explore"',
            'data-study-mode="quiz"',
            'data-study-mode="debug"',
            'id="info-custom-tools"',
        ):
            self.assertIn(needle, html)
        self.assertIn("study_mode", app_js)
        self.assertIn("getStudyMode", hv_js)
        self.assertIn("/api/tools/custom", settings_js)
        self.assertNotIn("innerHTML", hv_js)
        self.assertNotIn("innerHTML", settings_js)
        self.assertNotRegex(hv_js, r"https?://")
        self.assertNotIn("backdrop-filter", css.split("/* Milestone 19:", 1)[1])

        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 600)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/actions/custom_tools.py").read_text(encoding="utf-8").splitlines()), 160)
        self.assertLessEqual(len(hv_js.splitlines()), 240)
        self.assertLessEqual(len(build_system_prompt().split()), 220)


if __name__ == "__main__":
    unittest.main()
