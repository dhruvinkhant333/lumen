"""Milestone 17 tests: voice barge-in/cancel, 3-tier approvals, async background job queue."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.actions.task_center import TaskCenter  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.permissions.registry import LEVEL_CONFIRM_WRITE, PermissionRegistry  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402
from assistant.voice.audio import register_playback_proc, unregister_playback_proc  # noqa: E402
from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer  # noqa: E402


def _http_json(
    method: str,
    url: str,
    body: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict]:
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


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for blk in raw.split("\n\n"):
        ev = "message"
        data_raw = ""
        for line in blk.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((ev, json.loads(data_raw)))
    return events


class _SlowCancelLLM:
    def __init__(self, trigger_cancel: threading.Event) -> None:
        self.trigger_cancel = trigger_cancel

    def chat_stream(self, _messages, think: bool = False, on_token=None, **_kw):
        if on_token is not None:
            on_token("First ")
            self.trigger_cancel.wait(timeout=2.0)
            on_token("second ")
        return OllamaResult(ok=True, model="stub", content="First second", error=None)


class _DummyLLM:
    def chat_stream(self, _messages, think: bool = False, on_token=None, **_kw):
        if on_token is not None:
            on_token("Hello there.")
        return OllamaResult(ok=True, model="stub", content="Hello there.", error=None)


class TestMilestone17(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = Config(workspace_root=self.root)
        self.data_dir = self.cfg.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self, client=None):
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=client or _DummyLLM())
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}", t

    def _stop_server(self, srv, t) -> None:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)

    def test_voice_cancel_csrf_playback_and_queue_drain(self) -> None:
        srv, base, t = self._start_server()
        try:
            code, _ = _http_json("POST", f"{base}/api/voice/cancel", {})
            self.assertEqual(code, 403)

            code_idle, out_idle = _http_json("POST", f"{base}/api/voice/cancel", {}, token=srv.bridge.token)
            self.assertEqual(code_idle, 200)
            self.assertTrue(out_idle["ok"])
            self.assertFalse(out_idle["cancelled"])

            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.PIPE)
            register_playback_proc(proc)
            try:
                ks = KokoroSentenceStreamer(self.cfg, synth_fn=lambda *_a, **_k: (b"", 0, []))
                ks._sent_q.put(("One.", None))
                ks._sent_q.put(("Two.", None))
                srv.bridge.begin_turn()
                srv.bridge.set_active_streamer(ks)

                code_c, out_c = _http_json("POST", f"{base}/api/voice/cancel", {}, token=srv.bridge.token)
                self.assertEqual(code_c, 200)
                self.assertTrue(out_c["ok"])
                self.assertTrue(out_c["cancelled"])
                self.assertTrue(srv.bridge.cancel_event.is_set())
                self.assertTrue(ks.cancel_event.is_set())
                self.assertIsNotNone(proc.poll())
                self.assertIsNone(ks._sent_q.get_nowait())
                with self.assertRaises(queue.Empty):
                    ks._sent_q.get_nowait()
            finally:
                unregister_playback_proc(proc)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)
                if proc.stdin is not None:
                    proc.stdin.close()
        finally:
            self._stop_server(srv, t)

    def test_chat_abort_emits_cancelled_done_and_resets_on_next_turn(self) -> None:
        trigger = threading.Event()
        srv, base, t = self._start_server(client=_SlowCancelLLM(trigger))
        try:
            events: list[tuple[str, dict]] = []

            def _emit(ev: str, data: dict) -> None:
                events.append((ev, data))
                if ev == "token":
                    srv.bridge.cancel_active_turn()
                    trigger.set()

            with mock.patch("assistant.ui.chat_pipeline.route_turn_intent", return_value={
                "move_place": None, "move_anchor": None, "camera": "keep",
                "speak_mode": "none", "say_text": "", "clean_prompt": "hello",
            }):
                srv.bridge.run_chat("hello", "off", _emit)

            done_ev = [d for e, d in events if e == "done"]
            self.assertEqual(len(done_ev), 1)
            self.assertTrue(done_ev[0].get("cancelled"))
            self.assertEqual(srv.bridge.state, "IDLE")

            events2: list[tuple[str, dict]] = []
            srv.bridge._client_override = _DummyLLM()
            with mock.patch("assistant.ui.chat_pipeline.route_turn_intent", return_value={
                "move_place": None, "move_anchor": None, "camera": "keep",
                "speak_mode": "none", "say_text": "", "clean_prompt": "next",
            }):
                srv.bridge.run_chat("next", "off", lambda e, d: events2.append((e, d)))
            done2 = [d for e, d in events2 if e == "done"]
            self.assertEqual(len(done2), 1)
            self.assertFalse(done2[0].get("cancelled", False))
            self.assertFalse(srv.bridge.cancel_event.is_set())
        finally:
            self._stop_server(srv, t)

    def test_three_tier_approvals_persist_revoke_and_keep_path_guards(self) -> None:
        prompts: list[str] = []
        reg = PermissionRegistry(self.root, self.cfg.audit_log)
        reg.register(
            "write_safe",
            LEVEL_CONFIRM_WRITE,
            lambda a: reg.safe_path(a["path"]).write_text("ok", encoding="utf-8") or "wrote",
            preview=lambda a: f"write {a['path']}",
        )

        # once -> asks again on 2nd call
        def _once_cb(p: str) -> str:
            prompts.append(p)
            return "once"

        self.assertTrue(reg.execute("write_safe", {"path": "a.txt"}, confirm_cb=_once_cb)["ok"])
        self.assertTrue(reg.execute("write_safe", {"path": "b.txt"}, confirm_cb=_once_cb)["ok"])
        self.assertEqual(len(prompts), 2)

        # session -> asks once, auto-allows 2nd call
        s_prompts: list[str] = []

        def _sess_cb(p: str) -> str:
            s_prompts.append(p)
            return "session"

        reg2 = PermissionRegistry(self.root, self.cfg.audit_log)
        reg2.register("write_safe", LEVEL_CONFIRM_WRITE, lambda _a: "ok")
        self.assertTrue(reg2.execute("write_safe", {"path": "c.txt"}, confirm_cb=_sess_cb)["ok"])
        self.assertTrue(reg2.execute("write_safe", {"path": "d.txt"}, confirm_cb=_sess_cb)["ok"])
        self.assertEqual(len(s_prompts), 1)

        # Server always persistence + revoke + sensitive path still blocked
        srv, base, t = self._start_server()
        try:
            always_calls: list[str] = []

            def _do_index_via_http(decision: str):
                box: dict = {}

                def _run():
                    box["res"] = _http_json("POST", f"{base}/api/index", {}, token=srv.bridge.token)

                th = threading.Thread(target=_run, daemon=True)
                th.start()
                deadline = time.time() + 2.0
                pid = None
                while time.time() < deadline:
                    _, st = _http_json("GET", f"{base}/api/status")
                    if st.get("pending"):
                        pid = st["pending"]["id"]
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(pid)
                always_calls.append(pid)
                c, _ = _http_json("POST", f"{base}/api/confirm", {"id": pid, "decision": decision}, token=srv.bridge.token)
                self.assertEqual(c, 200)
                th.join(timeout=3.0)
                return box["res"]

            code1, out1 = _do_index_via_http("always")
            self.assertEqual(code1, 200)
            self.assertTrue(out1["ok"])
            self.assertEqual(len(always_calls), 1)

            # Persisted in companion.json
            saved = json.loads((self.data_dir / "companion.json").read_text(encoding="utf-8"))
            self.assertIn("index_knowledge", saved["permissions"]["always_allow"])

            # 2nd call skips prompt automatically
            code2, out2 = _http_json("POST", f"{base}/api/index", {}, token=srv.bridge.token)
            self.assertEqual(code2, 200)
            self.assertTrue(out2["ok"])

            # GET /api/permissions lists it
            gp_c, gp = _http_json("GET", f"{base}/api/permissions")
            self.assertEqual(gp_c, 200)
            self.assertIn("index_knowledge", gp["always"])

            # Sensitive path & traversal still blocked even with always grant
            sec_reg = PermissionRegistry(
                self.root, self.cfg.audit_log, always_allow={"write_safe"},
            )
            sec_reg.register(
                "write_safe", LEVEL_CONFIRM_WRITE,
                lambda a: sec_reg.safe_path(a["path"]).read_text(encoding="utf-8"),
            )
            trav = sec_reg.execute("write_safe", {"path": "../escape.txt"})
            self.assertEqual(trav["status"], "denied")
            sens = sec_reg.execute("write_safe", {"path": ".ssh/id_rsa"})
            self.assertEqual(sens["status"], "denied")

            # Revoke requires CSRF token
            rc_no, _ = _http_json("POST", f"{base}/api/permissions/revoke", {"tool": "index_knowledge"})
            self.assertEqual(rc_no, 403)
            rc_ok, rev = _http_json("POST", f"{base}/api/permissions/revoke", {"tool": "index_knowledge"}, token=srv.bridge.token)
            self.assertEqual(rc_ok, 200)
            self.assertTrue(rev["revoked"])
            self.assertNotIn("index_knowledge", rev["always"])

            decisions = [e["decision"] for e in reg.read_audit(limit=50)]
            for expected in ("allowed_once", "allowed_session", "allowed_always", "blocked"):
                self.assertIn(expected, decisions)
        finally:
            self._stop_server(srv, t)

    def test_always_grant_survives_restart(self) -> None:
        (self.data_dir / "companion.json").write_text(
            json.dumps({"permissions": {"always_allow": ["index_knowledge"]}}),
            encoding="utf-8",
        )
        srv, base, t = self._start_server()
        try:
            _, gp = _http_json("GET", f"{base}/api/permissions")
            self.assertIn("index_knowledge", gp["always"])
        finally:
            self._stop_server(srv, t)

    def test_task_center_lifecycle_and_job_routes(self) -> None:
        tc = TaskCenter(self.cfg.memory_db_path, max_workers=2)
        gate = threading.Event()
        try:
            j_ok = tc.submit("custom", lambda: (gate.wait(2.0) and "finished"), label="Wait test")
            self.assertEqual(j_ok["status"], "queued")
            deadline = time.time() + 2.0
            while time.time() < deadline:
                cur = tc.get_job(j_ok["id"])
                if cur and cur["status"] == "running":
                    break
                time.sleep(0.01)
            self.assertEqual((tc.get_job(j_ok["id"]) or {})["status"], "running")
            gate.set()
            deadline = time.time() + 2.0
            while time.time() < deadline:
                cur = tc.get_job(j_ok["id"])
                if cur and cur["status"] == "done":
                    break
                time.sleep(0.01)
            done = tc.get_job(j_ok["id"])
            assert done is not None
            self.assertEqual(done["status"], "done")
            self.assertIsNotNone(done["finished_at"])

            j_err = tc.submit("boom", lambda: (_ for _ in ()).throw(RuntimeError("kaboom")), label="Fail test")
            deadline = time.time() + 2.0
            while time.time() < deadline:
                cur = tc.get_job(j_err["id"])
                if cur and cur["status"] == "error":
                    break
                time.sleep(0.01)
            err = tc.get_job(j_err["id"])
            assert err is not None
            self.assertEqual(err["status"], "error")
            self.assertIn("kaboom", err["detail"])
        finally:
            tc.shutdown(wait=True)

        (self.root / "note.md").write_text("# Hello\nBackground index test.\n", encoding="utf-8")
        (self.data_dir / "companion.json").write_text(
            json.dumps({"permissions": {"always_allow": ["index_knowledge"]}}),
            encoding="utf-8",
        )
        srv, base, t = self._start_server()
        try:
            c403, _ = _http_json("POST", f"{base}/api/jobs", {"kind": "kb_reindex"})
            self.assertEqual(c403, 403)

            c202, sub = _http_json("POST", f"{base}/api/jobs", {"kind": "kb_reindex"}, token=srv.bridge.token)
            self.assertEqual(c202, 202)
            self.assertTrue(sub["ok"])
            jid = sub["id"]

            deadline = time.time() + 4.0
            final = None
            while time.time() < deadline:
                gc, gd = _http_json("GET", f"{base}/api/jobs?limit=20")
                self.assertEqual(gc, 200)
                match = next((j for j in gd["jobs"] if j["id"] == jid), None)
                if match and match["status"] in {"done", "error"}:
                    final = match
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final)
            assert final is not None
            self.assertEqual(final["status"], "done", final)
            self.assertIn("indexed", final["detail"])
        finally:
            self._stop_server(srv, t)

    def test_guardrails_line_counts_js_syntax_and_static_hygiene(self) -> None:
        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 600)
        tc_lines = len((REPO_ROOT / "src/assistant/actions/task_center.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(tc_lines, 180)
        up_lines = len((REPO_ROOT / "src/assistant/ui/static/utility_panels.js").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(up_lines, 260)

        for rel in ("index.html", "app.js", "utility_panels.js", "hub_extras.js"):
            txt = (REPO_ROOT / "src/assistant/ui/static" / rel).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), rel)
            if rel.endswith(".js"):
                self.assertNotIn("innerHTML", txt, rel)
                proc = subprocess.run(
                    ["node", "--input-type=module", "--check"],
                    input=txt.encode("utf-8"),
                    capture_output=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))

        html = (REPO_ROOT / "src/assistant/ui/static/index.html").read_text(encoding="utf-8")
        for marker in (
            'id="btn-stop-turn"',
            'id="confirm-modal"',
            'id="confirm-once"',
            'id="confirm-session"',
            'id="confirm-always"',
            'id="confirm-deny"',
            'id="perm-grants-banner"',
        ):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
