"""Milestone 18 tests: on-demand local screen vision, hybrid preview-before-send, handoff pack."""

from __future__ import annotations

import base64
import json
import subprocess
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

from assistant.actions.vision import ask_screen_vision, capture_screen_b64, capture_screen_base64  # noqa: E402
from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.models.ollama_client import OllamaClient, OllamaResult  # noqa: E402
from assistant.models.router import CloudResult  # noqa: E402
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


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


class _RecordingOllama:
    def __init__(self, reply: str = "I see a code editor.") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, messages, model=None, think=False, images=None, **_kw):
        self.calls.append({"messages": messages, "model": model, "think": think, "images": images})
        return OllamaResult(ok=True, content=self.reply, model=model or "qwen3.5:4b")


class TestMilestone18(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.api_key = "sk-" + "TestCloudKey1234567890"
        self.cfg = Config(
            workspace_root=self.root,
            cloud_url="https://api.example.test/v1/chat/completions",
            cloud_api_key=self.api_key,
            cloud_model="test-cloud-model",
        )
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self, cfg: Config | None = None, client=None):
        srv = create_server(cfg=cfg or self.cfg, host="127.0.0.1", port=0, client=client)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        return srv, th, base, srv.bridge.token

    def _stop_server(self, srv, th) -> None:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)

    def test_vision_capture_downscales_encodes_and_cleans_temp(self) -> None:
        seen_cmds: list[tuple[list[str], bool]] = []
        created_dirs: list[Path] = []
        real_mkdtemp = tempfile.mkdtemp

        def fake_mkdtemp(*args, **kwargs):
            d = Path(real_mkdtemp(*args, **kwargs))
            created_dirs.append(d)
            return str(d)

        def fake_run(cmd, shell=False, **_kw):
            seen_cmds.append((list(cmd), shell))
            out_path = Path(cmd[-1])
            if cmd[0].endswith("spectacle"):
                out_path.write_bytes(b"\x89PNGFAKE123")
            elif cmd[0].endswith("ffmpeg"):
                out_path.write_bytes(b"\xff\xd8JPGFAKE")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with (
            mock.patch("assistant.actions.vision.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            mock.patch("assistant.actions.vision.tempfile.mkdtemp", side_effect=fake_mkdtemp),
            mock.patch("assistant.actions.vision.subprocess.run", side_effect=fake_run),
        ):
            res = capture_screen_base64()

        self.assertTrue(res["ok"])
        self.assertTrue(res["downscaled"])
        self.assertEqual(res["mime"], "image/jpeg")
        self.assertEqual(base64.b64decode(res["image_b64"]), b"\xff\xd8JPGFAKE")
        self.assertEqual(len(seen_cmds), 2)
        self.assertFalse(seen_cmds[0][1], "spectacle must use shell=False")
        self.assertFalse(seen_cmds[1][1], "ffmpeg must use shell=False")
        self.assertEqual(seen_cmds[0][0][:4], ["/usr/bin/spectacle", "-b", "-n", "-f"])
        self.assertIn("min(1024,iw)", " ".join(seen_cmds[1][0]))
        self.assertTrue(created_dirs)
        self.assertFalse(created_dirs[0].exists(), "temp capture dir must be deleted")

    def test_vision_missing_spectacle_and_cleanup_on_error(self) -> None:
        with mock.patch("assistant.actions.vision.shutil.which", return_value=None):
            res = capture_screen_base64()
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "spectacle_missing")

        created_dirs: list[Path] = []
        real_mkdtemp = tempfile.mkdtemp

        def fake_mkdtemp(*args, **kwargs):
            d = Path(real_mkdtemp(*args, **kwargs))
            created_dirs.append(d)
            return str(d)

        def fail_run(cmd, **_kw):
            Path(cmd[-1]).write_bytes(b"partial")
            return subprocess.CompletedProcess(cmd, 1, b"", b"boom")

        with (
            mock.patch("assistant.actions.vision.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "spectacle" else None),
            mock.patch("assistant.actions.vision.tempfile.mkdtemp", side_effect=fake_mkdtemp),
            mock.patch("assistant.actions.vision.subprocess.run", side_effect=fail_run),
        ):
            res_err = capture_screen_base64()
        self.assertFalse(res_err["ok"])
        self.assertIn("boom", res_err["error"])
        self.assertFalse(created_dirs[0].exists(), "temp dir must be deleted on error")

    def test_ollama_payload_attaches_images_and_forces_think_false(self) -> None:
        cli = OllamaClient(model="qwen3.5:4b")
        msgs = [{"role": "user", "content": "What is shown?"}]
        payload = cli._build_payload(msgs, "qwen3.5:4b", stream=False, think=True, images=["YWJj"])
        self.assertFalse(payload["think"])
        self.assertEqual(payload["messages"][0]["images"], ["YWJj"])
        self.assertNotIn("images", msgs[0], "caller message dict must not be mutated")

    def test_api_vision_ask_csrf_think_false_and_audit(self) -> None:
        fake_llm = _RecordingOllama("Terminal open with unit tests.")
        srv, th, base, tok = self._start_server(client=fake_llm)
        try:
            code, _ = _http_json("POST", f"{base}/api/vision/ask", {"prompt": "Check error"})
            self.assertEqual(code, 403)

            def fake_run(cmd, shell=False, **_kw):
                self.assertFalse(shell)
                Path(cmd[-1]).write_bytes(b"FAKEPNG")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            with (
                mock.patch("assistant.actions.vision.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "spectacle" else None),
                mock.patch("assistant.actions.vision.subprocess.run", side_effect=fake_run),
            ):
                code, data = _http_json("POST", f"{base}/api/vision/ask", {"prompt": "Check error"}, token=tok)
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(data["reply"], "Terminal open with unit tests.")
            self.assertEqual(len(fake_llm.calls), 1)
            self.assertFalse(fake_llm.calls[0]["think"])
            self.assertEqual(fake_llm.calls[0]["images"], [base64.b64encode(b"FAKEPNG").decode("ascii")])

            audit_lines = [json.loads(ln) for ln in self.cfg.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(e.get("tool") == "screen_vision" and e.get("outcome") == "ok" for e in audit_lines))
        finally:
            self._stop_server(srv, th)

    def test_hybrid_preview_redacts_secrets_and_blocks_unapproved_cloud(self) -> None:
        srv, th, base, tok = self._start_server()
        try:
            sk = "sk-" + "LeakMe9876543210abcdef"
            bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.secret"
            secret_msg = (
                f"key {sk}, {bearer}, email alice@example.com, "
                "DATABASE_URL=postgres://user:pw@db/prod, path /home/alice/project/.env"
            )
            code, _ = _http_json("POST", f"{base}/api/hybrid/preview", {"message": secret_msg, "mode": "cloud"})
            self.assertEqual(code, 403)

            code, prev = _http_json("POST", f"{base}/api/hybrid/preview", {"message": secret_msg, "mode": "cloud"}, token=tok)
            self.assertEqual(code, 200)
            self.assertTrue(prev["cloud_configured"])
            self.assertEqual(prev["destination"], "api.example.test")
            self.assertGreaterEqual(prev["redaction_count"], 5)
            self.assertGreater(prev["approx_tokens"], 0)
            self.assertGreater(prev["bytes"], 0)
            for raw in (sk, "eyJhbGciOiJIUzI1NiJ9.secret", "alice@example.com", "postgres://user:pw@db/prod", "/home/alice/project/.env"):
                self.assertNotIn(raw, prev["redacted_payload"])

            with mock.patch("assistant.models.router.CloudClient.chat") as mock_cloud:
                code, denied = _http_json("POST", f"{base}/api/chat", {"message": "hi", "route_mode": "cloud"}, token=tok)
                self.assertEqual(code, 400)
                self.assertIn("approved_preview", denied.get("error", ""))
                mock_cloud.assert_not_called()

            with mock.patch("assistant.models.router.CloudClient.chat", return_value=CloudResult(ok=True, content="Cloud OK", model="test-cloud-model", host="api.example.test")) as mock_cloud:
                req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": f"hi {sk}", "route_mode": "cloud", "approved_preview": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Companion-Token": tok},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    sse = resp.read().decode("utf-8")
                self.assertIn("Cloud OK", sse)
                sent_msgs = mock_cloud.call_args.args[0]
                self.assertNotIn(sk, json.dumps(sent_msgs))
        finally:
            self._stop_server(srv, th)

    def test_handoff_pack_writes_kb_hits_and_redacted_turns(self) -> None:
        note = self.root / "notes.md"
        note.write_text("# Vision Pipeline\nThe vision helper captures desktop screens via spectacle.\n", encoding="utf-8")
        with KnowledgeIndex(self.cfg.knowledge_db_path, (self.root,)) as kb:
            kb.index_path(self.root)
        mem = MemoryStore(self.cfg.memory_db_path)
        srv, th, base, tok = self._start_server()
        try:
            sid = srv.bridge.session_id
            raw_tok = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWx"
            mem.add_chat_message(sid, "user", f"My token is {raw_tok} and email bob@example.org")
            mem.add_chat_message(sid, "assistant", "Got it, keeping that local.")
            mem.close()

            code, data = _http_json("POST", f"{base}/api/handoff/pack", {"query": "vision spectacle"}, token=tok)
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(data["path"], "data/context_pack.md")
            pack_path = self.cfg.context_pack
            self.assertTrue(pack_path.is_file())
            content = pack_path.read_text(encoding="utf-8")
            self.assertIn("notes.md:", content)
            self.assertNotIn(raw_tok, content)
            self.assertNotIn("bob@example.org", content)
            self.assertIn("[REDACTED]", content)
            audit_lines = [json.loads(ln) for ln in self.cfg.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(e.get("tool") == "build_handoff_pack" and e.get("outcome") == "ok" for e in audit_lines))
        finally:
            try:
                mem.close()
            except Exception:
                pass
            self._stop_server(srv, th)

    def test_vision_delay_ms_passed_and_clamped(self) -> None:
        calls: list[tuple[list[str], float]] = []

        def fake_run(cmd, shell=False, timeout=0, **_kw):
            self.assertFalse(shell)
            calls.append((list(cmd), float(timeout)))
            Path(cmd[-1]).write_bytes(b"\x89PNGDELAY")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with (
            mock.patch("assistant.actions.vision.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "spectacle" else None),
            mock.patch("assistant.actions.vision.subprocess.run", side_effect=fake_run),
        ):
            r_norm = capture_screen_b64(timeout_s=10.0, delay_ms=2500)
            r_high = capture_screen_b64(timeout_s=10.0, delay_ms=99999)
            r_neg = capture_screen_b64(timeout_s=10.0, delay_ms=-500)

        self.assertTrue(r_norm["ok"] and r_high["ok"] and r_neg["ok"])
        self.assertIn("-d", calls[0][0])
        self.assertEqual(calls[0][0][calls[0][0].index("-d") + 1], "2500")
        self.assertAlmostEqual(calls[0][1], 12.5)
        self.assertEqual(calls[1][0][calls[1][0].index("-d") + 1], "5000")
        self.assertAlmostEqual(calls[1][1], 15.0)
        self.assertNotIn("-d", calls[2][0])
        self.assertAlmostEqual(calls[2][1], 10.0)

        fake_llm = _RecordingOllama("Delayed capture ok.")
        srv, th, base, tok = self._start_server(client=fake_llm)
        try:
            seen_api: list[list[str]] = []

            def fake_api_run(cmd, shell=False, **_kw):
                self.assertFalse(shell)
                seen_api.append(list(cmd))
                Path(cmd[-1]).write_bytes(b"PNGAPI")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            with (
                mock.patch("assistant.actions.vision.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "spectacle" else None),
                mock.patch("assistant.actions.vision.subprocess.run", side_effect=fake_api_run),
            ):
                code, data = _http_json("POST", f"{base}/api/vision/ask", {"prompt": "Read code", "delay_ms": 9000}, token=tok)
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(seen_api[0][seen_api[0].index("-d") + 1], "5000")
            audit_lines = [json.loads(ln) for ln in self.cfg.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(e.get("tool") == "screen_vision" and e.get("args", {}).get("delay_ms") == 5000 for e in audit_lines))
        finally:
            self._stop_server(srv, th)

    def test_frontend_and_guardrail_contracts(self) -> None:
        srv, th, base, _tok = self._start_server()
        try:
            _, html = _http_text(f"{base}/")
            for needle in (
                'id="hybrid-preview-modal"',
                'id="btn-screen-vision"',
                'id="btn-chat-tools"',
                'id="chat-tools-popover"',
                'id="chat-resize-handle"',
                'id="btn-chat-expand"',
                'id="btn-handoff-pack"',
                'src="/static/hybrid_vision.js"',
                'data-route-mode="local"',
            ):
                self.assertIn(needle, html)
            _, hv_js = _http_text(f"{base}/static/hybrid_vision.js")
            _, app_js = _http_text(f"{base}/static/app.js")
            _, css = _http_text(f"{base}/static/layout.css")
            _, cam_js = _http_text(f"{base}/static/vrm_camera.js")
            self.assertNotIn("innerHTML", hv_js)
            self.assertNotIn("innerHTML", app_js)
            self.assertIn("companion.chatWidth", app_js)
            self.assertIn("--chat-width", app_js)
            self.assertIn("delay_ms", hv_js)
            self.assertIn("vw * 0.25", cam_js)
            self.assertNotRegex(hv_js, r"https?://")
            self.assertNotRegex(html, r"https?://")
            self.assertNotIn("backdrop-filter", css.split("/* Milestone 15B:", 1)[1])
        finally:
            self._stop_server(srv, th)

        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 600)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/actions/vision.py").read_text(encoding="utf-8").splitlines()), 180)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/static/hybrid_vision.js").read_text(encoding="utf-8").splitlines()), 240)
        self.assertLessEqual(len(build_system_prompt().split()), 220)


if __name__ == "__main__":
    unittest.main()
