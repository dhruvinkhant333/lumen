"""Slice 2 unit tests: per-request keep_alive, KV prefix-cache stability, /api/ps, unload & offline errors."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.config import Config, validate_keep_alive  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.models.ollama_client import OllamaClient, OllamaResult  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"


class _FakeResp:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf.getvalue().splitlines(keepends=True))

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class Slice2KeepAliveConfigTests(unittest.TestCase):
    def test_validate_keep_alive_and_config_override(self) -> None:
        self.assertEqual(validate_keep_alive("5m"), "5m")
        self.assertEqual(validate_keep_alive("0"), "0")
        self.assertEqual(validate_keep_alive("-1"), "-1")
        self.assertEqual(validate_keep_alive("30S"), "30s")
        self.assertEqual(validate_keep_alive("1h"), "1h")
        self.assertEqual(validate_keep_alive(0), 0)
        self.assertEqual(validate_keep_alive(-1), -1)
        self.assertEqual(validate_keep_alive(300), 300)
        for bad in ("", "forever", "-2", -5, "10x", True, False, None, []):
            with self.subTest(bad=bad):
                self.assertEqual(validate_keep_alive(bad), "5m")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(Config(workspace_root=root).ollama_keep_alive, "5m")
            (root / "companion.json").write_text(
                json.dumps({"model": {"keep_alive": "2m"}}), encoding="utf-8"
            )
            self.assertEqual(Config(workspace_root=root).ollama_keep_alive, "2m")
            (root / "data").mkdir()
            (root / "data" / "companion.json").write_text(
                json.dumps({"model": {"keep_alive": "bogus"}}), encoding="utf-8"
            )
            self.assertEqual(Config(workspace_root=root).ollama_keep_alive, "5m")
            self.assertEqual(Config(workspace_root=root, ollama_keep_alive="bad!").ollama_keep_alive, "5m")


class Slice2OllamaClientTests(unittest.TestCase):
    def test_chat_stream_and_warmup_include_keep_alive(self) -> None:
        seen: list[tuple[str, dict]] = []

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8")) if req.data else {}
            seen.append((req.full_url, payload))
            if payload.get("stream"):
                return _FakeResp(b'{"message":{"content":"hi"},"done":true}\n')
            return _FakeResp(b'{"message":{"content":"ok"},"done":true}')

        cli = OllamaClient(keep_alive="2m")
        with patch("assistant.models.ollama_client.urlopen", side_effect=fake_urlopen):
            r1 = cli.chat([{"role": "user", "content": "hi"}])
            r2 = cli.chat_stream([{"role": "user", "content": "hi"}])
            done = threading.Event()
            orig_thread = threading.Thread

            def sync_thread(*args, **kwargs):
                t = orig_thread(*args, **kwargs)
                orig_start = t.start

                def run_now():
                    orig_start()
                    t.join(timeout=2.0)
                    done.set()

                t.start = run_now  # type: ignore[method-assign]
                return t

            with patch("assistant.models.ollama_client.threading.Thread", side_effect=sync_thread):
                self.assertTrue(cli.warmup_async())
            self.assertTrue(done.wait(timeout=2.0))

        self.assertTrue(r1.ok and r2.ok)
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0][1]["keep_alive"], "2m")
        self.assertTrue(seen[0][0].endswith("/api/chat"))
        self.assertEqual(seen[1][1]["keep_alive"], "2m")
        self.assertTrue(seen[1][0].endswith("/api/chat"))
        self.assertEqual(seen[2][1]["keep_alive"], "2m")
        self.assertTrue(seen[2][0].endswith("/api/generate"))

    def test_ps_unload_loopback_and_offline_message(self) -> None:
        seen: list[tuple[str, str, dict]] = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8")) if req.data else {}
            seen.append((req.get_method(), req.full_url, body))
            if req.full_url.endswith("/api/ps"):
                return _FakeResp(
                    json.dumps({
                        "models": [{
                            "name": "qwen3.5:4b",
                            "size": 3100000000,
                            "size_vram": 2900000000,
                            "expires_at": "2026-12-30T20:00:00Z",
                        }]
                    }).encode("utf-8")
                )
            return _FakeResp(b"{}")

        cli = OllamaClient(endpoint="http://127.0.0.1:11434", model="qwen3.5:4b", keep_alive="5m")
        with patch("assistant.models.ollama_client.urlopen", side_effect=fake_urlopen):
            ps_res = cli.ps()
            ul_res = cli.unload()

        self.assertTrue(ps_res["ok"] and ps_res["online"] and ps_res["loaded"])
        self.assertEqual(ps_res["models"][0]["name"], "qwen3.5:4b")
        self.assertEqual(ps_res["models"][0]["size_vram_bytes"], 2900000000)
        self.assertEqual(ps_res["models"][0]["expires_at"], "2026-12-30T20:00:00Z")
        self.assertTrue(ul_res.ok)
        self.assertEqual(seen[0][0], "GET")
        self.assertTrue(seen[0][1].endswith("/api/ps"))
        self.assertEqual(seen[1][0], "POST")
        self.assertTrue(seen[1][1].endswith("/api/generate"))
        self.assertEqual(seen[1][2]["keep_alive"], 0)
        self.assertEqual(seen[1][2]["model"], "qwen3.5:4b")

        # Loopback guard
        remote = OllamaClient(endpoint="http://example.com:11434")
        self.assertFalse(remote.ps()["ok"])
        self.assertFalse(remote.unload().ok)

        # Actionable offline message
        refused = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        with patch("assistant.models.ollama_client.urlopen", side_effect=refused):
            ps_off = cli.ps()
            chat_off = cli.chat([{"role": "user", "content": "hi"}])
            ul_off = cli.unload()
        for err in (ps_off["error"], chat_off.error, ul_off.error):
            self.assertEqual(
                err,
                "Ollama is offline on 127.0.0.1:11434 (connection refused) — start it with 'ollama serve' and retry.",
            )


class Slice2KVPrefixStabilityTests(unittest.TestCase):
    def test_chat_and_voice_keep_msgs0_byte_identical(self) -> None:
        captured: list[list[dict[str, str]]] = []

        class _CapLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, **_kw):
                captured.append(list(msgs))
                return OllamaResult(ok=True, content="Got it.")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False, voice_provider="piper")
            mem = MemoryStore(cfg.memory_db_path)
            try:
                mem.add_memory("study", "My Python exam is next Monday.")
                mem.add_memory("preferences", "I prefer dark themes and black coffee.")
            finally:
                mem.close()

            srv = create_server(cfg, port=0, client=_CapLLM())
            try:
                srv.bridge.run_chat("Tell me about my Python exam", "off", lambda _e, _d: None)
                srv.bridge.run_chat("I feel really tired tonight, coffee sounds nice", "off", lambda _e, _d: None)
                # Voice pipeline too
                fake_wav = Path(tmp) / "fake.wav"
                fake_wav.write_bytes(b"RIFF")
                with (
                    patch("assistant.voice.audio._stop_process", return_value=None),
                    patch("assistant.voice.stt.transcribe_wav", return_value=("What about my Python exam?", "en")),
                    patch.object(srv.bridge, "_speak_sentences", return_value=None),
                ):
                    srv.bridge.stream_voice_stop(None, fake_wav, "en", lambda _e, _d: None)  # type: ignore[arg-type]
            finally:
                srv.server_close()

        self.assertGreaterEqual(len(captured), 3)
        chat1, chat2, voice1 = captured[0], captured[1], captured[2]
        # msgs[0] strictly byte-identical across consecutive chat turns despite changing memories/vibe/history
        self.assertEqual(chat1[0]["content"], chat2[0]["content"])
        self.assertNotIn("Relevant memories:", chat1[0]["content"])
        self.assertNotIn("[Turn Vibe:", chat1[0]["content"])
        self.assertNotIn("banned openers", chat2[0]["content"])
        # Dynamic suffix lives in trailing system message right before user turn
        self.assertEqual(chat1[-2]["role"], "system")
        self.assertIn("Relevant memories:", chat1[-2]["content"])
        self.assertIn("[Turn Vibe:", chat1[-2]["content"])
        self.assertIn("[Turn Vibe:", chat2[-2]["content"])
        self.assertIn("banned openers", chat2[-2]["content"])
        # Voice msgs[0] has no dynamic blocks either
        self.assertNotIn("[Turn Vibe:", voice1[0]["content"])
        self.assertNotIn("banned openers", voice1[0]["content"])
        self.assertIn("[Turn Vibe:", voice1[-2]["content"])

    def test_greetings_exempt_from_anti_question_cue_and_prefix_stable(self) -> None:
        captured: list[list[dict[str, str]]] = []

        class _CapLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, **_kw):
                captured.append(list(msgs))
                return OllamaResult(ok=True, content="Hey Leo.")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False, voice_provider="piper")
            srv = create_server(cfg, port=0, client=_CapLLM())
            try:
                for greeting in ("hello aria", "hi", "good morning"):
                    srv.bridge.run_chat(greeting, "off", lambda _e, _d: None)
                srv.bridge.run_chat("ok", "off", lambda _e, _d: None)
            finally:
                srv.server_close()

        self.assertEqual(len(captured), 4)
        for i in range(1, 4):
            self.assertEqual(captured[0][0]["content"], captured[i][0]["content"])
        for g_msgs in captured[:3]:
            tail_sys = g_msgs[-2]["content"].lower()
            self.assertNotIn("plain period", tail_sys)
            self.assertNotIn("do not include a question mark", tail_sys)
            self.assertNotIn("no questions", tail_sys)
            self.assertNotIn("strict reply language", tail_sys)
        ok_tail = captured[3][-2]["content"]
        self.assertIn("Keep the reply as a short, natural statement ending with a plain period.", ok_tail)
        self.assertNotIn("Do NOT include a question mark", ok_tail)


class Slice2ServerUnloadRouteTests(unittest.TestCase):
    def test_health_ollama_field_unload_route_and_ui_wiring(self) -> None:
        calls: list[str] = []

        class _MockLLM:
            def ps(self, timeout_s: float = 1.0):
                return {
                    "ok": True,
                    "online": True,
                    "loaded": True,
                    "models": [{"name": "qwen3.5:4b", "size_bytes": 1, "size_vram_bytes": 1, "expires_at": None}],
                    "error": None,
                }

            def unload(self, model: str | None = None):
                calls.append(str(model))
                return OllamaResult(ok=True, content="", model=str(model))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            srv = create_server(cfg, port=0, client=_MockLLM())
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/system/health", timeout=3) as r:
                    health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["ollama"]["ollama_online"])
                self.assertTrue(health["ollama"]["loaded"])
                self.assertEqual(health["ollama"]["keep_alive"], "5m")

                # Missing CSRF token -> 403
                bad_req = urllib.request.Request(f"{base}/api/model/unload", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(ctx.exception.code, 403)

                # Valid token -> 200
                ok_req = urllib.request.Request(
                    f"{base}/api/model/unload",
                    data=b"{}",
                    headers={"Content-Type": "application/json", "X-Companion-Token": srv.bridge.token},
                    method="POST",
                )
                with urllib.request.urlopen(ok_req, timeout=3) as r:
                    data = json.loads(r.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertEqual(data["unloaded"], "qwen3.5:4b")
                self.assertEqual(calls, ["qwen3.5:4b"])
            finally:
                srv.shutdown()
                srv.server_close()

        # Verify UI wiring + server.py line cap
        rings_js = (STATIC_DIR / "telemetry_rings.js").read_text(encoding="utf-8")
        panels_js = (STATIC_DIR / "utility_panels.js").read_text(encoding="utf-8")
        self.assertIn("monitor-unload-btn", rings_js)
        self.assertIn("/api/model/unload", panels_js)
        self.assertLessEqual(len((REPO_ROOT / "src" / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()), 600)


if __name__ == "__main__":
    unittest.main()
