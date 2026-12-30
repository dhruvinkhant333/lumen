"""Slice 5 tests: deterministic <1ms complexity router, advisory escalation chip, eval gate, and OpenAI-compatible /v1 config."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
SCRIPTS = REPO_ROOT / "scripts"
for _p in (SRC, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from assistant.config import Config, load_config  # noqa: E402
from assistant.models.complexity_router import (  # noqa: E402
    clamp_complexity_threshold,
    score_turn_complexity,
)
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.models.router import (  # noqa: E402
    CloudClient,
    normalize_cloud_endpoint,
    redact_secrets,
    validate_cloud_url,
)
from assistant.ui.server import create_server  # noqa: E402
from eval_complexity_router import evaluate_fixture  # noqa: E402


class _FakeLocalOllama:
    def __init__(self, reply: str = "Here is a local answer.") -> None:
        self.reply = reply

    def chat_stream(self, messages, think=False, on_token=None, on_thinking=None, **_kw):
        if on_token:
            on_token(self.reply)
        return OllamaResult(ok=True, content=self.reply, model="qwen3.5:4b")

    def chat(self, messages, model=None, think=False, **_kw):
        return OllamaResult(ok=True, content=self.reply, model=model or "qwen3.5:4b")


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    ev = "message"
    for line in raw.splitlines():
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = line.split(":", 1)[1].strip()
            try:
                events.append((ev, json.loads(payload)))
            except json.JSONDecodeError:
                events.append((ev, {"raw": payload}))
            ev = "message"
    return events


class TestSlice5ComplexityRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self, cfg: Config, client=None):
        srv = create_server(cfg=cfg, host="127.0.0.1", port=0, client=client)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th, f"http://127.0.0.1:{srv.server_address[1]}", srv.bridge.token

    def _stop_server(self, srv, th) -> None:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)

    def test_config_defaults_json_loading_and_threshold_clamping(self) -> None:
        cfg_default = load_config(self.root)
        self.assertFalse(cfg_default.routing_suggest_cloud)
        self.assertAlmostEqual(cfg_default.routing_complexity_threshold, 0.65)

        self.assertAlmostEqual(clamp_complexity_threshold(0.10), 0.30)
        self.assertAlmostEqual(clamp_complexity_threshold(1.50), 0.95)
        self.assertAlmostEqual(clamp_complexity_threshold("bad"), 0.65)
        self.assertAlmostEqual(clamp_complexity_threshold(True), 0.65)
        self.assertAlmostEqual(clamp_complexity_threshold(float("nan")), 0.65)

        (self.root / "companion.json").write_text(
            json.dumps({
                "routing": {"suggest_cloud": True, "complexity_threshold": 0.99},
                "cloud": {"url": "http://127.0.0.1:20128/v1", "model": "omni-fast"},
            }),
            encoding="utf-8",
        )
        cfg_loaded = load_config(self.root)
        self.assertTrue(cfg_loaded.routing_suggest_cloud)
        self.assertAlmostEqual(cfg_loaded.routing_complexity_threshold, 0.95)
        self.assertEqual(cfg_loaded.cloud_url, "http://127.0.0.1:20128/v1")
        self.assertEqual(cfg_loaded.cloud_model, "omni-fast")

        # data/companion.json overrides workspace companion.json
        (self.root / "data" / "companion.json").write_text(
            json.dumps({"routing": {"suggest_cloud": False, "complexity_threshold": 0.12}}),
            encoding="utf-8",
        )
        cfg_ov = load_config(self.root)
        self.assertFalse(cfg_ov.routing_suggest_cloud)
        self.assertAlmostEqual(cfg_ov.routing_complexity_threshold, 0.30)

    def test_openai_compatible_v1_endpoint_normalization_and_security(self) -> None:
        self.assertEqual(
            normalize_cloud_endpoint("http://127.0.0.1:20128/v1"),
            "http://127.0.0.1:20128/v1/chat/completions",
        )
        self.assertEqual(
            normalize_cloud_endpoint("http://127.0.0.1:20128/v1/"),
            "http://127.0.0.1:20128/v1/chat/completions",
        )
        self.assertEqual(
            normalize_cloud_endpoint("https://api.example.test/v1/chat/completions"),
            "https://api.example.test/v1/chat/completions",
        )
        # Loopback HTTP allowed for self-hosted OmniRoute/FreeLLMAPI; remote HTTP rejected
        self.assertEqual(validate_cloud_url("http://127.0.0.1:20128/v1"), "127.0.0.1")
        with self.assertRaises(ValueError):
            validate_cloud_url("http://remote.example.test/v1")

        # Verify CloudClient posts to normalized /v1/chat/completions URL
        seen_urls: list[str] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")

        def _fake_urlopen(req, timeout=0):
            seen_urls.append(req.full_url)
            return _FakeResp()

        with mock.patch("assistant.models.router.urlopen", side_effect=_fake_urlopen):
            res = CloudClient("http://127.0.0.1:20128/v1", "sk-testkey1234567890", "m").chat(
                [{"role": "user", "content": "hi"}]
            )
        self.assertTrue(res.ok)
        self.assertEqual(seen_urls, ["http://127.0.0.1:20128/v1/chat/completions"])

        # Secret redaction still works unchanged
        cleaned, count = redact_secrets("api_key=sk-SecretValue1234567890abcdef alice@example.com")
        self.assertGreaterEqual(count, 2)
        self.assertNotIn("sk-SecretValue1234567890abcdef", cleaned)
        self.assertNotIn("alice@example.com", cleaned)

    def test_heuristic_scoring_explainability_and_latency(self) -> None:
        simple_prompts = [
            "Hey Aria, how are you?",
            "Remind me at 6pm to go for a walk.",
            "What is a deadlock?",
            "What is CSRF in simple terms?",
            "Explain microservices in one sentence.",
            "Can you explain this snippet?\n```python\ndef add(a, b):\n    return a + b\n```",
        ]
        for msg in simple_prompts:
            d = score_turn_complexity(msg)
            self.assertEqual(d.tier, "local", f"Unexpected cloud hint for: {msg!r} -> {d}")
            self.assertLess(d.latency_ms, 1.0)

        complex_msg = (
            "Refactor auth across files `src/auth.py`, `src/middleware.py`, and `src/routes.py`.\n"
            "Traceback (most recent call last):\n"
            '  File "src/auth.py", line 42, in verify\n'
            '  File "src/middleware.py", line 18, in call\n'
            "RuntimeError: token expired"
        )
        dc = score_turn_complexity(complex_msg, kb_hits=4, attached_files=2, history_len=14)
        self.assertEqual(dc.tier, "cloud_suggested")
        self.assertGreaterEqual(dc.score, 0.65)
        self.assertIn("stack trace", dc.reasons)
        self.assertIn("multi-file refactor", dc.reasons)
        self.assertLess(dc.latency_ms, 1.0)
        as_dict = dc.to_dict()
        self.assertEqual(set(as_dict.keys()), {"tier", "score", "threshold", "reasons", "latency_ms"})

    def test_flag_off_suppresses_escalation_hint(self) -> None:
        cfg = Config(workspace_root=self.root, routing_suggest_cloud=False)
        srv, th, base, tok = self._start_server(cfg, client=_FakeLocalOllama("Local reply ok."))
        complex_prompt = (
            "Traceback (most recent call last):\n"
            '  File "src/a.py", line 10, in foo\n'
            '  File "src/b.py", line 20, in bar\n'
            "RuntimeError: deadlock detected"
        )
        try:
            with mock.patch("assistant.models.router.CloudClient.chat") as mock_cloud:
                req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": complex_prompt, "route_mode": "local"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Companion-Token": tok},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    sse_raw = resp.read().decode("utf-8")
                mock_cloud.assert_not_called()
            events = _parse_sse(sse_raw)
            self.assertFalse(any(ev == "escalation_hint" for ev, _ in events))
            self.assertIn("Local reply ok.", sse_raw)
        finally:
            self._stop_server(srv, th)

    def test_flag_on_emits_escalation_hint_without_external_calls(self) -> None:
        cfg = Config(workspace_root=self.root, routing_suggest_cloud=True, routing_complexity_threshold=0.65)
        srv, th, base, tok = self._start_server(cfg, client=_FakeLocalOllama("Local answer kept intact."))
        complex_prompt = (
            "Refactor authentication across files `src/auth.py`, `src/api.py`, and `src/db.py`.\n"
            "Traceback (most recent call last):\n"
            '  File "src/auth.py", line 42, in check\n'
            '  File "src/api.py", line 19, in handle\n'
            "RuntimeError: boom"
        )
        try:
            with mock.patch("assistant.models.router.CloudClient.chat") as mock_cloud:
                req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": complex_prompt, "route_mode": "local"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Companion-Token": tok},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    sse_raw = resp.read().decode("utf-8")
                mock_cloud.assert_not_called()
            events = _parse_sse(sse_raw)
            hints = [data for ev, data in events if ev == "escalation_hint"]
            self.assertEqual(len(hints), 1)
            self.assertEqual(hints[0]["tier"], "cloud_suggested")
            self.assertGreaterEqual(hints[0]["score"], 0.65)
            self.assertTrue(hints[0]["reasons"])
            self.assertEqual(hints[0]["prompt"], complex_prompt)
            self.assertIn("Local answer kept intact.", sse_raw)

            # Simple turn must NOT emit escalation_hint even when flag is True
            req_s = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({"message": "Hey Aria, what's up?", "route_mode": "local"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Companion-Token": tok},
                method="POST",
            )
            with urllib.request.urlopen(req_s, timeout=5) as resp:
                simple_raw = resp.read().decode("utf-8")
            self.assertFalse(any(ev == "escalation_hint" for ev, _ in _parse_sse(simple_raw)))

            # Settings endpoint exposes and updates routing safely
            self.assertTrue(srv.bridge.get_settings()["routing"]["suggest_cloud"])
            code, upd = srv.bridge.update_settings({"routing": {"suggest_cloud": False, "complexity_threshold": 0.2}})
            self.assertEqual(code, 200)
            self.assertFalse(upd["settings"]["routing"]["suggest_cloud"])
            self.assertAlmostEqual(upd["settings"]["routing"]["complexity_threshold"], 0.30)
        finally:
            self._stop_server(srv, th)

    def test_offline_eval_fixture_passes_targets(self) -> None:
        metrics = evaluate_fixture()
        self.assertEqual(metrics["total"], 36)
        self.assertLessEqual(metrics["false_cloud_rate"], 0.10)
        self.assertGreaterEqual(metrics["cloud_recall"], 0.85)
        self.assertLess(metrics["p95_latency_ms"], 1.0)

    def test_ui_wiring_server_line_cap_and_zero_cdn_urls(self) -> None:
        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)
        hv_lines = len((REPO_ROOT / "src/assistant/ui/static/hybrid_vision.js").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(hv_lines, 240)

        app_js = (REPO_ROOT / "src/assistant/ui/static/app.js").read_text(encoding="utf-8")
        hv_js = (REPO_ROOT / "src/assistant/ui/static/hybrid_vision.js").read_text(encoding="utf-8")
        css = (REPO_ROOT / "src/assistant/ui/static/layout.css").read_text(encoding="utf-8")
        html = (REPO_ROOT / "src/assistant/ui/static/index.html").read_text(encoding="utf-8")

        self.assertIn('ev === "escalation_hint"', app_js)
        self.assertIn("renderEscalationHint", app_js)
        self.assertIn("hybridVision.openCloudPreview(prompt)", app_js)
        self.assertIn("Complex task · Escalate to Cloud (Preview)", app_js)
        self.assertIn("chip.remove()", app_js)
        self.assertNotIn("innerHTML", app_js)
        self.assertNotIn("innerHTML", hv_js)
        self.assertIn(".escalation-hint-chip", css)
        self.assertNotIn("backdrop-filter", css.split("/* Milestone 15B:", 1)[1])

        for name, txt in (("index.html", html), ("layout.css", css), ("hybrid_vision.js", hv_js)):
            urls = re.findall(r"https?://[^\s'\"`)]+", txt)
            self.assertEqual(urls, [], f"Unexpected external URL in {name}: {urls}")


if __name__ == "__main__":
    unittest.main()
