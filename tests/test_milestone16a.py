"""Tests for Milestone 16A: GPU P8 Fix, Fuzzy/Capability Honesty Contract & 3-Zone Glassy UI."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.actions.tools import get_system_health  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.envelope import detect_requested_expression, match_gesture_stem  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


class _CapturingLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, *_a, **_kw):
        return OllamaResult(ok=True, content="{}")

    def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, **_kw):
        self.calls.append(msgs)
        reply = "Got it."
        if on_token is not None:
            on_token(reply)
        return OllamaResult(ok=True, content=reply)


def _http_get(url: str) -> tuple[int, str]:
    with urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


class TestMilestone16A(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir(parents=True)
        self.cfg = Config(workspace_root=self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_gpu_p8_idle_vs_p5_throttled(self) -> None:
        def _run_for(gpu_line: str):
            def _fake(cmd, cwd=None):
                if cmd[0] == "free":
                    return 0, "              total used free\nMem:          16000 6400 9600", ""
                if cmd[0] == "df":
                    return 0, "Filesystem Size Used Avail Use% Mounted on\n/dev/nvme0n1 200G 100G 100G 50% /home", ""
                if cmd[0] == "nvidia-smi":
                    return 0, gpu_line, ""
                return None, "", "n/a"

            with mock.patch("assistant.actions.tools._run_cmd", side_effect=_fake):
                return get_system_health(self.cfg)

        p8 = _run_for("P8, 405 MHz, 1200 MiB, 6144 MiB, 39")
        self.assertTrue(p8["gpu"]["available"])
        self.assertEqual(p8["gpu"]["pstate"], "P8")
        self.assertEqual(p8["gpu"]["mem_clk_mhz"], 405)
        self.assertFalse(p8["gpu"]["throttled"])
        self.assertEqual(p8["gpu"]["state_label"], "idle")
        self.assertEqual(p8["gpu"]["warning"], "")

        p0 = _run_for("P0, 7001 MHz, 3400 MiB, 6144 MiB, 56")
        self.assertFalse(p0["gpu"]["throttled"])
        self.assertEqual(p0["gpu"]["state_label"], "active")
        self.assertEqual(p0["gpu"]["warning"], "")

        p5 = _run_for("P5, 810 MHz, 3100 MiB, 6144 MiB, 52")
        self.assertTrue(p5["gpu"]["throttled"])
        self.assertEqual(p5["gpu"]["state_label"], "throttled")
        self.assertTrue(bool(p5["gpu"]["warning"]))

        p2_low = _run_for("P2, 810 MHz, 2800 MiB, 6144 MiB, 58")
        self.assertTrue(p2_low["gpu"]["throttled"])
        self.assertEqual(p2_low["gpu"]["state_label"], "throttled")

    def test_fuzzy_expression_triggers_and_negatives(self) -> None:
        self.assertEqual(detect_requested_expression("augh"), "super_happy")
        self.assertEqual(detect_requested_expression("gingle"), "super_happy")
        self.assertEqual(detect_requested_expression("close your eys"), "eyes_closed")
        self.assertEqual(detect_requested_expression("smle"), "soft_smile")
        self.assertEqual(detect_requested_expression("wnk"), "wink")
        self.assertEqual(detect_requested_expression("can you gingle"), "super_happy")
        self.assertEqual(detect_requested_expression("please wnk"), "wink")

        for neg in ("win", "ink", "Hello", "Explain Python decorators", "tell me about winning today"):
            self.assertIsNone(detect_requested_expression(neg), f"False positive for {neg!r}")

        self.assertEqual(match_gesture_stem("clap your hands"), "clap")
        self.assertEqual(match_gesture_stem("can you wave at me?"), "wave")
        self.assertIsNone(match_gesture_stem("wink"))

    def test_capabilities_endpoint_and_vrma_guard(self) -> None:
        llm = _CapturingLLM()
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=llm)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            code, raw = _http_get(f"{base}/api/capabilities")
            self.assertEqual(code, 200)
            caps = json.loads(raw)
            self.assertEqual(caps["animations"], [])
            for key in ("tts_provider", "stt_model", "stage_mode", "features"):
                self.assertIn(key, caps)

            # Without clap.vrma, transient guard warns Aria not to pretend.
            srv.bridge.run_chat("clap", "off", lambda _e, _d: None, lang="en")
            turn_rule_missing = llm.calls[-1][-2]["content"]
            self.assertIn("NOT loaded on disk yet", turn_rule_missing)
            self.assertIn("clap", turn_rule_missing.lower())

            # Adding clap.vrma on disk exposes it live and lifts the guard automatically.
            anim_dir = self.cfg.data_dir / "entities" / "aria" / "animations"
            anim_dir.mkdir(parents=True, exist_ok=True)
            (anim_dir / "clap.vrma").write_bytes(b"glTF")

            code, raw2 = _http_get(f"{base}/api/capabilities")
            self.assertEqual(code, 200)
            self.assertIn("clap.vrma", json.loads(raw2)["animations"])

            srv.bridge.run_chat("clap", "off", lambda _e, _d: None, lang="en")
            turn_rule_loaded = llm.calls[-1][-2]["content"]
            self.assertNotIn("NOT loaded on disk yet", turn_rule_loaded)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)

    def test_glassy_three_zone_ui_contract_and_guards(self) -> None:
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=_CapturingLLM())
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            code, html = _http_get(f"{base}/")
            self.assertEqual(code, 200)
            for marker in (
                'id="top-pill"',
                'id="hub-open-btn"',
                'id="hub-modal-backdrop"',
                'id="hub-modal"',
                'id="hub-close"',
                'id="monitor-card"',
                'id="monitor-body"',
                'id="monitor-close"',
                'data-drawer-tab="knowledge"',
                'data-drawer-tab="memory"',
                'data-drawer-tab="reminders"',
                'data-drawer-tab="audit"',
                'data-drawer-tab="settings"',
                'data-mem-sub="saved"',
                'data-mem-sub="learned"',
                'id="chat-action-bar"',
                'id="health-pill"',
            ):
                self.assertIn(marker, html)
            self.assertNotIn('id="left-rail"', html)
            self.assertNotIn('id="glass-drawer"', html)
            self.assertIsNone(re.search(r"https?://", html, re.IGNORECASE))

            code, css = _http_get(f"{base}/static/layout.css")
            self.assertEqual(code, 200)
            for sel in (".top-pill", ".monitor-tile", ".hub-modal", ".hub-tabs", ".hub-tab", ".telemetry-ring-wrap", ".chat-action-bar", ".pstate-idle", ".pstate-active", ".pstate-throttled"):
                self.assertIn(sel, css)
            self.assertNotIn("backdrop-filter", css.split("/* Milestone 15B:", 1)[1])
            self.assertNotIn("backdrop-filter", css.split(".bubble {", 1)[1].split("}", 1)[0])
            for inner_sel in (".item-card {", ".hub-tab {", ".settings-card {", ".monitor-meta-row {"):
                self.assertNotIn("backdrop-filter", css.split(inner_sel, 1)[1].split("}", 1)[0])

            code, app_js = _http_get(f"{base}/static/app.js")
            self.assertEqual(code, 200)
            self.assertIn('toLowerCase() === "k"', app_js)
            self.assertIn('ev.key === "Escape"', app_js)
            self.assertIn("toggleMonitorCard", app_js)
            self.assertNotIn("glass-drawer", app_js)

            code, cam_js = _http_get(f"{base}/static/vrm_camera.js")
            self.assertEqual(code, 200)
            self.assertIn("monitor-card", cam_js)
            self.assertNotIn("glass-drawer", cam_js)
            self.assertNotIn("left-rail", cam_js)

            code, up_js = _http_get(f"{base}/static/utility_panels.js")
            self.assertEqual(code, 200)
            self.assertLessEqual(len(up_js.splitlines()), 260)
            self.assertIn("telemetry_rings.js", up_js)
            self.assertIn("document.hidden", up_js)
            self.assertNotIn("innerHTML", up_js)
            self.assertIsNone(re.search(r"https?://", up_js, re.IGNORECASE))

            code, tr_js = _http_get(f"{base}/static/telemetry_rings.js")
            self.assertEqual(code, 200)
            self.assertIn("stroke-dashoffset", tr_js)
            self.assertIn("monitor-pstate", tr_js)
            self.assertNotIn("innerHTML", tr_js)
            self.assertIsNone(re.search(r"https?://", tr_js, re.IGNORECASE))

            server_py = (REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8")
            self.assertLessEqual(len(server_py.splitlines()), 600)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
