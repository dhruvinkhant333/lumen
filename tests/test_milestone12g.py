"""Offline unit tests for Milestone 12G (worlds_3d isolation, strict repeat_last, anti-question, conditional date, choreography)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.intent_router import route_turn_intent  # noqa: E402
from assistant.ui.server import (  # noqa: E402
    STATIC_DIR,
    UIBridge,
    build_anti_question_note,
    needs_datetime_grounding,
)


class Milestone12GTests(unittest.TestCase):
    def test_worlds_3d_disabled_skips_beach_routing_in_0ms(self) -> None:
        raw = json.loads((REPO_ROOT / "companion.json").read_text(encoding="utf-8"))
        self.assertIs(raw["features"]["worlds_3d"], False)
        self.assertFalse(Config(workspace_root=REPO_ROOT).feature_worlds_3d)

        class _NeverCall:
            def chat(self, *_a, **_kw):
                raise AssertionError("LLM router must NOT be called when worlds_3d=False")

        places = [{"id": "beach", "label": "Beach", "anchors": [{"id": "shore", "label": "Shoreline"}]}]
        got = route_turn_intent(_NeverCall(), "I want to go somewhere like beach", places, places[0]["anchors"], worlds_3d=False)
        self.assertFalse(got["router_used"])
        self.assertEqual(got["camera"], "keep")
        self.assertEqual(got["move_place"], "")
        self.assertEqual(got["move_anchor"], "")

    def test_strict_repeat_last_ignores_casual_again(self) -> None:
        class _EmptyRouter:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

        r_casual = route_turn_intent(_EmptyRouter(), "Let's see, you do that again", [], [], worlds_3d=False)
        self.assertEqual(r_casual["speak_mode"], "none")
        r_later = route_turn_intent(_EmptyRouter(), "try again later", [], [], worlds_3d=False)
        self.assertEqual(r_later["speak_mode"], "none")

        r_rep = route_turn_intent(_EmptyRouter(), "say that again", [], [], worlds_3d=False)
        self.assertEqual(r_rep["speak_mode"], "repeat_last")
        self.assertFalse(r_rep["router_used"])
        r_rep2 = route_turn_intent(_EmptyRouter(), "can you repeat your last reply?", [], [], worlds_3d=False)
        self.assertEqual(r_rep2["speak_mode"], "repeat_last")

    def test_conditional_datetime_grounding_and_anti_question_guard(self) -> None:
        self.assertTrue(needs_datetime_grounding("What's today's date and time?"))
        self.assertTrue(needs_datetime_grounding("Set a reminder for tomorrow morning"))
        self.assertFalse(needs_datetime_grounding("Hello, how are you?"))
        self.assertFalse(needs_datetime_grounding("Explain Python decorators simply."))

        captured: list[list[dict[str, str]]] = []

        class _SpyLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, **_kw):
                captured.append(msgs)
                return OllamaResult(ok=True, content="All calm here — how is your evening going?")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=_SpyLLM())
            # Turn 1: non-time prompt -> NO date/time line injected
            bridge.run_chat("Hello, how are you?", "off", lambda _e, _d: None)
            self.assertNotIn("Current exact local date and time:", captured[-1][0]["content"])
            # Turn 2: previous assistant ended with '?' -> anti-question cue injected!
            bridge.run_chat("Pretty good honestly.", "off", lambda _e, _d: None)
            self.assertIn("plain period", captured[-1][-2]["content"].lower())
            # Turn 3: time/date prompt -> exact date/time line injected in trailing system msg (keeps msgs[0] static)!
            bridge.run_chat("What's today's date and time?", "off", lambda _e, _d: None)
            self.assertNotIn("Current exact local date and time:", captured[-1][0]["content"])
            self.assertIn("Current exact local date and time:", captured[-1][-2]["content"])

        expected_note = "Keep the reply as a short, natural statement ending with a plain period."
        self.assertEqual(build_anti_question_note([{"role": "assistant", "content": "Doing great."}], "Tell me more about Python decorators please"), "")
        self.assertEqual(build_anti_question_note([{"role": "assistant", "content": "Doing great."}], "ok"), expected_note)
        self.assertEqual(build_anti_question_note([{"role": "assistant", "content": "What next?"}], "ok"), expected_note)
        self.assertEqual(build_anti_question_note([], "stop asking questions"), expected_note)

    def test_active_setup_reports_resolved_kokoro_when_provider_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), voice_provider="auto", voice_kokoro_voice="af_heart", voice_model="en-US-AvaNeural")
            bridge = UIBridge(cfg)
            with patch("assistant.voice.providers.kokoro_provider.is_available", return_value=True):
                settings = bridge.get_settings()
                st = bridge.status()
            self.assertEqual(settings["info"]["voice_provider"], "kokoro (auto)")
            self.assertEqual(settings["info"]["voice_model"], "af_heart")
            self.assertEqual(settings["info"]["voice_rate"], "0.97x")
            self.assertEqual(st["voice"]["provider"], "kokoro")
            self.assertEqual(st["voice"]["model"], "af_heart")
            self.assertEqual(st["features"]["worlds_3d"], False)

    def test_static_js_segment_spacing_hidden_worlds_and_visible_arm_motion(self) -> None:
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        settings_js = (STATIC_DIR / "settings.js").read_text(encoding="utf-8")
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        motion = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8")

        for name, txt in (("app.js", app_js), ("settings.js", settings_js), ("index.html", html), ("vrm_motion.js", motion), ("vrm_stage.js", stage)):
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), f"External URL in {name}")

        self.assertIn("function joinSegmentText(", app_js)
        self.assertIn("joinSegmentText(streamedText, segTxt)", app_js)
        self.assertIn("setWorldsEnabled", settings_js)
        self.assertIn('class="mini-seg hidden" data-settings-sub="worlds"', html)

        # Visible arm/elbow/shoulder/torso speaking deltas within compact line budget
        self.assertLessEqual(len(motion.splitlines()), 220)
        self.assertIn("lArmZ = -(1.19 - talk * 0.065", motion)
        self.assertIn("rArmZ = 1.19 - talk * 0.065", motion)
        self.assertIn("lElbow = 0.26 + talk * 0.26", motion)
        self.assertIn("camZMul: 1.24", stage)


if __name__ == "__main__":
    unittest.main()
