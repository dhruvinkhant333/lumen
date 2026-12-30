"""Offline unit tests for Milestone 12H (base.en pre-warmed STT, isolated life/lessons, chest-up portrait & finger curl)."""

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

from assistant.cli import _VOICE_REPLY_HINT, build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.memory import MemoryStore  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.server import STATIC_DIR, UIBridge  # noqa: E402
from assistant.voice import stt  # noqa: E402


class Milestone12HTests(unittest.TestCase):
    def test_stt_defaults_base_en_beam1_and_prewarm_async(self) -> None:
        raw = json.loads((REPO_ROOT / "companion.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["stt"]["model"], "small.en")
        self.assertEqual(raw["stt"]["beam_size"], 1)
        self.assertIs(raw["features"]["life_routines"], False)
        self.assertIs(raw["features"]["auto_lessons"], False)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            self.assertEqual(cfg.whisper_model, "small.en")
            self.assertEqual(cfg.whisper_beam_size, 1)
            self.assertFalse(cfg.feature_life_routines)
            self.assertFalse(cfg.feature_auto_lessons)

        self.assertTrue(callable(getattr(stt, "prewarm_async", None)))
        run_ui_src = (REPO_ROOT / "scripts" / "run_ui.py").read_text(encoding="utf-8")
        self.assertIn("prewarm_stt()", run_ui_src)

        with (
            patch.object(stt, "is_stt_available", return_value=True),
            patch.object(stt, "_load_model", return_value=object()) as mock_load,
        ):
            started = stt.prewarm_async("base.en")
            self.assertTrue(started)
            import time

            for _ in range(40):
                if mock_load.called:
                    break
                time.sleep(0.01)
            mock_load.assert_called_once_with("base.en")

    def test_life_routines_and_auto_lessons_isolated_from_prompts(self) -> None:
        self.assertNotIn("unclear audio", _VOICE_REPLY_HINT.lower())
        self.assertNotIn("garbled", _VOICE_REPLY_HINT.lower())
        self.assertNotIn("audio seems unclear", _VOICE_REPLY_HINT.lower())

        captured: list[list[dict[str, str]]] = []

        class _SpyLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, **_kw):
                captured.append(msgs)
                return OllamaResult(ok=True, content="All good here.")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                workspace_root=Path(tmp),
                feature_worlds_3d=False,
                feature_life_routines=False,
                feature_auto_lessons=False,
            )
            ms = MemoryStore(cfg.memory_db_path)
            ms.upsert_lesson(
                topic_key="coffee_habit",
                when_tags="coffee morning relax",
                lesson="STALE_LESSON_SHOULD_NOT_APPEAR",
                confidence=0.95,
                entity_id="aria",
            )
            ms.close()

            bridge = UIBridge(cfg, client=_SpyLLM())
            with patch.object(bridge.life, "prompt_note", return_value="making coffee at the study desk") as mock_note:
                bridge.run_chat("Hey Aria, morning coffee chat", "off", lambda _e, _d: None)
                mock_note.assert_not_called()

            sys_prompt = captured[-1][0]["content"]
            self.assertNotIn("making coffee", sys_prompt.lower())
            self.assertNotIn("STALE_LESSON_SHOULD_NOT_APPEAR", sys_prompt)
            self.assertNotIn("unclear audio", sys_prompt.lower())
            self.assertNotIn("garbled", sys_prompt.lower())

            # Opting back in restores prompt injection cleanly
            cfg_on = Config(
                workspace_root=Path(tmp),
                ui_stage_mode="world",
                feature_worlds_3d=True,
                feature_life_routines=True,
                feature_auto_lessons=True,
            )
            bridge_on = UIBridge(cfg_on, client=_SpyLLM())
            with patch.object(bridge_on.life, "prompt_note", return_value="making coffee at the study desk"):
                bridge_on.run_chat("Hey Aria, morning coffee chat", "off", lambda _e, _d: None)
            sys_prompt_on = captured[-1][-2]["content"]
            self.assertNotIn("making coffee", captured[-1][0]["content"].lower())
            self.assertIn("making coffee", sys_prompt_on.lower())
            self.assertIn("STALE_LESSON_SHOULD_NOT_APPEAR", sys_prompt_on)

        base_sys = build_system_prompt()
        self.assertNotIn("unclear audio", base_sys.lower())
        self.assertNotIn("garbled", base_sys.lower())

    def test_static_js_chest_up_portrait_and_finger_curl(self) -> None:
        stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8")
        motion = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")

        for name, txt in (("vrm_stage.js", stage), ("vrm_motion.js", motion)):
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), f"External URL in {name}")

        self.assertIn("camZMul: 1.24", stage)
        self.assertIn("focusRatio: 0.83", stage)
        self.assertLessEqual(len(motion.splitlines()), 220)
        for bone in ("leftIndexProximal", "rightLittleIntermediate", "FINGER_BONES"):
            self.assertIn(bone, motion)


if __name__ == "__main__":
    unittest.main()
