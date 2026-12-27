"""Offline unit tests for Milestone 12I (small.en STT switcher, softer VAD, casual num_predict cap, avatar honesty, inline italic)."""

from __future__ import annotations

import importlib.util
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

from assistant.cli import CASUAL_NUM_PREDICT, build_system_prompt, pick_num_predict, should_think, should_think_voice  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.server import STATIC_DIR, UIBridge  # noqa: E402
from assistant.voice import stt  # noqa: E402
from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer, SentenceChunker  # noqa: E402


def _load_scorecard():
    spec = importlib.util.spec_from_file_location("eval_scorecard", REPO_ROOT / "scripts" / "eval_scorecard.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Milestone12ITests(unittest.TestCase):
    def test_stt_small_en_default_settings_persistence_and_softer_vad(self) -> None:
        raw = json.loads((REPO_ROOT / "companion.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["stt"]["model"], "small.en")
        self.assertEqual(raw["stt"]["beam_size"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            self.assertEqual(cfg.whisper_model, "small.en")
            bridge = UIBridge(cfg)
            self.assertEqual(bridge.get_settings()["stt"]["model"], "small.en")
            self.assertEqual(bridge.get_settings()["info"]["stt_model"], "small.en")

            with patch.object(bridge, "prewarm_stt", return_value=True) as mock_warm:
                code, res = bridge.update_settings({"stt": {"model": "base.en"}})
                self.assertEqual(code, 200)
                self.assertTrue(res["ok"])
                self.assertEqual(res["settings"]["stt"]["model"], "base.en")
                mock_warm.assert_called_once()
                # Persisted cleanly into data/companion.json
                saved = json.loads((Path(tmp) / "data" / "companion.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["stt"]["model"], "base.en")
                self.assertEqual(Config(workspace_root=Path(tmp)).whisper_model, "base.en")

                code_bad, _ = bridge.update_settings({"stt": {"model": "invalid-model"}})
                self.assertEqual(code_bad, 400)

            wav = Path(tmp) / "soft.wav"
            wav.write_bytes(b"RIFFdummy")
            seen_kwargs: dict[str, object] = {}

            class _FakeModel:
                def transcribe(self, path, language="en", vad_filter=True, beam_size=1, vad_parameters=None, initial_prompt=None, **kw):
                    seen_kwargs["vad_filter"] = vad_filter
                    seen_kwargs["vad_parameters"] = vad_parameters
                    seen_kwargs["beam_size"] = beam_size
                    seen_kwargs["initial_prompt"] = initial_prompt
                    return [], None

            with patch.object(stt, "_load_model", return_value=_FakeModel()):
                stt.transcribe_wav(wav, model_size="small.en", beam_size=1)
            self.assertTrue(seen_kwargs["vad_filter"])
            self.assertEqual(
                seen_kwargs["vad_parameters"],
                {"threshold": 0.35, "min_silence_duration_ms": 300, "speech_pad_ms": 250},
            )
            self.assertIn("STT", str(seen_kwargs["initial_prompt"]))
            self.assertIn("Aria", str(seen_kwargs["initial_prompt"]))
            self.assertIn("Kokoro", str(seen_kwargs["initial_prompt"]))

    def test_casual_num_predict_cap_vs_detailed_queries(self) -> None:
        self.assertEqual(CASUAL_NUM_PREDICT, 120)
        self.assertEqual(pick_num_predict("Hair, Mouth and Hand movement"), CASUAL_NUM_PREDICT)
        self.assertEqual(pick_num_predict("Hey Aria, how are you?"), 120)
        self.assertIsNone(pick_num_predict("Explain gradient descent in Python"))
        self.assertIsNone(pick_num_predict("Write code to reverse a linked list"))
        self.assertIsNone(pick_num_predict("List 3 good sci-fi movies"))
        self.assertIsNone(pick_num_predict("Why does overfitting happen?"))
        self.assertIsNone(pick_num_predict("Short chat", think=True))

        seen_limits: list[int | None] = []

        class _SpyLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None, num_predict=None):
                seen_limits.append(num_predict)
                return OllamaResult(ok=True, content="All good.")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False, num_predict=512)
            bridge = UIBridge(cfg, client=_SpyLLM())
            bridge.run_chat("Hair, Mouth and Hand movement", "off", lambda _e, _d: None)
            bridge.run_chat("Explain how transformers work step by step", "off", lambda _e, _d: None)
            self.assertEqual(seen_limits, [120, None])

    def test_bare_expression_prefix_stripped_cleanly(self) -> None:
        from assistant.entities.registry import extract_expression_tag
        from assistant.ui.envelope import strip_expression_prefix, strip_expression_tags

        self.assertEqual(strip_expression_prefix("sleepy_warm_care That sounds nice."), "That sounds nice.")
        self.assertEqual(strip_expression_tags("sleepy_warm_care That sounds nice."), "That sounds nice.")
        self.assertEqual(strip_expression_tags("soft_smile Hey there."), "Hey there.")
        self.assertEqual(strip_expression_tags("Happy birthday Leo!"), "Happy birthday Leo!")
        expr, rest = extract_expression_tag("sleepy_warm_care That sounds nice.")
        self.assertEqual(expr, "sleepy")
        self.assertEqual(rest, "That sounds nice.")
        self.assertIn("plain statement (period)", build_system_prompt().lower())

    def test_single_sentence_no_duplicate_and_semicolon_flush(self) -> None:
        # Semicolon chunking flushes both halves completely
        sc = SentenceChunker()
        parts = sc.feed("No worries about the drive speed; ")
        parts.extend(sc.feed("everything looks smooth now."))
        parts.extend(sc.flush())
        self.assertEqual(parts, ["No worries about the drive speed;", "everything looks smooth now."])

        # Single-sentence streamed turn emits audio_start ONCE and ZERO duplicate audio_segment
        class _FakeProc:
            def __init__(self, *_a, **_kw):
                import io
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()
            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass

        events: list[tuple[str, dict]] = []
        single_reply = "Let me check the system status on that drive number for you?"

        class _SingleSentLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")
            def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None, num_predict=None):
                if on_token:
                    on_token(single_reply)
                return OllamaResult(ok=True, content=single_reply)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False, voice_provider="kokoro")
            bridge = UIBridge(cfg, client=_SingleSentLLM())
            with (
                patch("assistant.voice.providers.kokoro_provider.is_available", return_value=True),
                patch("assistant.voice.providers.kokoro_provider._synth_with_visemes", return_value=(b"\x00\x00" * 800, 100, [], [])),
                patch("assistant.voice.providers.kokoro_provider.shutil.which", return_value="/usr/bin/pw-cat"),
                patch("assistant.voice.providers.kokoro_provider.subprocess.Popen", _FakeProc),
            ):
                bridge.run_chat("say hello aloud", "auto", lambda e, d: events.append((e, d)), speak=True)

        starts = [d for e, d in events if e == "audio_start"]
        segs = [d for e, d in events if e == "audio_segment"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["text"], single_reply)
        self.assertEqual(segs, [])

    def test_auto_think_skips_casual_speech_improvement_prompt(self) -> None:
        casual = "Nothing, I am just working on your speech improvement and you know motion detector"
        self.assertFalse(should_think(casual, "auto"))
        self.assertFalse(should_think_voice(casual, "auto"))
        self.assertTrue(should_think("Write code to debug this traceback", "auto"))
        self.assertTrue(should_think("Calculate the complexity tradeoff step by step", "auto"))
        self.assertTrue(should_think("Explain how attention works in transformers in detail", "auto"))

    def test_avatar_honesty_prompt_and_scorecard_denial_checks(self) -> None:
        prompt = build_system_prompt().lower()
        self.assertNotIn("don't have hands", prompt)
        self.assertNotIn("don't have real hair", prompt)
        self.assertIn("visible on screen with hair, eyes, and hands", prompt)
        self.assertIn("never pretend to perform an unrigged movement", prompt)

        sc = _load_scorecard()
        g1 = sc.grade_reply({"id": "h1", "prompt": "Fix your hair", "max_words": 45}, "I don't have real hair, sorry!")
        self.assertFalse(g1["passed"])
        self.assertIn("i don't have real hair", g1["cliches"])

        g2 = sc.grade_reply({"id": "h2", "prompt": "Hi", "max_words": 45}, "Ready when you are. Just tell me what needs doing!")
        self.assertFalse(g2["passed"])
        self.assertIn("just tell me what needs doing", g2["cliches"])

        g3 = sc.grade_reply({"id": "h3", "prompt": "Fix your hair", "max_words": 45}, "Haha, I wish — that animation isn't wired up yet.")
        self.assertTrue(g3["passed"])

    def test_static_js_stt_selector_and_safe_inline_italic_rendering(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        settings_js = (STATIC_DIR / "settings.js").read_text(encoding="utf-8")
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

        for name, txt in (("index.html", html), ("settings.js", settings_js), ("app.js", app_js)):
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), f"External URL in {name}")

        self.assertIn('id="stt-model-select"', html)
        self.assertIn('value="small.en"', html)
        self.assertIn('value="base.en"', html)
        self.assertIn('id="info-stt"', html)
        self.assertIn("sttModelSelect", settings_js)
        self.assertIn("stt: { model: sttModelSelect.value }", settings_js)

        self.assertIn('document.createElement("em")', app_js)
        self.assertIn('document.createElement("strong")', app_js)
        self.assertIn("em.textContent = tok.slice(1, -1);", app_js)
        self.assertNotIn("innerHTML", app_js)


if __name__ == "__main__":
    unittest.main()
