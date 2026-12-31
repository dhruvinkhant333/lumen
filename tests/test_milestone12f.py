"""Offline unit tests for Milestone 12F (tag stripping, Clause-1 flush, 5-viseme lip-sync, router fast-path, choreography)."""

from __future__ import annotations

import re
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.entities.registry import extract_expression_tag  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.envelope import strip_expression_tags  # noqa: E402
from assistant.ui.intent_router import route_turn_intent  # noqa: E402
from assistant.ui.server import STATIC_DIR, _stream_buffered_impl  # noqa: E402
from assistant.voice.providers.kokoro_provider import (  # noqa: E402
    SentenceChunker,
    sanitize_tts_text,
    timings_to_visemes,
)


class Milestone12FTests(unittest.TestCase):
    def test_streaming_bare_expression_tag_stripped_and_emitted_at_ttft(self) -> None:
        # Direct helper checks (bare tags, compound tags, [expr:...] tags, preserve normal brackets)
        self.assertEqual(extract_expression_tag("[soft_smile] Hello there."), ("soft_smile", "Hello there."))
        self.assertEqual(extract_expression_tag("[sleepy_warm_care] I hear you."), ("sleepy", "I hear you."))
        self.assertEqual(strip_expression_tags("Hey [soft_smile] Leo [curious_tilt] ok?").replace("  ", " ").strip(), "Hey Leo ok?")
        self.assertEqual(strip_expression_tags("Array value [0] stays intact."), "Array value [0] stays intact.")
        self.assertEqual(sanitize_tts_text("[soft_smile] Hello [warm_care] there!"), "Hello there!")

        # Streaming prefix split right across the bracketed tag
        exprs: list[str] = []
        streamed: list[str] = []
        tokens: list[str] = []

        class _SplitTagLLM:
            def chat_stream(self, _msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None):
                for ch in ("[soft_", "smile] Take a ", "quiet breath, [warm_care] okay?"):
                    if on_token:
                        on_token(ch)
                return OllamaResult(ok=True, content="[soft_smile] Take a quiet breath, [warm_care] okay?")

        def _emit(ev: str, data: dict) -> None:
            if ev == "token":
                tokens.append(data["text"])

        _res, state = _stream_buffered_impl(
            _SplitTagLLM(),
            [{"role": "user", "content": "hi"}],
            False,
            _emit,
            on_stream_tok=streamed.append,
            on_expr=exprs.append,
        )
        self.assertEqual(state, "stream")
        self.assertEqual(exprs, ["soft_smile"])
        joined_tok = "".join(tokens)
        joined_pipe = "".join(streamed)
        self.assertNotIn("[soft_smile]", joined_tok)
        self.assertNotIn("[warm_care]", joined_tok)
        self.assertNotIn("[soft_smile]", joined_pipe)
        self.assertNotIn("[warm_care]", joined_pipe)
        self.assertIn("Take a", joined_tok)

        # Prompt bans sterile clichés from edge_1 scorecard failure while staying compact
        prompt = build_system_prompt(Config(workspace_root=REPO_ROOT))
        self.assertLessEqual(len(prompt.split()), 220)
        self.assertIn("what's on your mind", prompt.lower())
        self.assertIn("how are you feeling right now", prompt.lower())

    def test_sentence_chunker_flushes_clause1_early_and_keeps_chunk2_sentence_based(self) -> None:
        sc = SentenceChunker()
        self.assertEqual(sc.feed("Yes, "), [])  # < 4 words -> wait for fuller first clause
        self.assertEqual(sc.feed("take your time today, "), ["Yes, take your time today,"])
        # Chunk 2+ stays on full sentence boundaries (does NOT split on comma!)
        self.assertEqual(sc.feed("we can pause here, have tea, and chat "), [])
        self.assertEqual(sc.feed("later. Next thought "), ["we can pause here, have tea, and chat later."])
        self.assertEqual(sc.flush(), ["Next thought"])

        # Em-dash breath break >= 4 words also flushes Chunk 1 immediately
        sc2 = SentenceChunker()
        self.assertEqual(sc2.feed("I am right here — "), ["I am right here —"])

    def test_kokoro_timings_to_five_visemes_and_empty_fallback(self) -> None:
        timings = [
            SimpleNamespace(phoneme="h", start=0.10, end=0.14),
            SimpleNamespace(phoneme="ɑ", start=0.14, end=0.22),
            SimpleNamespace(phoneme="ɪ", start=0.22, end=0.28),
            SimpleNamespace(phoneme="ˈ", start=0.28, end=0.30),
            SimpleNamespace(phoneme="o", start=0.30, end=0.38),
            SimpleNamespace(phoneme="u", start=0.38, end=0.46),
            SimpleNamespace(phoneme="i", start=0.46, end=0.54),
            SimpleNamespace(phoneme="m", start=0.54, end=0.60),
        ]
        vis = timings_to_visemes(timings, time_offset_ms=100)
        self.assertTrue(vis)
        kinds = {item["v"] for item in vis}
        self.assertTrue({"aa", "ee", "oh", "ou", "ih", "sil"}.issubset(kinds))
        self.assertTrue(all(0.0 <= item["w"] <= 1.0 and item["t"] >= 200 for item in vis))
        # Empty / None safely returns []
        self.assertEqual(timings_to_visemes(None), [])
        self.assertEqual(timings_to_visemes([]), [])

    def test_intent_router_fast_path_skips_llm_under_5ms(self) -> None:
        class _FailIfCalled:
            def chat(self, *_a, **_kw):
                raise AssertionError("Fast-path should NOT invoke LLM router")

        places = [{"id": "home", "anchors": [{"id": "desk"}]}]
        anchors = places[0]["anchors"]
        t0 = time.monotonic()
        r_rep = route_turn_intent(_FailIfCalled(), "say that again", places, anchors)
        r_sil = route_turn_intent(_FailIfCalled(), "don't speak, just answer", places, anchors)
        r_in = route_turn_intent(_FailIfCalled(), "zoom in", places, anchors)
        r_out = route_turn_intent(_FailIfCalled(), "zoom out", places, anchors)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertLess(elapsed_ms, 5.0)
        self.assertEqual(r_rep["speak_mode"], "repeat_last")
        self.assertEqual(r_sil["speak_mode"], "none")
        self.assertEqual(r_in["camera"], "closeup")
        self.assertEqual(r_out["camera"], "room")

    def test_static_js_visemes_choreography_and_no_external_urls(self) -> None:
        stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_expressions.js").read_text(encoding="utf-8")
        motion = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        pres = (STATIC_DIR / "presence.js").read_text(encoding="utf-8")
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

        for name, txt in (("vrm_stage.js", stage), ("vrm_motion.js", motion), ("presence.js", pres), ("app.js", app_js)):
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), f"External URL in {name}")

        # 5-viseme blendshapes + RMS fallback + saccades
        for tok in ('["aa", "ih", "ou", "ee", "oh"]', "setVisemes", "pushVisemes", "_saccadeT", "setUserTyping"):
            self.assertIn(tok, stage)
        # Upper-body / arm / typing / nod choreography within compact budget
        self.assertLessEqual(len(motion.splitlines()), 220)
        for tok in ("setUserTyping", "this._typing", "nodBeat", "lElbow", "rHandZ"):
            self.assertIn(tok, motion)
        self.assertIn("setUserTyping", pres)
        self.assertIn("AriaPresence.setUserTyping", app_js)
        self.assertIn("AriaPresence.setVisemes", app_js)


if __name__ == "__main__":
    unittest.main()
