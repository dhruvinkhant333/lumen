"""Offline tests for Milestone 12E: pure-English core, soft tone, compact prompt, and LLM->TTS pipelining."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config, load_config  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.server import UIBridge, resolve_reply_language  # noqa: E402
from assistant.voice.providers.kokoro_provider import (  # noqa: E402
    KOKORO_SPEED_MAP,
    KokoroSentenceStreamer,
    SentenceChunker,
)
from assistant.voice.stt import STTError, transcribe_wav  # noqa: E402


class _FakePipeProc:
    def __init__(self, *args, **kwargs) -> None:
        self.stdin = self
        self.stderr = self
        self.written = bytearray()
        self.closed = False

    def write(self, data: bytes) -> int:
        self.written.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        pass


class Milestone12ETests(unittest.TestCase):
    def test_hinglish_removed_from_ui_and_stt_locked_to_en(self) -> None:
        html = (REPO_ROOT / "src/assistant/ui/static/index.html").read_text(encoding="utf-8")
        app_js = (REPO_ROOT / "src/assistant/ui/static/app.js").read_text(encoding="utf-8")
        self.assertNotIn("Reply Language", html)
        self.assertNotIn('data-lang="hinglish"', html)
        self.assertNotIn("companion_lang", app_js)
        self.assertEqual(resolve_reply_language("hinglish me sunao", "hinglish"), "en")

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            wav.write_bytes(b"RIFF")
            captured: dict[str, object] = {}

            class _FakeModel:
                def transcribe(self, path, **kw):
                    captured.update(kw)
                    return [], type("Info", (), {"language": "hi"})()

            with patch("assistant.voice.stt._load_model", return_value=_FakeModel()):
                _txt, det = transcribe_wav(wav, language=None)
            self.assertEqual(captured.get("language"), "en")
            self.assertEqual(det, "en")
            with self.assertRaises(STTError):
                transcribe_wav(wav, language="hi")

        with tempfile.TemporaryDirectory() as tmp:
            st = MemoryStore(Path(tmp) / "m.db")
            try:
                rows = st.list_fillers(entity_id="aria")
                self.assertTrue(rows)
                self.assertTrue(all(r["lang"] == "en" for r in rows))
                ex = st.add_style_exemplar("aria", "Hey", "Hello there, how is your day?")
                self.assertEqual(ex["lang"], "en")
            finally:
                st.close()

    def test_compact_soft_static_prompt_without_cloned_examples_or_meta_rules(self) -> None:
        cfg = Config(workspace_root=REPO_ROOT)
        prompt = build_system_prompt(cfg)
        self.assertLessEqual(len(prompt.split()), 220)
        low = prompt.lower()
        for banned in (
            "what are we breaking today",
            "yaad aa gayi",
            "chalo bhaago",
            "no emojis",
            "sun rahi hoon",
            "hinglish",
        ):
            self.assertNotIn(banned, low)
        self.assertIn("soft", low)
        self.assertIn("calm", low)

    def test_soft_voice_defaults_and_settings_rate_display(self) -> None:
        raw = json.loads((REPO_ROOT / "companion.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["voice"]["provider"], "kokoro")
        self.assertEqual(raw["voice"]["kokoro_voice"], "af_heart")
        self.assertLessEqual(max(KOKORO_SPEED_MAP.values()), 1.01)
        self.assertLessEqual(KOKORO_SPEED_MAP["warm_care"], 0.94)
        self.assertEqual(KOKORO_SPEED_MAP["neutral"], 0.97)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), voice_provider="kokoro", voice_kokoro_voice="af_heart")
            bridge = UIBridge(cfg)
            with patch("assistant.voice.providers.kokoro_provider.is_available", return_value=True):
                info = bridge.get_settings()["info"]
                st_rate = bridge.status()["voice"]["rate"]
            self.assertEqual(info["voice_rate"], "0.97x")
            self.assertNotIn("%", info["voice_rate"])
            self.assertEqual(st_rate, "0.97x")

    def test_sentence_chunker_and_llm_to_tts_pipelining_overlap(self) -> None:
        sc = SentenceChunker()
        self.assertEqual(sc.feed("Hello there"), [])
        self.assertEqual(sc.feed(" friend. How "), ["Hello there friend."])
        self.assertEqual(sc.flush(), ["How"])

        s1_synth_started = threading.Event()
        s2_token_emitted_before_s1_done = threading.Event()
        synth_calls: list[str] = []
        audio_starts: list[dict[str, object]] = []
        segments: list[dict[str, object]] = []

        def _fake_synth(text, cfg, **kw):
            synth_calls.append(text)
            if len(synth_calls) == 1:
                s1_synth_started.set()
                s2_token_emitted_before_s1_done.wait(timeout=2.0)
            return b"\x00\x00" * 1600, 120, [{"text": text, "time_ms": 0, "start_ms": 0, "end_ms": 120, "char_start": 0, "char_end": len(text)}]

        streamer = KokoroSentenceStreamer(
            Config(workspace_root=REPO_ROOT),
            on_audio_start=lambda m: audio_starts.append(m),
            on_segment=lambda m: segments.append(m),
            synth_fn=_fake_synth,
        )
        with patch("shutil.which", return_value="/usr/bin/pw-cat"), patch("subprocess.Popen", _FakePipeProc):
            streamer.feed("First calm sentence. ")
            self.assertTrue(s1_synth_started.wait(timeout=1.0), "Sentence 1 synth should start immediately")
            self.assertFalse(audio_starts)
            s2_token_emitted_before_s1_done.set()
            streamer.feed("Second gentle sentence.")
            streamer.finish()
            out = streamer.wait(timeout_s=3.0)
        self.assertEqual(synth_calls, ["First calm sentence.", "Second gentle sentence."])
        self.assertEqual(len(audio_starts), 1)
        self.assertEqual(audio_starts[0]["text"], "First calm sentence.")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "Second gentle sentence.")
        self.assertGreaterEqual(out["duration_ms"], 240)

    def test_voiced_chat_streams_sentence1_without_premature_token_dump(self) -> None:
        s1_started = threading.Event()
        s2_released = threading.Event()
        events: list[tuple[str, dict[str, object]]] = []

        class _StreamingFakeClient:
            def chat(self, *args, **kwargs):
                return OllamaResult(ok=True, content='{"speak_mode":"speak_reply","camera":"keep","move_place":null,"move_anchor":null,"say_text":"","clean_prompt":"Tell me two calm lines"}')

            def chat_stream(self, messages, think=False, on_token=None, **kwargs):
                if on_token:
                    on_token("Take a quiet moment. ")
                    s1_started.wait(timeout=2.0)
                    s2_released.set()
                    on_token("Everything can wait for a minute.")
                return OllamaResult(ok=True, content="Take a quiet moment. Everything can wait for a minute.")

        def _fake_synth(text, cfg, **kw):
            s1_started.set()
            s2_released.wait(timeout=2.0)
            return b"\x00\x00" * 1200, 100, [{"text": text, "time_ms": 0, "start_ms": 0, "end_ms": 100, "char_start": 0, "char_end": len(text)}]

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), voice_provider="kokoro", voice_kokoro_voice="af_heart")
            bridge = UIBridge(cfg, client=_StreamingFakeClient())
            with (
                patch("assistant.voice.providers.kokoro_provider.is_available", return_value=True),
                patch("assistant.voice.providers.kokoro_provider.synthesize_pcm", side_effect=_fake_synth),
                patch("shutil.which", return_value="/usr/bin/pw-cat"),
                patch("subprocess.Popen", _FakePipeProc),
            ):
                bridge.run_chat("Tell me two calm lines", "off", lambda ev, data: events.append((ev, data)), speak=True)

        names = [e for e, _ in events]
        self.assertIn("voice_pending", names)
        self.assertIn("audio_start", names)
        self.assertIn("audio_end", names)
        self.assertNotIn("token", names[: names.index("audio_start")])
        self.assertTrue(s2_released.is_set())


if __name__ == "__main__":
    unittest.main()
