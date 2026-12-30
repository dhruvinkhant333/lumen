"""Offline unit tests for Milestone 12D (Local CPU Kokoro-ONNX TTS, Auto Routing, Scorecard Fixes)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.life.vibe import analyze_turn_vibe  # noqa: E402
from assistant.ui.server import STATIC_DIR, create_server, resolve_tts_provider  # noqa: E402
from assistant.voice.providers import kokoro_provider as kp  # noqa: E402


class Milestone12DTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "companion.json").write_text(
            json.dumps({
                "persona": {"name": "Aria"},
                "voice": {
                    "provider": "auto",
                    "model": "en-IN-NeerjaNeural",
                    "kokoro_voice": "af_bella",
                    "kokoro_model_path": "data/models/kokoro/kokoro-v1.0.onnx",
                    "kokoro_voices_path": "data/models/kokoro/voices-v1.0.bin",
                    "rate": "+4%",
                    "thinking_fillers": False,
                },
                "ui": {"theme": "midnight", "layout": "split", "presence": "orb", "stage_mode": "portrait", "language": "en"},
            }),
            encoding="utf-8",
        )
        self.cfg = Config(workspace_root=self.root)
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.srv = create_server(cfg=self.cfg, port=0)
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=3.0)
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json", "X-Companion-Token": self.srv.bridge.token}
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_kokoro_pcm_cues_and_missing_fallback(self) -> None:
        # Missing model files -> is_available() safely returns False
        self.assertFalse(kp.is_available(self.cfg))

        # Soft calm speed prosody matches mood map
        self.assertEqual(kp.speed_for_expression("happy"), 1.01)
        self.assertEqual(kp.speed_for_expression("teasing_smirk"), 1.01)
        self.assertEqual(kp.speed_for_expression("warm_care"), 0.93)
        self.assertEqual(kp.speed_for_expression("neutral"), 0.97)

        # Create dummy model files and mock kokoro_onnx instance with create_timed
        m_path, v_path = kp.resolve_kokoro_paths(self.cfg)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_bytes(b"fake-onnx")
        v_path.write_bytes(b"fake-voices")

        class _Timing:
            def __init__(self, phoneme: str, start: float, end: float) -> None:
                self.phoneme = phoneme
                self.start = start
                self.end = end

        class _FakeKokoro:
            def create_timed(self, text: str, voice: str, speed: float, lang: str):
                # 0.4s of gentle float32 wave at 24000 Hz
                samples = [0.25 if (i % 100) < 50 else -0.25 for i in range(9600)]
                return samples, 24000, [_Timing("h", 0.05, 0.12), _Timing("o", 0.12, 0.36)]

        with patch.object(kp, "_get_kokoro", return_value=_FakeKokoro()):
            pcm, dur_ms, cues = kp.synthesize_pcm("Hello there!", self.cfg, expression="teasing_smirk")
        self.assertGreater(len(pcm), 0)
        self.assertEqual(len(pcm) % 2, 0)
        self.assertGreater(dur_ms, 0)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["text"], "Hello")
        self.assertEqual(cues[0]["time_ms"], 50)
        self.assertEqual(cues[0]["char_start"], 0)
        self.assertEqual(cues[0]["char_end"], 5)
        self.assertEqual(cues[1]["text"], "there!")
        self.assertEqual(cues[1]["char_start"], 6)
        self.assertEqual(cues[1]["char_end"], 12)

        # Empty timings gracefully fall back to proportional cues
        fb_cues = kp.timings_to_cues("One two three", [], 600)
        self.assertEqual(len(fb_cues), 3)
        self.assertEqual(fb_cues[0]["time_ms"], 0)
        self.assertGreater(fb_cues[2]["time_ms"], fb_cues[0]["time_ms"])

        # Absent kokoro_onnx import returns False without raising
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(kp.is_available(self.cfg))

    def test_auto_voice_routing_and_settings_persistence(self) -> None:
        self.assertEqual(resolve_tts_provider(self.cfg, "en", kokoro_ok=True), "kokoro")
        self.assertEqual(resolve_tts_provider(self.cfg, "en", kokoro_ok=False), "edge")

        # Fallback from kokoro failure -> edge -> piper
        events: list[tuple[str, dict]] = []
        fake_ent = {"id": "aria", "name": "Aria", "kind": "companion", "voice": {}}
        with patch("assistant.voice.providers.kokoro_provider.is_available", return_value=True), \
             patch("assistant.voice.providers.kokoro_provider.stream_kokoro_to_pwcat", side_effect=RuntimeError("kokoro boom")), \
             patch("assistant.voice.providers.edge_provider.stream_edge_chunks_to_pwcat", side_effect=RuntimeError("edge boom")), \
             patch.object(self.srv.bridge, "_speak_sentences") as mock_piper:
            self.srv.bridge._speak_reply_sse("Hello friend.", fake_ent, self.cfg, False, "en", lambda e, d: events.append((e, d)), expression="happy")
            mock_piper.assert_called_once()

        # Settings API persists voice.provider and voice.kokoro_voice
        code, data = self._req("POST", "/api/settings", {"voice": {"provider": "kokoro", "kokoro_voice": "af_heart"}})
        self.assertEqual(code, 200)
        self.assertEqual(data["settings"]["voice"]["provider"], "kokoro")
        self.assertEqual(data["settings"]["voice"]["kokoro_voice"], "af_heart")

        # Reject invalid provider / kokoro voice
        bad_p, _ = self._req("POST", "/api/settings", {"voice": {"provider": "cloud_xyz"}})
        self.assertEqual(bad_p, 400)
        bad_v, _ = self._req("POST", "/api/settings", {"voice": {"kokoro_voice": "unknown_voice"}})
        self.assertEqual(bad_v, 400)

        # Static UI exposes Voice Engine & Kokoro Voice selects with zero external URLs
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        settings_js = (STATIC_DIR / "settings.js").read_text(encoding="utf-8")
        self.assertIn("voice-provider-select", html)
        self.assertIn("kokoro-voice-select", html)
        self.assertIn("Kokoro (Local CPU)", html)
        self.assertIn("voiceProviderSelect", settings_js)
        self.assertIn("kokoroVoiceSelect", settings_js)
        for name, txt in (("index.html", html), ("settings.js", settings_js)):
            self.assertIsNone(re.search(r"https?://", txt), f"External URL in {name}")

    def test_scorecard_four_banter_brevity_root_cause_fixes(self) -> None:
        # The exact 4 failed scorecard cases were banter_3, banter_4, banter_5, banter_7 (all too_long > 45 words).
        cases = (
            ("banter_3", "I'm exhausted after staring at code all afternoon.", "warm_care"),
            ("banter_4", "Roast my habit of opening 40 browser tabs.", "playful_tease"),
            ("banter_5", "Chai or coffee at midnight?", "curious_engaged"),
            ("banter_7", "What are you up to right now?", "curious_engaged"),
        )
        for cid, prompt, _expected_group in cases:
            v = analyze_turn_vibe(prompt, [], "night")
            self.assertRegex(v["reply_guidance"].lower(), r"max\s+(?:2[0-9]|3[0-5])\s+words", f"{cid} guidance missing crisp word cap: {v}")
        sys_prompt = build_system_prompt(self.cfg)
        self.assertIn("under 30 words", sys_prompt.lower())

    def test_emoji_sanitization_english_lock_datetime_grounding_and_select_css(self) -> None:
        from datetime import datetime
        from assistant.memory.store import MemoryStore
        from assistant.models.ollama_client import OllamaResult
        from assistant.ui.server import format_local_datetime_note

        # (a) Emoji stripping before Kokoro TTS while keeping punctuation and display cues
        self.assertEqual(kp.sanitize_tts_text("All set! 😊✨ Let's go 🚀"), "All set! Let's go")
        self.assertEqual(kp.sanitize_tts_text("**Hey** `there` #1 ❤️"), "Hey there 1")

        seen_texts: list[str] = []

        class _EmojiSpyKokoro:
            def create_timed(self, text: str, voice: str, speed: float, lang: str):
                seen_texts.append(text)
                return [0.1] * 4800, 24000, []

        m_path, v_path = kp.resolve_kokoro_paths(self.cfg)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_bytes(b"fake-onnx")
        v_path.write_bytes(b"fake-voices")
        with patch.object(kp, "_get_kokoro", return_value=_EmojiSpyKokoro()):
            _pcm, _dur, cues = kp.synthesize_pcm("All set! 😊 Let's go 🚀", self.cfg)
        self.assertEqual(seen_texts, ["All set! Let's go"])
        self.assertNotIn("😊", seen_texts[0])
        self.assertNotIn("🚀", seen_texts[0])
        self.assertEqual([c["text"] for c in cues], ["All", "set!", "Let's", "go"])

        # (b) Strict English lock: zero Hinglish example phrases & excludes hinglish exemplars
        db = MemoryStore(self.cfg.memory_db_path)
        try:
            db.add_style_exemplar("aria", "kya kar rahi ho?", "Arre bas chill kar rahi hoon!", lang="hinglish", vibe="playful_tease", source="upvote")
            db.add_style_exemplar("aria", "what are you doing?", "Just keeping an eye on your code.", lang="en", vibe="playful_tease", source="upvote")
        finally:
            db.close()

        captured: dict = {}

        class _CapLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None):
                captured["msgs"] = msgs
                return OllamaResult(ok=True, content="Right here — what is the date question?")

        self.srv.bridge._client_override = _CapLLM()
        self.srv.bridge.run_chat("What is today's date and time?", "off", lambda _e, _d: None, lang="en")
        prefix_sys = captured["msgs"][0]["content"]
        lang_sys = captured["msgs"][-2]["content"]
        for bad in ("yaad aa gayi", "chalo bhaago", "kya chal raha", "Arre bas chill"):
            self.assertNotIn(bad.lower(), prefix_sys.lower())
            self.assertNotIn(bad.lower(), lang_sys.lower())
        self.assertIn("Just keeping an eye on your code.", lang_sys)
        self.assertIn("English only", lang_sys)

        # (c) Grounded exact local date and time in trailing dynamic system message while msgs[0] stays invariant
        now_dt = datetime.now()
        expected_date = f"{now_dt.strftime('%B')} {now_dt.day}, {now_dt.year}"
        self.assertIn(expected_date, lang_sys)
        self.assertRegex(lang_sys, r"\b\d{1,2}:\d{2}\s+(?:AM|PM)\b")
        en_prefix = build_system_prompt(self.cfg, lang="en").rstrip()
        self.assertEqual(prefix_sys, en_prefix)
        self.assertNotIn("Current exact local date and time:", prefix_sys)
        self.assertIn("Current exact local date and time:", lang_sys)
        fixed_note = format_local_datetime_note(datetime(2026, 12, 27, 12, 37))
        self.assertIn("Sunday, December 27, 2026, 12:37 PM", fixed_note)

        # (d) Dark Liquid Glass select styling in layout.css
        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        self.assertIn(".glass-select", css)
        self.assertIn("color-scheme: dark", css)
        self.assertIn(".glass-select option", css)

    def test_live_kokoro_dispatch_after_settings_and_pipelined_sentence1(self) -> None:
        from assistant.models.ollama_client import OllamaResult

        # Repro exact live bug: data/entities/aria/entity.json has "voice": {"provider": "edge"}
        ent_dir = self.cfg.data_dir / "entities" / "aria"
        ent_dir.mkdir(parents=True, exist_ok=True)
        (ent_dir / "entity.json").write_text(
            json.dumps({
                "id": "aria", "name": "Aria", "kind": "companion", "gender": "female",
                "voice": {"provider": "edge", "voice_id": "en-IN-NeerjaNeural", "rate": "+4%"},
            }),
            encoding="utf-8",
        )

        # Flip Settings from "edge" -> "kokoro"
        c1, _ = self._req("POST", "/api/settings", {"voice": {"provider": "edge"}})
        self.assertEqual(c1, 200)
        c2, _ = self._req("POST", "/api/settings", {"voice": {"provider": "kokoro", "kokoro_voice": "af_bella"}})
        self.assertEqual(c2, 200)

        class _FakeLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, *_a, **_kw):
                return OllamaResult(ok=True, content="First sentence. Second sentence here.")

        self.srv.bridge._client_override = _FakeLLM()
        kokoro_calls: list[str] = []
        edge_calls: list[str] = []

        def _fake_kokoro(txt, *_a, on_audio_start=None, **_kw):
            kokoro_calls.append(txt)
            if on_audio_start:
                on_audio_start({"duration_ms": 500, "cues": [], "provider": "kokoro"})
            return {"provider": "kokoro", "first_audio_ms": 42.0, "total_ms": 80.0, "cues": [], "duration_ms": 500}

        def _fake_edge(txt, *_a, **_kw):
            edge_calls.append(txt)
            return (10.0, [])

        class _FakeStdin:
            def write(self, _b): return len(_b)
            def flush(self): pass
            def close(self): pass

        class _FakePipeProc:
            def __init__(self, *_a, **_kw):
                self.stdin = _FakeStdin()
                self.stderr = _FakeStdin()
            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass

        # (a1) Voiced /api/chat invokes KokoroSentenceStreamer (kokoro_provider), NOT edge_provider
        with patch.object(kp, "is_available", return_value=True), \
             patch.object(kp, "synthesize_pcm", return_value=(b"\x00\x00" * 800, 80, [])), \
             patch("shutil.which", return_value="/usr/bin/pw-cat"), \
             patch("subprocess.Popen", _FakePipeProc), \
             patch("assistant.voice.providers.edge_provider.stream_edge_chunks_to_pwcat", side_effect=_fake_edge):
            evs_c = []
            self.srv.bridge.run_chat("Say hello", "off", lambda e, d: evs_c.append((e, d)), lang="en", speak=True)
        self.assertIn("audio_start", [e for e, _ in evs_c])
        self.assertEqual(len(edge_calls), 0)

        # (a2) /api/voice/stop also invokes KokoroSentenceStreamer (kokoro_provider), NOT edge_provider
        fake_wav = self.root / "voice_k.wav"
        fake_wav.write_bytes(b"RIFFdata")
        proc = types.SimpleNamespace(poll=lambda: 0)
        with patch("assistant.voice.audio._stop_process"), \
             patch("assistant.voice.stt.transcribe_wav", return_value=("What is the capital of France?", "en")), \
             patch.object(kp, "is_available", return_value=True), \
             patch.object(kp, "synthesize_pcm", return_value=(b"\x00\x00" * 800, 80, [])), \
             patch("shutil.which", return_value="/usr/bin/pw-cat"), \
             patch("subprocess.Popen", _FakePipeProc), \
             patch("assistant.voice.providers.edge_provider.stream_edge_chunks_to_pwcat", side_effect=_fake_edge):
            evs_v = []
            self.srv.bridge.stream_voice_stop(proc, fake_wav, "en", lambda e, d: evs_v.append((e, d)))
        self.assertIn("audio_start", [e for e, _ in evs_v])
        self.assertEqual(len(edge_calls), 0)

        # (b) True pipelining: on_audio_start fires for Sentence 1 BEFORE Sentence 2 finishes synthesizing
        s2_release = threading.Event()
        s1_started = threading.Event()

        def _gated_synth(sent, *_a, **_kw):
            if sent.startswith("Second"):
                s2_release.wait(timeout=3.0)
            return b"\x00\x00" * 1600, 120, [{"text": sent.split()[0], "time_ms": 0, "start_ms": 0, "end_ms": 100, "char_start": 0, "char_end": 5}]

        class _FakeStdin:
            def write(self, _b): return len(_b)
            def flush(self): pass
            def close(self): pass

        class _FakeProc:
            def __init__(self, *_a, **_kw):
                self.stdin = _FakeStdin()
                self.stderr = _FakeStdin()
            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass

        def _on_start(_meta):
            s1_started.set()
            s2_release.set()

        with patch("shutil.which", return_value="/usr/bin/pw-cat"), \
             patch("subprocess.Popen", _FakeProc), \
             patch.object(kp, "synthesize_pcm", side_effect=_gated_synth):
            out = kp.stream_kokoro_to_pwcat("First sentence. Second sentence.", self.cfg, on_audio_start=_on_start)
        self.assertTrue(s1_started.is_set(), "on_audio_start must fire BEFORE Sentence 2 completes")
        self.assertEqual(out["provider"], "kokoro")
        self.assertGreaterEqual(len(out["cues"]), 2)


if __name__ == "__main__":
    unittest.main()
