"""Deterministic tests for v1.3.1 KV-cache prefix stability across chat and voice turns."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.cli import _VOICE_REPLY_HINT, build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.ui.chat_routing import (  # noqa: E402
    HISTORY_EVICT_CHUNK,
    HISTORY_PROMPT_MAX_MESSAGES,
    assemble_chat_messages,
    build_stable_prompt_history,
)
from assistant.ui.server import UIBridge  # noqa: E402
from assistant.ui.voice_pipeline import stream_voice_stop  # noqa: E402


class _SpyOllama:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, *_a, **_kw):
        return SimpleNamespace(ok=True, content="{}", tool_calls=[])

    def chat_stream(self, msgs, think=False, on_token=None, **_kw):
        self.calls.append([dict(m) for m in msgs])
        txt = self._replies.pop(0) if self._replies else "Got it."
        if on_token is not None:
            on_token(txt)
        return SimpleNamespace(ok=True, content=txt, tool_calls=[])


class KVCachePrefixStabilityTests(unittest.TestCase):
    def test_three_chat_turns_share_identical_sys_and_append_only_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            anim_dir = tmp_path / "data" / "entities" / "aria" / "animations"
            anim_dir.mkdir(parents=True, exist_ok=True)
            (anim_dir / "backflip.vrma").write_bytes(b"glTF" + b"\x00" * 16)
            (anim_dir / "clap.vrma").write_bytes(b"glTF" + b"\x00" * 16)
            cfg = Config(workspace_root=tmp_path, feature_worlds_3d=False, voice_provider="none")
            spy = _SpyOllama([
                "It's 9:05 AM right now.",
                "Nailed that landing!",
                "Check `src/app.py:42` for the fix.",
            ])
            bridge = UIBridge(cfg, client=spy)
            mem = MemoryStore(cfg.memory_db_path)
            try:
                mem.add_memory("preferences", "Leo likes espresso")
            finally:
                mem.close()

            evs1: list[tuple[str, dict]] = []
            evs2: list[tuple[str, dict]] = []
            evs3: list[tuple[str, dict]] = []

            t1_note = "Current exact local date and time: Monday, January 1, 2027, 9:05 AM"
            t3_note = "Current exact local date and time: Monday, January 1, 2027, 9:47 AM"

            with patch("assistant.ui.chat_pipeline.format_local_datetime_note", side_effect=[t1_note, t3_note]):
                bridge.run_chat("what time is it?", "off", lambda e, d: evs1.append((e, d)))
                bridge.run_chat("do a backflip", "off", lambda e, d: evs2.append((e, d)))
                with patch.object(
                    bridge, "_kb_hits",
                    return_value=("[Project Knowledge]\nsrc/app.py:42: fix()\n\n", ["src/app.py:42: fix()"]),
                ):
                    bridge.run_chat("what time is the bug fix?", "off", lambda e, d: evs3.append((e, d)))

            m1, m2, m3 = spy.calls[0], spy.calls[1], spy.calls[2]

            # (a) msgs[0] is 100% byte-for-byte identical across all 3 turns.
            self.assertEqual(m1[0]["role"], "system")
            self.assertEqual(m1[0]["content"], m2[0]["content"])
            self.assertEqual(m2[0]["content"], m3[0]["content"])

            # (b) Stable prefix msgs[:-2] strictly grows append-only (exact match!).
            self.assertEqual(m1[:-2], m2[:len(m1[:-2])])
            self.assertEqual(m2[:-2], m3[:len(m2[:-2])])
            self.assertGreater(len(m2[:-2]), len(m1[:-2]))
            self.assertGreater(len(m3[:-2]), len(m2[:-2]))

            # (c) Volatile context delivered on current turn tail, NEVER leaked into SQLite or UI.
            self.assertIn("9:05 AM", m1[-2]["content"])
            self.assertIn("backflip", m2[-2]["content"].lower())
            self.assertIn("[Project Knowledge]", m3[-1]["content"])
            self.assertIn("9:47 AM", m3[-2]["content"])

            mem = MemoryStore(cfg.memory_db_path)
            try:
                stored = mem.recent_chat_messages(session_id=bridge._current_session_id(), limit=20)
            finally:
                mem.close()
            stored_users = [r["content"] for r in stored if r["role"] == "user"]
            self.assertEqual(stored_users, ["what time is it?", "do a backflip", "what time is the bug fix?"])
            for row in stored:
                self.assertNotIn("[Project Knowledge]", row["content"])
                self.assertNotIn("Current exact local date and time:", row["content"])
            done3 = next(d for e, d in evs3 if e == "done")
            self.assertEqual(done3["user_text"], "what time is the bug fix?")

    def test_chat_and_voice_share_identical_system_prefix_and_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            anim_dir = tmp_path / "data" / "entities" / "aria" / "animations"
            anim_dir.mkdir(parents=True, exist_ok=True)
            (anim_dir / "backflip.vrma").write_bytes(b"glTF" + b"\x00" * 16)
            wav_path = tmp_path / "utt.wav"
            wav_path.write_bytes(b"RIFF" + b"\x00" * 40)
            cfg = Config(workspace_root=tmp_path, feature_worlds_3d=False, voice_provider="none")
            spy = _SpyOllama(["Hey Leo.", "Nailed that landing!"])
            bridge = UIBridge(cfg, client=spy)
            bridge.thinking_fillers = False

            bridge.run_chat("hello aria", "off", lambda _e, _d: None)
            with (
                patch("assistant.voice.stt.transcribe_wav", return_value=("Backflip.", "en")),
                patch("assistant.voice.audio._stop_process", return_value=None),
                patch("assistant.voice.audio.stop_active_playback", return_value=None),
                patch(
                    "assistant.voice.providers.edge_provider.stream_edge_chunks_to_pwcat",
                    side_effect=lambda *_a, on_audio_start=None, **_k: (
                        on_audio_start({"duration_ms": 80, "cues": []}) if on_audio_start else None,
                        (5.0, []),
                    )[1],
                ),
            ):
                stream_voice_stop(
                    bridge, None, wav_path, "en", lambda _e, _d: None,
                    route_fn=lambda *_a, **_kw: {
                        "speak_mode": "speak_reply", "say_text": "", "camera": "keep",
                        "move_place": "", "move_anchor": "", "clean_prompt": "Backflip.",
                    },
                )

            chat_msgs, voice_msgs = spy.calls[0], spy.calls[1]
            # Exact byte-for-byte shared msgs[0] between typed chat and mic voice!
            self.assertEqual(chat_msgs[0]["content"], voice_msgs[0]["content"])
            # Voice hint moved cleanly to volatile tail msgs[-2], NOT msgs[0].
            self.assertNotIn(_VOICE_REPLY_HINT, voice_msgs[0]["content"])
            self.assertIn(_VOICE_REPLY_HINT, voice_msgs[-2]["content"])
            # Pure append-only prefix preserved across chat -> voice transition.
            self.assertEqual(chat_msgs[:-2], voice_msgs[:len(chat_msgs[:-2])])

    def test_block_aligned_eviction_and_append_only_history(self) -> None:
        base_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(24)]
        # Adding pairs up to 24 keeps prefix 100% identical.
        h20 = build_stable_prompt_history(base_msgs[:20])
        h22 = build_stable_prompt_history(base_msgs[:22])
        self.assertEqual(h20, h22[:20])

        # Past max_messages (24), eviction holds steady across a full evict_chunk (8 messages).
        long_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(32)]
        s26 = build_stable_prompt_history(long_msgs[:26], max_messages=HISTORY_PROMPT_MAX_MESSAGES, evict_chunk=HISTORY_EVICT_CHUNK)
        s28 = build_stable_prompt_history(long_msgs[:28], max_messages=HISTORY_PROMPT_MAX_MESSAGES, evict_chunk=HISTORY_EVICT_CHUNK)
        s30 = build_stable_prompt_history(long_msgs[:30], max_messages=HISTORY_PROMPT_MAX_MESSAGES, evict_chunk=HISTORY_EVICT_CHUNK)
        self.assertEqual(s26[0]["content"], "m8")
        self.assertEqual(s28[0]["content"], "m8")
        self.assertEqual(s30[0]["content"], "m8")
        self.assertEqual(s26, s28[:len(s26)])
        self.assertEqual(s28, s30[:len(s28)])

        # Guardrails
        self.assertLessEqual(len((SRC_DIR / "assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 450)
        self.assertLessEqual(len((SRC_DIR / "assistant/ui/static/vrm_motion.js").read_text(encoding="utf-8").splitlines()), 220)
        self.assertLessEqual(len(build_system_prompt().split()), 220)


if __name__ == "__main__":
    unittest.main()
