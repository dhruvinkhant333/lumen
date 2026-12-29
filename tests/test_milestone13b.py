"""Offline unit tests for Milestone 13B (thinking guard, intent routing, Kokoro spacing, vibe temp, history dedup)."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.cli import build_system_prompt, should_think  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.models.ollama_client import OllamaClient, OllamaResult  # noqa: E402
from assistant.ui.envelope import (  # noqa: E402
    extract_inline_expression,
    join_stream_chunk,
    strip_all_expression_tags,
    strip_expression_tags_stream,
)
from assistant.ui.intent_router import route_turn_intent  # noqa: E402
from assistant.ui.server import (  # noqa: E402
    UIBridge,
    _dedup_history_for_prompt,
    _stream_buffered_impl,
    _vibe_temperature,
)
from assistant.voice.providers.kokoro_provider import (  # noqa: E402
    KokoroSentenceStreamer,
    SentenceChunker,
    sanitize_tts_text,
    split_kokoro_sentences,
    strip_invisible_chars,
)


class _NeverRouter:
    def chat(self, *_a, **_kw):
        raise AssertionError("LLM router must NOT be called for fast-path or non-cue prompts")


class _CaptureClient:
    """Minimal stream client accepting temperature & repeat_penalty & num_predict."""

    def __init__(self, chunks: list[str], *, ok: bool = True) -> None:
        self.chunks = chunks
        self.ok = ok
        self.calls: list[dict] = []

    def chat(self, *_a, **_kw):
        raise AssertionError("LLM router must NOT be called")

    def chat_stream(
        self,
        msgs,
        think: bool = False,
        on_token=None,
        on_thinking=None,
        repeat_penalty=None,
        num_predict=None,
        temperature=None,
    ):
        self.calls.append({
            "msgs": msgs,
            "think": think,
            "repeat_penalty": repeat_penalty,
            "num_predict": num_predict,
            "temperature": temperature,
        })
        for ch in self.chunks:
            if on_token is not None:
                on_token(ch)
        return OllamaResult(ok=self.ok, content="".join(self.chunks))


class _MinimalMockClient:
    """Mock client without temperature/repeat_penalty/num_predict kwargs."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.calls: list[dict] = []

    def chat_stream(self, msgs, think: bool = False, on_token=None, on_thinking=None):
        self.calls.append({"msgs": msgs, "think": think})
        for ch in self.chunks:
            if on_token is not None:
                on_token(ch)
        return OllamaResult(ok=True, content="".join(self.chunks))


class Milestone13BTests(unittest.TestCase):
    def test_pasted_long_text_speak_that_no_think_and_say_exact(self) -> None:
        long_text = (
            "The evening breeze drifted past the quiet rooftop garden while warm amber lights flickered "
            "along the railing and the city hummed softly below. "
            "We stayed outside for another ten minutes just enjoying the calm silence."
        )
        self.assertGreater(len(long_text), 160)
        prompt = f"{long_text}\n\nspeak that"

        self.assertFalse(should_think(long_text, "auto"))
        self.assertFalse(should_think("speak that", "auto"))
        self.assertFalse(should_think("read it aloud", "auto"))

        intent = route_turn_intent(_NeverRouter(), prompt, [], [], worlds_3d=False)
        self.assertFalse(intent["router_used"])
        self.assertEqual(intent["speak_mode"], "say_exact")
        self.assertEqual(intent["say_text"], long_text)
        self.assertEqual(intent["clean_prompt"], "")

        events: list[tuple[str, dict]] = []
        spy = _CaptureClient(["SHOULD NOT BE CALLED"])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False, voice_provider="kokoro")
            bridge = UIBridge(cfg, client=spy)
            with patch.object(bridge, "_speak_reply_sse") as mock_speak:
                bridge.run_chat(prompt, "on", lambda ev, data: events.append((ev, data)))
            self.assertEqual(spy.calls, [])
            tok_texts = [d["text"] for ev, d in events if ev == "token"]
            self.assertEqual("".join(tok_texts), long_text)
            mock_speak.assert_called_once()
            self.assertEqual(mock_speak.call_args.args[0], long_text)

    def test_repeat_last_fast_path_and_empty_session_fallback(self) -> None:
        for phrase in ("again", "speak it", "one more time"):
            intent = route_turn_intent(_NeverRouter(), phrase, [], [], worlds_3d=False)
            self.assertFalse(intent["router_used"], phrase)
            self.assertEqual(intent["speak_mode"], "repeat_last", phrase)

        # Empty session -> falls back to normal chat (no fake replay, think=False)
        spy = _CaptureClient(["Fresh reply because nothing existed yet."])
        events_empty: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=spy)
            bridge.run_chat("again", "on", lambda ev, data: events_empty.append((ev, data)))
            self.assertEqual(len(spy.calls), 1)
            self.assertFalse(spy.calls[0]["think"])
            joined = "".join(d["text"] for ev, d in events_empty if ev == "token")
            self.assertEqual(joined, "Fresh reply because nothing existed yet.")
            self.assertNotIn("Nothing to repeat yet", joined)

            # With prior substantive assistant reply -> replays verbatim without LLM call
            prior = "Here is the exact previous answer with enough length to qualify."
            mem = MemoryStore(cfg.memory_db_path)
            try:
                mem.add_chat_message(bridge.session_id, "user", "hi", entity_id="aria")
                mem.add_chat_message(bridge.session_id, "assistant", prior, entity_id="aria")
            finally:
                mem.close()

            events_rep: list[tuple[str, dict]] = []
            with patch.object(bridge, "_speak_reply_sse") as mock_speak:
                bridge.run_chat("speak it", "on", lambda ev, data: events_rep.append((ev, data)))
            self.assertEqual(len(spy.calls), 1)  # no new LLM call
            replay_ev = [d for ev, d in events_rep if ev == "token"]
            self.assertEqual(len(replay_ev), 1)
            self.assertTrue(replay_ev[0].get("replay"))
            self.assertEqual(replay_ev[0]["text"], prior)
            mock_speak.assert_called_once()

    def test_speak_reply_fast_path_and_modifier_only_no_moved_over(self) -> None:
        cases = [
            ("tell me a short joke by speaking", "tell me a short joke"),
            ("explain decorators out loud", "explain decorators"),
            ("answer aloud", "answer aloud"),
            ("explain lists with voice", "explain lists"),
        ]
        for raw, expected_clean in cases:
            intent = route_turn_intent(_NeverRouter(), raw, [], [], worlds_3d=False)
            self.assertFalse(intent["router_used"], raw)
            self.assertEqual(intent["speak_mode"], "speak_reply", raw)
            self.assertEqual(intent["clean_prompt"], expected_clean, raw)

        # Even if router returned speak_reply with empty clean_prompt, never emit "Moved over."
        fake_intent = {
            "speak_mode": "speak_reply", "say_text": "", "camera": "keep",
            "move_place": "", "move_anchor": "", "clean_prompt": "", "router_used": True,
        }
        spy = _CaptureClient(["Speaking up right now."])
        events: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=spy)
            with (
                patch("assistant.ui.server.route_turn_intent", return_value=fake_intent),
                patch.object(bridge, "_speak_reply_sse"),
            ):
                bridge.run_chat("speak up", "off", lambda ev, data: events.append((ev, data)))
            self.assertEqual(len(spy.calls), 1)
            done = [d for ev, d in events if ev == "done"][-1]
            self.assertEqual(done["reply"], "Speaking up right now.")
            self.assertNotEqual(done["reply"], "Moved over.")

    def test_word_boundary_non_triggers_zero_llm_router_calls(self) -> None:
        for word in ("already", "thread", "cloud", "essay", "symbol", "bold"):
            got = route_turn_intent(_NeverRouter(), word, [], [], worlds_3d=False)
            self.assertFalse(got["router_used"], word)
            self.assertEqual(got["speak_mode"], "none", word)
            self.assertEqual(got["clean_prompt"], word, word)

    def test_kokoro_stream_spacing_and_tag_stripping(self) -> None:
        self.assertEqual(strip_expression_tags_stream("  [happy] "), " ")
        self.assertEqual(strip_expression_tags_stream("hello\n"), "hello\n")
        self.assertEqual(strip_expression_tags_stream(" world "), " world ")
        self.assertEqual(join_stream_chunk("waved", "happily"), "waved happily")
        self.assertEqual(join_stream_chunk("still ", "wide"), "still wide")
        self.assertEqual(join_stream_chunk("and", "bright"), "and bright")
        self.assertEqual(join_stream_chunk("don", "'t"), "don't")

        # Streaming buffered impl across inline, stacked, and partial tags
        toks1: list[str] = []
        _stream_buffered_impl(
            _CaptureClient(["waved", "[happy]", "happily"]),
            [], False, lambda ev, d: toks1.append(d["text"]) if ev == "token" else None,
        )
        self.assertEqual("".join(toks1), "waved happily")

        toks2: list[str] = []
        _stream_buffered_impl(
            _CaptureClient(["still ", "[wink]", " wide"]),
            [], False, lambda ev, d: toks2.append(d["text"]) if ev == "token" else None,
        )
        self.assertEqual("".join(toks2), "still wide")

        toks3: list[str] = []
        _stream_buffered_impl(
            _CaptureClient(["and [", "soft_smile]", "bright"]),
            [], False, lambda ev, d: toks3.append(d["text"]) if ev == "token" else None,
        )
        self.assertEqual("".join(toks3), "and bright")

        toks4: list[str] = []
        _stream_buffered_impl(
            _CaptureClient(["don", "'t ", "stop"]),
            [], False, lambda ev, d: toks4.append(d["text"]) if ev == "token" else None,
        )
        self.assertEqual("".join(toks4), "don't stop")

        # KokoroSentenceStreamer.emitted_text joins segment boundaries cleanly
        class _FakeProc:
            def __init__(self, *_a, **_kw) -> None:
                import io
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()
            def poll(self):
                return 0
            def wait(self, timeout=None):
                return 0
            def terminate(self):
                pass

        with (
            patch("assistant.voice.providers.kokoro_provider.shutil.which", return_value="/usr/bin/pw-cat"),
            patch("assistant.voice.providers.kokoro_provider.subprocess.Popen", _FakeProc),
        ):
            ks = KokoroSentenceStreamer(
                Config(),
                synth_fn=lambda sent, _cfg, **_kw: (b"\x00\x00" * 16, 100, []),
            )
            ks.feed_sentence("waved")
            ks.feed_sentence("happily.")
            ks.feed_sentence("still wide")
            ks.feed_sentence("and bright")
            ks.finish()
            ks.wait(timeout_s=5.0)
            self.assertEqual(ks.emitted_text, "waved happily. still wide and bright")

    def test_vibe_temperature_ollama_payload_and_signature_gating(self) -> None:
        self.assertEqual(_vibe_temperature("playful_tease"), 0.58)
        self.assertEqual(_vibe_temperature("curious_engaged"), 0.58)
        self.assertEqual(_vibe_temperature("warm_care"), 0.45)
        self.assertEqual(_vibe_temperature("focused_sharp"), 0.30)
        self.assertEqual(_vibe_temperature("playful_tease", has_tools=True), 0.30)

        cli = OllamaClient()
        p_def = cli._build_payload([{"role": "user", "content": "hi"}], "qwen3.5:4b", stream=True, think=False)
        self.assertEqual(p_def["options"]["repeat_penalty"], 1.14)
        p_optout = cli._build_payload([{"role": "user", "content": "hi"}], "qwen3.5:4b", stream=True, think=False, repeat_penalty=0)
        self.assertNotIn("repeat_penalty", p_optout["options"])
        p_temp = cli._build_payload([{"role": "user", "content": "hi"}], "qwen3.5:4b", stream=True, think=False, temperature=0.58)
        self.assertEqual(p_temp["options"]["temperature"], 0.58)

        captured_payloads: list[dict] = []
        with patch.object(cli, "_execute", side_effect=lambda payload, model, _fn: (captured_payloads.append(payload), OllamaResult(ok=True, content="ok", model=model))[1]):
            cli.chat_stream([{"role": "user", "content": "hi"}], think=False, temperature=0.45, repeat_penalty=1.14)
        self.assertEqual(captured_payloads[0]["options"]["temperature"], 0.45)
        self.assertEqual(captured_payloads[0]["options"]["repeat_penalty"], 1.14)

        # Signature gating: minimal mock client works without temperature/repeat_penalty/num_predict
        min_cli = _MinimalMockClient(["Hello!"])
        res_min, _st = _stream_buffered_impl(min_cli, [], False, lambda _e, _d: None, repeat_penalty=1.14, num_predict=100, temperature=0.58)
        self.assertTrue(res_min.ok)
        self.assertEqual(len(min_cli.calls), 1)

        # Full mock client receives temperature & repeat_penalty
        full_cli = _CaptureClient(["Hello!"])
        _stream_buffered_impl(full_cli, [], False, lambda _e, _d: None, repeat_penalty=1.14, num_predict=100, temperature=0.58)
        self.assertEqual(full_cli.calls[0]["repeat_penalty"], 1.14)
        self.assertEqual(full_cli.calls[0]["temperature"], 0.58)
        self.assertEqual(full_cli.calls[0]["num_predict"], 100)

    def test_dedup_history_for_prompt_and_sqlite_preserved(self) -> None:
        raw_hist = [
            {"role": "user", "content": "wink"},
            {"role": "assistant", "content": "Winking right now."},
            {"role": "user", "content": "pout"},
            {"role": "assistant", "content": "Pouting for you."},
            {"role": "user", "content": "smile"},
            {"role": "assistant", "content": "Big smile!"},
            {"role": "user", "content": "tell me something nice"},
            {"role": "assistant", "content": "You have great focus today. Ready to chat whenever we want again."},
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "Glad to hear that. Ready to chat whenever we want again."},
            {"role": "user", "content": "cool"},
            {"role": "assistant", "content": "Glad to hear that. Ready to chat whenever we want again."},
        ]
        snapshot = copy.deepcopy(raw_hist)
        deduped = _dedup_history_for_prompt(raw_hist)
        self.assertEqual(raw_hist, snapshot)  # input NOT mutated

        asst_texts = [m["content"] for m in deduped if m["role"] == "assistant"]
        closer = "Ready to chat whenever we want again."
        self.assertEqual(sum(t.count(closer) for t in asst_texts), 1)
        self.assertEqual(asst_texts.count("Glad to hear that."), 1)
        # Only the first 1-2 word expression-demo turn kept
        user_texts = [m["content"] for m in deduped if m["role"] == "user"]
        self.assertIn("wink", user_texts)
        self.assertNotIn("pout", user_texts)
        self.assertNotIn("smile", user_texts)

        # Verify SQLite keeps full history untouched while LLM prompt receives deduped history
        spy = _CaptureClient(["Got it, keeping things fresh."])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=spy)
            mem = MemoryStore(cfg.memory_db_path)
            try:
                for m in raw_hist:
                    mem.add_chat_message(bridge.session_id, m["role"], m["content"], entity_id="aria")
            finally:
                mem.close()
            bridge.run_chat("hey what's up", "off", lambda _e, _d: None)
            sent_msgs = spy.calls[0]["msgs"]
            sent_asst = [m["content"] for m in sent_msgs if m["role"] == "assistant"]
            self.assertEqual(sum(t.count(closer) for t in sent_asst), 1)
            self.assertEqual(spy.calls[0]["repeat_penalty"], 1.14)
            self.assertEqual(spy.calls[0]["temperature"], 0.58)

            mem2 = MemoryStore(cfg.memory_db_path)
            try:
                stored = mem2.recent_chat_messages(session_id=bridge.session_id, limit=30)
                stored_asst = [m["content"] for m in stored if m["role"] == "assistant"]
                self.assertEqual(sum(t.count(closer) for t in stored_asst), 3)
            finally:
                mem2.close()

    def test_pipe_expression_tags_extracted_and_stripped(self) -> None:
        sys_prompt = build_system_prompt()
        self.assertIn("never combine with |", sys_prompt)
        self.assertNotIn("[soft_smile|happy|", sys_prompt)
        self.assertIn("[soft_smile], [happy]", sys_prompt)

        for raw, exp_expr, exp_txt in (
            ("[soft_smile|happy] Hey Leo!", "soft_smile", "Hey Leo!"),
            ("[soft_smile|warm_care] I'm right here.", "soft_smile", "I'm right here."),
            ("Hi [soft_smile|happy] there!", "soft_smile", "Hi there!"),
        ):
            got_expr, got_txt = extract_inline_expression(raw)
            self.assertEqual(got_expr, exp_expr)
            self.assertEqual(got_txt, exp_txt)
            self.assertNotIn("|", strip_all_expression_tags(raw))
            self.assertNotIn("[", strip_expression_tags_stream(raw))

        # Streamed split across a pipe-joined tag emits clean text & first canonical expression
        cli = _CaptureClient(["[soft_smile", "|warm_care] ", "Hey Leo! ", "[happy", "|wink] Nice."])
        toks: list[str] = []
        exprs: list[str] = []
        inline_exprs: list[str] = []
        _stream_buffered_impl(
            cli,
            [],
            False,
            lambda ev, data: toks.append(data["text"]) if ev == "token" else None,
            on_expr=exprs.append,
            on_inline_expr=inline_exprs.append,
        )
        full = "".join(toks)
        self.assertEqual(exprs, ["soft_smile"])
        self.assertEqual(inline_exprs, ["happy"])
        self.assertNotIn("[", full)
        self.assertNotIn("|", full)
        self.assertEqual(" ".join(full.split()), "Hey Leo! Nice.")

    def test_say_exact_no_context_poison_and_expr_demo_caps(self) -> None:
        spy = _CaptureClient(["Giving you a quick smile."])
        pasted = "UNIQUE_READBACK_BLOB_9942 about lunar geology and basalt craters."
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=spy)
            with patch.object(bridge, "_speak_reply_sse"):
                bridge.run_chat(f'say "{pasted}"', "off", lambda _e, _d: None)
                bridge.run_chat("hey how's it going", "off", lambda _e, _d: None)
                bridge.run_chat("smile", "off", lambda _e, _d: None)
            # First LLM call is the casual turn; pasted say_exact must NOT appear in prompt
            casual_msgs = " ".join(m["content"] for m in spy.calls[0]["msgs"])
            self.assertNotIn("UNIQUE_READBACK_BLOB_9942", casual_msgs)
            # Second LLM call is the short expression-demo turn ("smile")
            self.assertEqual(spy.calls[1]["num_predict"], 56)
            self.assertEqual(spy.calls[1]["temperature"], 0.48)
            self.assertEqual(spy.calls[1]["repeat_penalty"], 1.14)
            # SQLite also excludes say_exact readback turns
            mem = MemoryStore(cfg.memory_db_path)
            try:
                stored = " ".join(m["content"] for m in mem.recent_chat_messages(session_id=bridge.session_id, limit=20))
                self.assertNotIn("UNIQUE_READBACK_BLOB_9942", stored)
            finally:
                mem.close()

        # Repeated trailing closer within the last 4 assistant turns is stripped
        q_closer = "Ready for another quick check or just chilling?"
        hist_q = [
            {"role": "user", "content": "status"},
            {"role": "assistant", "content": f"All smooth here. {q_closer}"},
            {"role": "user", "content": "nice"},
            {"role": "assistant", "content": f"Still calm. {q_closer}"},
        ]
        dedup_q = _dedup_history_for_prompt(hist_q)
        asst_q = [m["content"] for m in dedup_q if m["role"] == "assistant"]
        self.assertEqual(sum(t.count(q_closer) for t in asst_q), 1)

    def test_kokoro_strips_invisible_unicode_and_skips_unspeakable(self) -> None:
        raw = "\ufeffHello\u2060 world!\u200b \u2060... \u200c\u200d\u00ad --- \ufeff\u2060"
        self.assertEqual(strip_invisible_chars(raw), "Hello world! ...  --- ")
        self.assertEqual(sanitize_tts_text("\u2060\u200b\ufeff..."), ".")
        self.assertEqual(split_kokoro_sentences(raw), ["Hello world!"])
        self.assertEqual(split_kokoro_sentences("\u2060\u200b\ufeff!?."), [])

        sc = SentenceChunker()
        emitted = sc.feed("\u2060...\u200b ") + sc.feed("\ufeffHey\u2060 there! ") + sc.flush()
        self.assertEqual(emitted, ["Hey there!"])

        seen: list[str] = []
        with patch("shutil.which", return_value="/bin/true"), patch(
            "subprocess.Popen", return_value=unittest.mock.MagicMock(stdin=unittest.mock.MagicMock(), wait=lambda **_kw: 0, poll=lambda: 0)
        ):
            ks = KokoroSentenceStreamer(
                Config(),
                synth_fn=lambda sent, _cfg, **_kw: (seen.append(sent), (b"\x00\x00" * 16, 100, []))[1],
            )
            ks.feed_sentence("\u2060")
            ks.feed_sentence("\u200b\ufeff...")
            ks.feed_sentence("\ufeffHi\u2060 friend.")
            ks.finish()
            ks.wait(timeout_s=5.0)
        self.assertEqual(seen, ["Hi friend."])

    def test_dedup_history_drops_near_verbatim_and_expr_nudge(self) -> None:
        hist = [
            {"role": "user", "content": "tell me about my face"},
            {"role": "assistant", "content": "Giving you a warm soft smile right now."},
            {"role": "user", "content": "again please"},
            {"role": "assistant", "content": "Giving you a big soft smile right now."},
            {"role": "user", "content": "what about coding"},
            {"role": "assistant", "content": "Sure, Python decorators wrap functions cleanly."},
        ]
        deduped = _dedup_history_for_prompt(hist)
        asst = [m["content"] for m in deduped if m["role"] == "assistant"]
        users = [m["content"] for m in deduped if m["role"] == "user"]
        self.assertEqual(len(asst), 2)
        self.assertIn("Giving you a warm soft smile right now.", asst)
        self.assertIn("Sure, Python decorators wrap functions cleanly.", asst)
        self.assertNotIn("again please", users)

        # Transient expression-demo nudge instructs fresh wording
        spy = _CaptureClient(["Flashing a quick wink!"])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=spy)
            with patch.object(bridge, "_speak_reply_sse"):
                bridge.run_chat("wink", "off", lambda _e, _d: None)
            sys_nudge = spy.calls[0]["msgs"][-2]["content"]
            self.assertIn("without reusing wording from your previous reply", sys_nudge)


if __name__ == "__main__":
    unittest.main()
