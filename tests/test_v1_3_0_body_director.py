"""Deterministic tests for v1.3.0 Slice 1: BodyDirector, stage-direction hygiene, and audio-clocked sync."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STATIC_DIR = SRC_DIR / "assistant" / "ui" / "static"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.ui.body_director import (  # noqa: E402
    BIG_GESTURES,
    CONVERSATION_SAFE_GESTURES,
    EXCLUDED_AUTONOMOUS_GESTURES,
    BodyDirector,
)
from assistant.ui.chat_routing import (  # noqa: E402
    NO_STAGE_DIRECTION_RULE,
    _dedup_history_for_prompt,
    guard_explicit_gesture_refusal,
    strip_stage_directions,
    strip_trailing_filler_question,
    strip_trailing_question_if_forbidden,
)
from assistant.voice.stt import DEFAULT_STT_PROMPT  # noqa: E402
from assistant.ui.chat_streaming import _stream_buffered_impl  # noqa: E402
from assistant.ui.envelope import match_gesture_stem  # noqa: E402

ALL_CLIPS = [
    {"stem": name, "canonical": name, "disabled": False}
    for name in (
        "idle", "happy_idle", "wave", "wave_both", "clap", "nod", "shake", "think",
        "laugh", "shrug", "bow", "salute", "surprised", "bashful", "facepalm",
        "happy", "dance", "hip_hop", "wave_dance", "samba", "uprock", "breakdance",
        "backflip", "run_flip", "catwalk", "arms_crossed", "weight_shift", "walk",
    )
]


class _FakeEntities:
    def __init__(
        self,
        clips: list[dict[str, object]] | None = None,
        disabled_animations: list[str] | None = None,
        disabled_expressions: list[str] | None = None,
    ) -> None:
        self._clips = list(clips if clips is not None else ALL_CLIPS)
        self._dis_anim = list(disabled_animations or [])
        self._dis_expr = list(disabled_expressions or [])

    def list_animation_clips(self, _entity_id: str) -> list[dict[str, object]]:
        return [
            {
                **c,
                "disabled": bool(c.get("disabled")) or str(c.get("stem")) in self._dis_anim or str(c.get("canonical")) in self._dis_anim,
            }
            for c in self._clips
        ]

    def media_prefs(self, _entity_id: str) -> dict[str, list[str]]:
        return {
            "disabled_animations": list(self._dis_anim),
            "disabled_expressions": list(self._dis_expr),
        }


class _ChunkClient:
    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    def chat_stream(self, _msgs, think=False, on_token=None, on_thinking=None, **_kw):
        for ch in self._chunks:
            if on_token is not None:
                on_token(ch)
        return SimpleNamespace(ok=True, content="".join(self._chunks), tool_calls=[])


class StageDirectionAndQuestionCleanupTests(unittest.TestCase):
    def test_strip_stage_directions_handles_common_leaks_and_preserves_code(self) -> None:
        self.assertEqual(strip_stage_directions("Claps along happily. Nice work!"), "Nice work!")
        self.assertEqual(strip_stage_directions("Winks playfully."), "")
        self.assertEqual(strip_stage_directions("*smiles* Hey Leo!"), "Hey Leo!")
        self.assertEqual(strip_stage_directions("*(smiles)* Hey there!"), "Hey there!")
        self.assertEqual(strip_stage_directions("Nice work! *claps happily*"), "Nice work!")
        self.assertEqual(strip_stage_directions("(waves) Good to see you."), "Good to see you.")
        self.assertEqual(strip_stage_directions("Waves warmly at you. Glad you're back."), "Glad you're back.")
        self.assertEqual(strip_stage_directions("Smiles softly. Sounds good."), "Sounds good.")
        self.assertEqual(strip_stage_directions("Nods slowly. Makes sense."), "Makes sense.")
        self.assertEqual(strip_stage_directions("Shrugs lightly. Hard to say."), "Hard to say.")
        self.assertEqual(strip_stage_directions("Laughs playfully. Good one!"), "Good one!")
        # Normal prose and markdown emphasis remain intact.
        self.assertEqual(strip_stage_directions("Waves are tall at the beach."), "Waves are tall at the beach.")
        self.assertEqual(strip_stage_directions("Smiles are contagious."), "Smiles are contagious.")
        self.assertEqual(strip_stage_directions("This is *really* important."), "This is *really* important.")
        # Code blocks and inline code remain untouched verbatim.
        code_reply = "Try this:\n```python\n*smiles*\nClaps along happily.\n```\nAnd run `*waves*` safely."
        self.assertEqual(strip_stage_directions(code_reply), code_reply)
        # Trailing/inline bracketed stage prose stripped; arrays, links, and code preserved.
        leaked_cases = (
            ("Let's groove! [hip hop animation playing on screen: energetic bounce]", "Let's groove!"),
            ("Just chilling. [relaxed pose: subtle weight shift]", "Just chilling."),
            ("Gotcha! [playful_tease: slight smirk toward you]", "Gotcha!"),
            ("Aye aye! [playful salute: crisp hand raise]", "Aye aye!"),
            ("Okay then. [crossed arms: confident stance]", "Okay then."),
            ("Whoa! [eyes widen slightly in delight]", "Whoa!"),
            ("I'm right here. [warm_care: gentle expression]", "I'm right here."),
            ("Feeling the beat! [salsa rhythm plays on screen: hips swaying]", "Feeling the beat!"),
        )
        for raw, expected in leaked_cases:
            with self.subTest(raw=raw):
                self.assertEqual(strip_stage_directions(raw), expected)
        self.assertEqual(strip_stage_directions("Use items [1, 2, 3] and [0] here."), "Use items [1, 2, 3] and [0] here.")
        self.assertEqual(strip_stage_directions("[Project Knowledge] file.py:1"), "[Project Knowledge] file.py:1")
        self.assertEqual(strip_stage_directions("See [docs](https://example.com) for info."), "See [docs](https://example.com) for info.")
        # History sanitization strips older leaked bracket prose so model won't copy it.
        deduped = _dedup_history_for_prompt([
            {"role": "user", "content": "dance"},
            {"role": "assistant", "content": "Let's go! [hip hop animation playing on screen: energetic bounce]"},
        ])
        self.assertEqual(deduped[1]["content"], "Let's go!")

    def test_extra_gesture_aliases_and_stt_prompt(self) -> None:
        self.assertEqual(match_gesture_stem("Cross the arms"), "arms_crossed")
        self.assertEqual(match_gesture_stem("Can you cross your arms?"), "arms_crossed")
        self.assertEqual(match_gesture_stem("Clap for me."), "clap")
        self.assertEqual(match_gesture_stem("Perform a hip-hop dance"), "hip_hop")
        self.assertEqual(match_gesture_stem("Samba, Sambaa,"), "samba")
        self.assertEqual(match_gesture_stem("Wave both hands"), "wave_both")
        self.assertEqual(match_gesture_stem("Do a bow"), "bow")
        for kw in ("wave", "clap", "bow", "walk", "backflip", "salute", "samba", "hip-hop", "catwalk", "shrug", "cross arms", "smile", "wink", "tests"):
            self.assertIn(kw, DEFAULT_STT_PROMPT.lower())

    def test_stream_buffered_strips_leading_stage_direction(self) -> None:
        emitted: list[str] = []
        cli = _ChunkClient(["Claps ", "along ", "happily. ", "Nice ", "work!"])
        _stream_buffered_impl(cli, [{"role": "user", "content": "passed"}], False, lambda ev, d: emitted.append(d["text"]) if ev == "token" else None)
        self.assertEqual("".join(emitted).strip(), "Nice work!")

    def test_multi_sentence_trailing_filler_question_stripping(self) -> None:
        self.assertEqual(
            strip_trailing_filler_question("Hey Leo! Good to see you. What's your plan for the day, Leo?", "hi"),
            "Hey Leo! Good to see you.",
        )
        self.assertEqual(
            strip_trailing_filler_question("Nice! What's up?", "just chilling"),
            "Nice!",
        )
        self.assertEqual(
            strip_trailing_filler_question("Nice flip! Did you want to see my next trick?", "do a backflip"),
            "Nice flip!",
        )
        self.assertEqual(
            strip_trailing_filler_question("Awesome work! What's next on your list?", "finally fixed that nasty bug today"),
            "Awesome work!",
        )
        self.assertEqual(
            strip_trailing_filler_question("Solid progress. What's your move next?", "shipped it"),
            "Solid progress.",
        )
        self.assertEqual(
            strip_trailing_filler_question(
                "Glad it's solved. Did you manage to figure out what caused the bug?",
                "finally fixed that nasty bug today",
            ),
            "Glad it's solved.",
        )
        self.assertEqual(
            strip_trailing_filler_question(
                "OS is lighter to start with. Have you already reviewed deadlocks?",
                "Not sure whether to revise OS or DBMS tonight",
            ),
            "OS is lighter to start with. Have you already reviewed deadlocks?",
        )
        self.assertEqual(
            strip_trailing_filler_question(
                "Backflips are tricky from here! Wanna try one on your feet instead so we can cheer for you?",
                "Backflip.",
            ),
            "Backflips are tricky from here!",
        )
        self.assertEqual(
            strip_trailing_filler_question(
                "I can show you. Want to try it together or just watch from here?",
                "Salute.",
            ),
            "I can show you.",
        )
        self.assertEqual(
            strip_trailing_filler_question("Sure! Which file should I open?", "open notes"),
            "Sure! Which file should I open?",
        )
        self.assertEqual(
            strip_trailing_filler_question("Good idea. Should we split it into two modules?", "what options do I have?"),
            "Good idea. Should we split it into two modules?",
        )
        self.assertEqual(
            strip_trailing_filler_question("Got it. Want me to proceed?", "delete temp", pending_confirm=True),
            "Got it. Want me to proceed?",
        )
        # Preserve existing contract for explicit-stop-only helper.
        self.assertEqual(
            strip_trailing_question_if_forbidden("Paris is the capital. Want to learn more?", "tell me about Paris"),
            "Paris is the capital. Want to learn more?",
        )

    def test_prompt_instructions_forbid_stage_directions(self) -> None:
        prompt = build_system_prompt()
        self.assertLessEqual(len(prompt.split()), 220)
        self.assertIn("3rd person or asterisks", prompt.lower())
        self.assertIn("never narrate", NO_STAGE_DIRECTION_RULE.lower())

    def test_explicit_gesture_refusal_guard_and_dangling_tail_protection(self) -> None:
        self.assertEqual(
            guard_explicit_gesture_refusal(
                "I can't physically do that, Leo. But I'm definitely ready to help you plan!",
                "backflip",
            ),
            "Nailed that landing!",
        )
        self.assertEqual(
            guard_explicit_gesture_refusal("I don't have a body to clap with.", "clap"),
            "Right there with you!",
        )
        # Non-gesture turns remain completely untouched.
        self.assertEqual(
            guard_explicit_gesture_refusal("I can't physically do that right now.", None),
            "I can't physically do that right now.",
        )
        # Non-refusal reply on gesture turn stays untouched.
        self.assertEqual(
            guard_explicit_gesture_refusal("Whoa, that was clean!", "backflip"),
            "Whoa, that was clean!",
        )
        # Never strip trailing question if previous clause ends with a dangling word like "and".
        self.assertEqual(
            strip_trailing_filler_question("I can help you plan and. What's next?", "hi"),
            "I can help you plan and. What's next?",
        )


class BodyDirectorTests(unittest.TestCase):
    def test_autonomous_mood_mapping_for_normal_conversation(self) -> None:
        ents = _FakeEntities()
        cases = (
            ("Hey Aria!", "Good to see you.", "wave"),
            ("I passed my exam!", "Congrats, awesome news!", "clap"),
            ("That joke was hilarious!", "Haha glad it cracked you up.", "laugh"),
            ("You're so sweet and cute!", "Aww stop, making me blush.", "bashful"),
            ("Should we rewrite it?", "Not sure, it depends.", "shrug"),
            ("Got it, makes sense.", "Sounds good.", "nod"),
            ("Can you wipe the DB?", "Sorry, I can't do that.", "shake"),
            ("Whoa, no way!", "Wait what, seriously?!", "surprised"),
            ("Thank you so much!", "Happy to help, take care!", "bow"),
        )
        for usr, rep, expected in cases:
            with self.subTest(expected=expected):
                d = BodyDirector()
                res = d.select(entity_id="aria", user_text=usr, reply_text=rep, entities=ents, explicit_gesture="")
                self.assertEqual(res.gesture, expected)
                self.assertFalse(res.explicit)
                self.assertIn(res.gesture, CONVERSATION_SAFE_GESTURES)

    def test_excluded_acrobatics_never_autonomous_but_allowed_explicit(self) -> None:
        self.assertTrue({"backflip", "run_flip", "breakdance", "uprock", "catwalk"}.issubset(EXCLUDED_AUTONOMOUS_GESTURES))
        self.assertFalse(EXCLUDED_AUTONOMOUS_GESTURES & CONVERSATION_SAFE_GESTURES)
        self.assertEqual(match_gesture_stem("do a backflip"), "backflip")
        self.assertEqual(match_gesture_stem("show me a run flip"), "run_flip")
        self.assertEqual(match_gesture_stem("do breakdance"), "breakdance")

        ents = _FakeEntities()
        d = BodyDirector()
        exp = d.select(entity_id="aria", user_text="do a backflip", entities=ents)
        self.assertEqual(exp.gesture, "backflip")
        self.assertTrue(exp.explicit)

        exp2 = d.select(entity_id="aria", user_text="run flip please", entities=ents)
        self.assertEqual(exp2.gesture, "run_flip")
        self.assertTrue(exp2.explicit)

    def test_disabled_animations_and_expressions_are_strictly_filtered(self) -> None:
        ents = _FakeEntities(disabled_animations=["clap", "backflip"], disabled_expressions=["super_happy", "shy"])
        d = BodyDirector()
        # Praise falls back from disabled clap -> happy, and super_happy -> happy.
        res = d.select(
            entity_id="aria", user_text="I nailed it!", reply_text="Awesome news!",
            expression="super_happy", entities=ents, explicit_gesture="",
        )
        self.assertEqual(res.gesture, "happy")
        self.assertNotEqual(res.expression, "super_happy")

        # Explicit disabled gesture is blocked.
        blocked = d.select(entity_id="aria", user_text="do a backflip", entities=ents)
        self.assertIsNone(blocked.gesture)
        self.assertFalse(blocked.explicit)

        # Disabled expression falls back cleanly.
        shy_res = d.select(
            entity_id="aria", user_text="You're so cute", reply_text="Blushing",
            expression="shy", entities=ents, explicit_gesture="",
        )
        self.assertNotEqual(shy_res.expression, "shy")

    def test_two_turn_big_gesture_cooldown_and_anti_repeat(self) -> None:
        ents = _FakeEntities()
        d = BodyDirector(cooldown_turns=2)
        # Turn 1: greeting -> wave (big)
        t1 = d.select(entity_id="aria", user_text="Hey!", reply_text="Hi there.", entities=ents, explicit_gesture="")
        self.assertEqual(t1.gesture, "wave")
        self.assertIn(t1.gesture, BIG_GESTURES)
        # Turn 2: cooldown active -> shrug suppressed, falls back to subtle nod
        t2 = d.select(entity_id="aria", user_text="Hmm?", reply_text="Not sure.", entities=ents, explicit_gesture="")
        self.assertTrue(t2.cooldown_active)
        self.assertEqual(t2.gesture, "nod")
        # Turn 3: still cooldown active & last_gesture == nod -> face only (no repeat)
        t3 = d.select(entity_id="aria", user_text="Thanks!", reply_text="Thank you too.", entities=ents, explicit_gesture="")
        self.assertTrue(t3.cooldown_active)
        self.assertIsNone(t3.gesture)
        # Turn 4: cooldown elapsed -> big gesture allowed again
        t4 = d.select(entity_id="aria", user_text="Whoa!", reply_text="No way, shocked!", entities=ents, explicit_gesture="")
        self.assertFalse(t4.cooldown_active)
        self.assertEqual(t4.gesture, "surprised")

        # Separate entity has independent turn counter.
        other = d.select(entity_id="paladin", user_text="Hey!", reply_text="Hello.", entities=ents, explicit_gesture="")
        self.assertEqual(other.gesture, "wave")

    def test_celebration_beats_greeting_when_both_present(self) -> None:
        ents = _FakeEntities()
        d = BodyDirector()
        res = d.select(
            entity_id="aria",
            user_text="Hey Aria, finally fixed that nasty bug today!",
            reply_text="Nice, that must feel great!",
            entities=ents,
            explicit_gesture="",
        )
        self.assertIn(res.gesture, {"clap", "happy"})
        self.assertNotEqual(res.gesture, "wave")

    def test_voice_pipeline_emits_explicit_gestures_and_strips_filler_question(self) -> None:
        import tempfile
        from unittest.mock import patch
        from assistant.config import Config
        from assistant.ui.server import UIBridge

        self.assertEqual(match_gesture_stem("Perform a backflip"), "backflip")
        self.assertEqual(match_gesture_stem("Backflip."), "backflip")
        self.assertEqual(match_gesture_stem("Do a salute"), "salute")
        self.assertEqual(match_gesture_stem("Salute."), "salute")
        self.assertEqual(match_gesture_stem("No, perform salute act."), "salute")

        for transcript, expected_gesture, llm_reply, expected_reply in (
            ("Do a backflip", "backflip", "Nice move! Did you want to see my next trick?", "Nice move!"),
            ("Perform a backflip", "backflip", "Nice move! Did you want to see my next trick?", "Nice move!"),
            ("Backflip.", "backflip", "Backflips are tricky from here! Wanna try one on your feet instead so we can cheer for you?", "Backflips are tricky from here!"),
            ("Salute", "salute", "Nice move! Did you want to see my next trick?", "Nice move!"),
            ("Salute.", "salute", "Right on it! Want to try it together or just watch from here?", "Right on it!"),
        ):
            with self.subTest(transcript=transcript), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                anim_dir = tmp_path / "data" / "entities" / "aria" / "animations"
                anim_dir.mkdir(parents=True, exist_ok=True)
                for stem in ("backflip", "salute", "wave", "clap", "nod", "happy"):
                    (anim_dir / f"{stem}.vrma").write_bytes(b"glTF" + b"\x00" * 16)
                wav_path = tmp_path / "utt.wav"
                wav_path.write_bytes(b"RIFF" + b"\x00" * 40)
                cfg = Config(workspace_root=tmp_path, feature_worlds_3d=False, voice_provider="none")
                events: list[tuple[str, dict]] = []
                cli = _ChunkClient([llm_reply])
                bridge = UIBridge(cfg, client=cli)
                bridge.thinking_fillers = False
                from assistant.ui.voice_pipeline import stream_voice_stop

                with (
                    patch("assistant.voice.stt.transcribe_wav", return_value=(transcript, "en")),
                    patch("assistant.voice.audio._stop_process", return_value=None),
                    patch("assistant.voice.audio.stop_active_playback", return_value=None),
                    patch(
                        "assistant.voice.providers.edge_provider.stream_edge_chunks_to_pwcat",
                        side_effect=lambda txt, _c, on_audio_start=None, **_k: (on_audio_start({"duration_ms": 100, "cues": []}) if on_audio_start else None, (5.0, []))[1],
                    ),
                ):
                    stream_voice_stop(
                        bridge, None, wav_path, "en",
                        lambda ev, d: events.append((ev, d)),
                        route_fn=lambda *_a, **_kw: {
                            "speak_mode": "speak_reply", "say_text": "", "camera": "keep",
                            "move_place": "", "move_anchor": "", "clean_prompt": transcript,
                        },
                    )
                g_evs = [d for ev, d in events if ev == "gesture"]
                self.assertTrue(
                    any(d.get("gesture") == expected_gesture and d.get("explicit") is True for d in g_evs),
                    f"Missing explicit {expected_gesture} in {g_evs}",
                )
                done = next(d for ev, d in events if ev == "done")
                self.assertEqual(done["reply"], expected_reply)


class AudioClockedSyncAndGuardrailsTests(unittest.TestCase):
    def test_js_audio_sync_queue_and_timeout_contract(self) -> None:
        script = r"""
globalThis.window = globalThis;
globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {}, createElement() { return { className: "", classList: { add() {}, remove() {}, contains() { return true; } }, style: {}, appendChild() {}, append() {}, dataset: {} }; } };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
const { AriaPresence } = await import("./src/assistant/ui/static/presence.js");

const calls = [];
AriaPresence._vrm = {
  setExpression(n, b, o) { calls.push(["expr", n, o?.react]); },
  playGesture(g) { calls.push(["gesture", g]); return true; },
  triggerReaction(ms) { calls.push(["react", ms]); },
  applySyncedBeat({ expression, gesture }) { calls.push(["beat", expression, gesture]); return Boolean(gesture); },
};

// 1) Armed: non-urgent expression + gesture wait for audio_start.
AriaPresence.armAudioSync(180);
const r1 = AriaPresence.queueOrApplyExpression("happy", null, { immediate: false });
const r2 = AriaPresence.queueOrApplyGesture("clap", { immediate: false });
if (r1 !== "queued" || r2 !== "queued") throw new Error("Expected queued");
if (calls.length !== 0) throw new Error("Expected zero immediate calls: " + JSON.stringify(calls));

// 2) Explicit command fires immediately even while audio sync is armed.
AriaPresence.queueOrApplyGesture("wave", { immediate: true });
if (calls.length !== 1 || calls[0][0] !== "gesture" || calls[0][1] !== "wave") {
  throw new Error("Explicit gesture should fire immediately: " + JSON.stringify(calls));
}

// 3) Flush on audio_start delivers queued beat atomically.
const flushed = AriaPresence.flushAudioSync({ reason: "audio_start" });
if (flushed !== 2 || calls[1][0] !== "beat" || calls[1][1] !== "happy" || calls[1][2] !== "clap") {
  throw new Error("Unexpected flush result: " + JSON.stringify({ flushed, calls }));
}

// 4) Safety timeout flushes queued beat when audio_start never arrives.
calls.length = 0;
AriaPresence.armAudioSync(150);
AriaPresence.queueOrApplyGesture("nod", { immediate: false });
await new Promise((res) => setTimeout(res, 230));
if (calls.length !== 1 || calls[0][0] !== "beat" || calls[0][2] !== "nod") {
  throw new Error("Fallback timeout did not flush: " + JSON.stringify(calls));
}

// 5) Cancel clears queued beats without firing.
calls.length = 0;
AriaPresence.armAudioSync(150);
AriaPresence.queueOrApplyGesture("shrug", { immediate: false });
AriaPresence.cancelAudioSync();
await new Promise((res) => setTimeout(res, 220));
if (calls.length !== 0) throw new Error("Cancelled beat should not fire: " + JSON.stringify(calls));
console.log("OK");
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"node failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)

    def test_guardrails_line_caps_zero_cdn_zero_innerhtml(self) -> None:
        server_lines = len((SRC_DIR / "assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        motion_lines = len((STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)
        self.assertLessEqual(motion_lines, 220)

        cdn_re = re.compile(r"https?://(?:cdn\.|unpkg\.com|cdnjs\.|fonts\.googleapis\.com|fonts\.gstatic\.com|esm\.sh)", re.IGNORECASE)
        bad_cdn: list[str] = []
        bad_inner: list[str] = []
        for p in STATIC_DIR.rglob("*"):
            if p.suffix.lower() not in {".js", ".css", ".html"}:
                continue
            txt = p.read_text(encoding="utf-8")
            if cdn_re.search(txt):
                bad_cdn.append(str(p.relative_to(REPO_ROOT)))
            if "innerHTML" in txt:
                bad_inner.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(bad_cdn, [])
        self.assertEqual(bad_inner, [])

        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("armAudioSync(900)", app_js)
        self.assertIn("flushAudioSync", app_js)
        self.assertIn("queueOrApplyGesture", app_js)
        self.assertIn("queueOrApplyExpression", app_js)
        self.assertIn("serverReply", app_js)
        self.assertIn("serverVReply", app_js)


if __name__ == "__main__":
    unittest.main()
