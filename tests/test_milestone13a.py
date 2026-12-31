"""Offline unit tests for Milestone 13A (14-mood compound expressions, aliases, sentiment fallback, JS guards)."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.entities.registry import EntityRegistry, extract_expression_tag  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.envelope import (  # noqa: E402
    EXPRESSION_ALIASES,
    SHOWCASE_EXPRESSIONS,
    detect_expression_showcase,
    detect_requested_expression,
    detect_unrigged_body_action,
    infer_sentiment_expression,
    resolve_expression,
    strip_expression_prefix,
    strip_expression_tags,
)
from assistant.ui.server import STATIC_DIR, UIBridge, infer_expression  # noqa: E402
from assistant.voice.providers.kokoro_provider import sanitize_tts_text  # noqa: E402

EXPECTED_RECIPES = (
    "soft_smile", "happy", "super_happy", "shy", "warm_care",
    "sad", "pout", "angry", "annoyed", "surprised", "confused",
    "thinking", "smug", "sleepy", "deadpan", "wink",
)


class Milestone13ATests(unittest.TestCase):
    def test_compound_recipes_aliases_and_zero_tag_leakage(self) -> None:
        expr_path = REPO_ROOT / "data" / "entities" / "aria" / "expressions.json"
        data = json.loads(expr_path.read_text(encoding="utf-8"))
        reg_exprs = EntityRegistry(REPO_ROOT / "data").load_expressions("aria")

        for name in EXPECTED_RECIPES:
            self.assertIn(name, data, f"Missing recipe {name} in expressions.json")
            self.assertIn(name, reg_exprs, f"Missing recipe {name} in EntityRegistry")
            self.assertIsInstance(data[name].get("blend"), dict)
            self.assertIn("head", data[name])
            self.assertIn("eye", data[name])

        # Exact key compound blend checks
        self.assertEqual(data["soft_smile"]["blend"], {"relaxed": 0.52, "happy": 0.20})
        self.assertEqual(data["pout"]["idleMouth"], {"ou": 0.36})
        self.assertEqual(data["surprised"]["idleMouth"], {"oh": 0.35})
        self.assertEqual(data["super_happy"]["idleMouth"], {"aa": 0.14})
        self.assertEqual(data["angry"]["idleMouth"], {"ee": 0.18})
        self.assertGreaterEqual(data["wink"]["blend"]["blinkRight"], 0.9)

        # Aliases resolve cleanly
        expected_aliases = {
            "teasing_smirk": "smug",
            "curious_tilt": "confused",
            "blush": "shy",
            "blushing": "shy",
            "unimpressed": "annoyed",
            "shocked": "surprised",
            "joyful": "super_happy",
            "excited": "super_happy",
        }
        for alias, target in expected_aliases.items():
            self.assertEqual(EXPRESSION_ALIASES[alias], target)
            self.assertEqual(resolve_expression(alias), target)

        # Stripping covers ALL canonical tags, aliases, [tag], and bare snake_case prefixes
        for tag in (*EXPECTED_RECIPES, *expected_aliases.keys()):
            self.assertEqual(strip_expression_prefix(f"[{tag}] Hey Leo."), "Hey Leo.")
            self.assertEqual(strip_expression_tags(f"[{tag}] Hey Leo."), "Hey Leo.")
            self.assertEqual(sanitize_tts_text(f"[{tag}] Hey Leo."), "Hey Leo.")
            expr, rest = extract_expression_tag(f"[{tag}] Hey Leo.")
            self.assertEqual(expr, tag)
            self.assertEqual(rest, "Hey Leo.")
        self.assertEqual(strip_expression_prefix("super_happy That worked!"), "That worked!")
        self.assertEqual(strip_expression_prefix("shy_blush Oh stop it."), "Oh stop it.")

    def test_text_sentiment_fallback(self) -> None:
        self.assertEqual(infer_sentiment_expression("Haha that was great!"), "happy")
        self.assertEqual(infer_sentiment_expression("Woohoo, awesome!"), "super_happy")
        self.assertEqual(infer_sentiment_expression("Hmm, let me think for a second."), "thinking")
        self.assertEqual(infer_sentiment_expression("Wait, what did you mean?"), "confused")
        self.assertEqual(infer_sentiment_expression("Sorry, that sounds tough."), "warm_care")
        self.assertEqual(infer_sentiment_expression("Whoa, wait what happened?"), "surprised")
        self.assertEqual(infer_sentiment_expression("Hmph, that's not fair."), "pout")
        self.assertEqual(infer_sentiment_expression("Ugh, unimpressed."), "annoyed")
        self.assertEqual(infer_sentiment_expression("Okay then."), "soft_smile")
        self.assertEqual(infer_expression("Hmph, not fair."), "pout")
        self.assertEqual(infer_expression("Good night, sleepy time."), "sleepy")

    def test_static_prompt_within_220_word_budget(self) -> None:
        prompt = build_system_prompt(Config(workspace_root=REPO_ROOT))
        self.assertLessEqual(len(prompt.split()), 220)
        for tag in ("soft_smile", "super_happy", "shy", "pout", "annoyed", "confused", "smug", "deadpan", "wink"):
            self.assertIn(tag, prompt)

    def test_static_js_compound_blending_blink_guard_idle_mouth_and_auto_relax(self) -> None:
        stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_expressions.js").read_text(encoding="utf-8")
        motion = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")

        for name, txt in (("vrm_stage.js", stage), ("vrm_motion.js", motion)):
            self.assertIsNone(re.search(r"https?://", txt, re.IGNORECASE), f"External URL in {name}")

        # Compound blendshapes, paired head/eye offsets, bounce
        for tok in ("EXPR_ALIASES", "clampBlend", "_exprHeadTarget", "_exprEyeTarget", "_curBlinkLeft", "_curBlinkRight"):
            self.assertIn(tok, stage)
        self.assertIn("setHeadOffset(", motion)
        self.assertIn("this._exprBounce", motion)
        self.assertLessEqual(len(motion.splitlines()), 220)

        # Auto-blink guard during wink / high blink
        self.assertIn('stage._exprCanon === "wink" || baseBlink > 0.5', stage)
        # idleMouth guard so 5-viseme Kokoro lip-sync is never fought while speaking
        self.assertIn("mouthOpen >= 0.05", stage)
        self.assertIn("_idleMouthTarget", stage)
        # Auto-relax decay back to soft_smile after ~5s post-speech / ~7s idle
        self.assertIn("RELAX_AFTER_SPEECH_MS = 5000", stage)
        self.assertIn("RELAX_AFTER_IDLE_MS = 7000", stage)
        self.assertIn("DECAY_MOODS", stage)

    def test_detect_requested_expression_positive_and_negative(self) -> None:
        self.assertEqual(detect_requested_expression("wink"), "wink")
        self.assertEqual(detect_requested_expression("show me a shy expression"), "shy")
        self.assertEqual(detect_requested_expression("pout"), "pout")
        self.assertEqual(detect_requested_expression("show me shy"), "shy")
        self.assertEqual(detect_requested_expression("be smug"), "smug")
        self.assertEqual(detect_requested_expression("look surprised"), "surprised")
        self.assertEqual(detect_requested_expression("look angry"), "angry")
        self.assertEqual(detect_requested_expression("look sad"), "sad")
        self.assertEqual(detect_requested_expression("look sleepy"), "sleepy")
        self.assertEqual(detect_requested_expression("act confused"), "confused")
        self.assertEqual(detect_requested_expression("deadpan"), "deadpan")
        self.assertEqual(detect_requested_expression("happy face"), "happy")
        self.assertEqual(detect_requested_expression("blush"), "shy")
        self.assertIsNone(detect_requested_expression("Hello"))
        self.assertIsNone(detect_requested_expression("Explain Python decorators"))

    def test_requested_expression_emits_recipe_and_injects_live_note(self) -> None:
        import tempfile

        seen_msgs: list[list[dict[str, str]]] = []
        events: list[tuple[str, dict]] = []

        class _SpyLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None, num_predict=None):
                seen_msgs.append(list(msgs))
                txt = "[happy] Got you!"
                if on_token:
                    on_token(txt)
                return OllamaResult(ok=True, content=txt)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=_SpyLLM())
            bridge.run_chat("wink", "off", lambda e, d: events.append((e, d)))

        expr_events = [d for e, d in events if e == "expression"]
        self.assertEqual(len(expr_events), 1)
        self.assertEqual(expr_events[0]["name"], "wink")
        self.assertGreaterEqual(expr_events[0]["blend"]["blend"]["blinkRight"], 0.9)
        self.assertEqual(len(seen_msgs), 1)
        pre_user_sys = seen_msgs[0][-2]["content"]
        self.assertIn('currently displaying the "wink" facial expression on screen', pre_user_sys)
        self.assertIn("never say your face is not animated", pre_user_sys)
        prompt = build_system_prompt(Config(workspace_root=REPO_ROOT))
        self.assertLessEqual(len(prompt.split()), 220)
        self.assertIn("face expressions, blinks, and lip-sync are live", prompt.lower())

    def test_stacked_and_inline_tags_stripped_and_switched_per_segment(self) -> None:
        from assistant.ui.envelope import extract_inline_expression, strip_all_expression_tags
        from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer, SentenceChunker

        sample = "[soft_smile][happy] Hello! [pout] Hmph. [smug] Easy."
        self.assertEqual(strip_all_expression_tags(sample), "Hello! Hmph. Easy.")
        self.assertEqual(sanitize_tts_text(sample), "Hello! Hmph. Easy.")
        self.assertEqual(extract_inline_expression("[soft_smile][happy] Hello!")[0], "happy")

        chunker = SentenceChunker()
        segs = chunker.feed_segments(sample) + chunker.flush_segments()
        self.assertEqual(segs, [("happy", "Hello!"), ("pout", "Hmph."), ("smug", "Easy.")])

        # Verify KokoroSentenceStreamer attaches expression per segment and emits zero raw tags
        import io
        from unittest.mock import patch

        starts: list[dict] = []
        seg_events: list[dict] = []

        class _FakeProc:
            def __init__(self, *_a, **_kw):
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()
            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass

        with (
            patch("assistant.voice.providers.kokoro_provider.shutil.which", return_value="/usr/bin/pw-cat"),
            patch("assistant.voice.providers.kokoro_provider.subprocess.Popen", _FakeProc),
        ):
            st = KokoroSentenceStreamer(
                Config(workspace_root=REPO_ROOT),
                on_audio_start=starts.append,
                on_segment=seg_events.append,
                synth_fn=lambda txt, _cfg, **_kw: (b"\x00\x00" * 800, 100, []),
            )
            st.feed("[soft_smile][happy] Hello! ")
            st.feed("[pout] Hmph. ")
            st.feed("[smug] Easy.")
            st.finish()
            st.wait()

        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["expression"], "happy")
        self.assertEqual(starts[0]["text"], "Hello!")
        self.assertEqual([(s["expression"], s["text"]) for s in seg_events], [("pout", "Hmph."), ("smug", "Easy.")])
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("if (data.expression) AriaPresence.setExpression(data.expression", app_js)

    def test_wink_turn_never_leaks_stacked_leading_tags(self) -> None:
        import tempfile

        tokens: list[str] = []
        events: list[tuple[str, dict]] = []

        class _StackedTagLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, _msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None, num_predict=None):
                for ch in ("[soft_smile]", "[happy] Got ", "you!"):
                    if on_token:
                        on_token(ch)
                return OllamaResult(ok=True, content="[soft_smile][happy] Got you!")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=_StackedTagLLM())
            bridge.run_chat("wink", "off", lambda e, d: (events.append((e, d)), tokens.append(d["text"]) if e == "token" else None))

        joined = "".join(tokens)
        self.assertNotIn("[soft_smile]", joined)
        self.assertNotIn("[happy]", joined)
        self.assertIn("Got you!", joined)
        expr_events = [d for e, d in events if e == "expression"]
        self.assertEqual(expr_events[0]["name"], "wink")

    def test_laugh_wink_showcase_and_unrigged_body_guards(self) -> None:
        import tempfile

        self.assertEqual(detect_requested_expression("laugh"), "super_happy")
        self.assertEqual(detect_requested_expression("colse one eye"), "wink")
        self.assertEqual(detect_requested_expression("close one eye"), "wink")
        self.assertEqual(infer_sentiment_expression("Here I am laughing right now!"), "super_happy")
        self.assertEqual(infer_expression("Here I am laughing right now!"), "super_happy")
        self.assertNotEqual(infer_expression("Here I am laughing right now!"), "surprised")

        self.assertTrue(detect_expression_showcase("do all expression you can do yourselve"))
        self.assertTrue(detect_expression_showcase("show me all expressions"))
        self.assertTrue(detect_expression_showcase("express different feelings"))
        self.assertFalse(detect_expression_showcase("How are you?"))

        self.assertTrue(detect_unrigged_body_action("clap"))
        self.assertTrue(detect_unrigged_body_action("can you wave at me?"))
        self.assertFalse(detect_unrigged_body_action("wink"))

        seen_msgs: list[list[dict[str, str]]] = []
        events: list[tuple[str, dict]] = []

        class _SpyLLM:
            def chat(self, *_a, **_kw):
                return OllamaResult(ok=True, content="{}")

            def chat_stream(self, msgs, think=False, on_token=None, on_thinking=None, repeat_penalty=None, num_predict=None):
                seen_msgs.append(list(msgs))
                if on_token:
                    on_token("Watch this!")
                return OllamaResult(ok=True, content="Watch this!")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp), feature_worlds_3d=False)
            bridge = UIBridge(cfg, client=_SpyLLM())
            bridge.run_chat("do all expression you can do yourselve", "off", lambda e, d: events.append((e, d)))
            bridge.run_chat("clap", "off", lambda e, d: events.append((e, d)))

        show_evs = [d for e, d in events if e == "expression_showcase"]
        self.assertEqual(len(show_evs), 1)
        self.assertEqual(show_evs[0]["expressions"], list(SHOWCASE_EXPRESSIONS))
        self.assertEqual(show_evs[0]["step_ms"], 1400)
        self.assertIn("cycling through its facial expressions", seen_msgs[0][-2]["content"])
        self.assertIn("Do NOT pretend to do this arm/hand action", seen_msgs[1][-2]["content"])

        stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_expressions.js").read_text(encoding="utf-8")
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("playExpressionShowcase(", stage)
        self.assertIn("cancelShowcase()", stage)
        self.assertIn('ev === "expression_showcase"', app_js)
        self.assertIn("scheduleExpressionShowcase(", app_js)


if __name__ == "__main__":
    unittest.main()
