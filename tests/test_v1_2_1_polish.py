"""v1.2.1 live-polish tests: comma bracket tags, P0 sw_power_cap, weekday reminders, anti-question guard & dark select."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.actions.action_guard import PendingActionState, parse_future_minutes  # noqa: E402
from assistant.actions.desktop import _parse_minutes  # noqa: E402
from assistant.actions.tools import get_system_health  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.hardware import HardwareSnapshot, build_throttle_guidance, is_gpu_throttled  # noqa: E402
from assistant.ui.chat_pipeline import (  # noqa: E402
    build_anti_question_note,
    strip_trailing_question_if_forbidden,
)
from assistant.ui.expression_policy import _clean_assistant_reply, strip_unregistered_bracket_tags  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"
_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)",
    re.IGNORECASE,
)


class TestV121Polish(unittest.TestCase):
    def test_strip_comma_separated_bracket_tags_preserves_code_and_labels(self) -> None:
        self.assertEqual(strip_unregistered_bracket_tags("[confused, warm_care] Got it."), "Got it.")
        self.assertEqual(_clean_assistant_reply("[soft_smile, shy] Thanks!"), "Thanks!")
        self.assertEqual(
            strip_unregistered_bracket_tags("See [Project Knowledge] and `arr[i, j]` or items[0]."),
            "See [Project Knowledge] and `arr[i, j]` or items[0].",
        )
        self.assertEqual(
            strip_unregistered_bracket_tags("```py\nx = arr[i, j]\n``` [happy, teasing_smirk] Done."),
            "```py\nx = arr[i, j]\n``` Done.",
        )

    def test_gpu_p0_sw_power_cap_not_throttled_vs_real_throttle(self) -> None:
        p0_cap = HardwareSnapshot(
            gpu_detected=True,
            pstate="P0",
            mem_clock_mhz=7001,
            gpu_temp_c=64,
            throttle_reasons=("sw_power_cap",),
            ac_online=True,
            platform_profile="performance",
        )
        self.assertFalse(is_gpu_throttled(p0_cap))
        self.assertEqual(build_throttle_guidance(p0_cap), [])

        p5_low = HardwareSnapshot(
            gpu_detected=True,
            pstate="P5",
            mem_clock_mhz=810,
            gpu_temp_c=52,
            throttle_reasons=("sw_power_cap",),
            ac_online=True,
            platform_profile="balanced",
        )
        self.assertTrue(is_gpu_throttled(p5_low))
        self.assertTrue(build_throttle_guidance(p5_low))

        p0_hot = HardwareSnapshot(
            gpu_detected=True,
            pstate="P0",
            mem_clock_mhz=7001,
            gpu_temp_c=86,
            throttle_reasons=("hw_thermal",),
            ac_online=True,
        )
        self.assertTrue(is_gpu_throttled(p0_hot))
        self.assertIn("thermal", " ".join(build_throttle_guidance(p0_hot)).lower())

        p0_brake = HardwareSnapshot(
            gpu_detected=True,
            pstate="P0",
            mem_clock_mhz=7001,
            gpu_temp_c=60,
            throttle_reasons=("hw_power_brake",),
            ac_online=True,
        )
        self.assertTrue(is_gpu_throttled(p0_brake))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))

            def _fake(cmd, cwd=None):
                if cmd[0] == "free":
                    return 0, "              total used free\nMem: 16000 6400 9600", ""
                if cmd[0] == "df":
                    return 0, "FS Size Used Avail Use% Mnt\n/dev/x 200G 100G 100G 50% /", ""
                if cmd[0] == "nvidia-smi":
                    return 0, "RTX 3050, P0, 7001 MHz, 2200 MiB, 6144 MiB, 62, Active, Not Active, Not Active", ""
                return None, "", "n/a"

            with mock.patch("assistant.actions.tools._run_cmd", side_effect=_fake):
                health = get_system_health(cfg)
            self.assertFalse(health["gpu"]["throttled"])
            self.assertEqual(health["gpu"]["state_label"], "active")
            self.assertEqual(health["gpu"]["warning"], "")

    def test_weekday_reminder_parsing_7day_cap_and_confirmation_preserve(self) -> None:
        # Wednesday 2026-12-30 10:00 -> Friday 2027-01-01 12:00 == 2 days + 2 hours = 3000 minutes.
        wed = datetime(2026, 12, 30, 10, 0)
        self.assertEqual(parse_future_minutes("friday at 12 pm", now=wed), 3000)
        self.assertEqual(parse_future_minutes("frieday at noon", now=wed), 3000)
        self.assertEqual(parse_future_minutes("monday at 9 am", now=wed), 7140)
        self.assertEqual(parse_future_minutes("tomorrow at midnight", now=wed), 840)

        # 7-day cap accepts 10080 and rejects > 10080.
        self.assertEqual(_parse_minutes(3000), 3000.0)
        self.assertEqual(_parse_minutes(10080), 10080.0)
        with self.assertRaises(ValueError):
            _parse_minutes(10081)

        # Confirmation turn ("yes") and retry ensure_reminder_slot preserve parsed weekday target time.
        state = PendingActionState()
        state.observe_user_turn("s1", "remind me to submit report", now=1.0, now_dt=wed)
        slot2 = state.observe_user_turn("s1", "friday at 12 pm", now=2.0, now_dt=wed)
        assert slot2 is not None
        self.assertEqual(slot2["computed_minutes"], 3000)
        slot3 = state.observe_user_turn("s1", "yes", now=3.0, now_dt=wed)
        assert slot3 is not None
        self.assertEqual(slot3["computed_minutes"], 3000)
        slot4 = state.ensure_reminder_slot("s1", "submit report", now=4.0)
        self.assertEqual(slot4["computed_minutes"], 3000)
        self.assertIn("3000", state.format_slot_note("s1", now=4.0))

    def test_anti_question_guard_dark_select_and_guardrails(self) -> None:
        for prompt in ("stop questioning me", "no questions", "tell me the answer only", "stop asking questions"):
            self.assertTrue(build_anti_question_note([], prompt), f"Expected directive for {prompt!r}")
        self.assertEqual(build_anti_question_note([{"role": "assistant", "content": "Hi."}], "Tell me more about Python decorators please"), "")

        self.assertEqual(
            strip_trailing_question_if_forbidden("Paris is the capital. Want to learn more?", "stop questioning me"),
            "Paris is the capital.",
        )
        self.assertEqual(
            strip_trailing_question_if_forbidden("Paris is the capital. Want to learn more?", "tell me about Paris"),
            "Paris is the capital. Want to learn more?",
        )

        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        self.assertIn("#asset-entity-select", css)
        self.assertIn("color-scheme: dark", css)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 450)
        cdn_hits = [
            str(p.relative_to(REPO_ROOT))
            for p in STATIC_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".mjs", ".css"}
            and _CDN_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(cdn_hits, [])


if __name__ == "__main__":
    unittest.main()
