"""Milestone 14 modular seam and live evaluator dry-run tests."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.ui import chat_pipeline, data_routes, expression_policy, server, voice_pipeline  # noqa: E402


class Milestone14Tests(unittest.TestCase):
    def test_server_de_monolithed_and_modules_import_cleanly(self) -> None:
        server_lines = (SRC / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(server_lines), 700, f"server.py too large: {len(server_lines)} lines")
        for mod in (expression_policy, chat_pipeline, voice_pipeline, data_routes, server):
            self.assertTrue(hasattr(mod, "__name__"))
        # Fresh subprocess import check catches hidden circular-import order bugs.
        for target in (
            "assistant.ui.expression_policy",
            "assistant.ui.data_routes",
            "assistant.ui.voice_pipeline",
            "assistant.ui.chat_pipeline",
            "assistant.ui.server",
        ):
            proc = subprocess.run(
                [sys.executable, "-c", f"import {target}"],
                cwd=str(REPO_ROOT),
                env={"PYTHONPATH": str(SRC)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Failed importing {target}: {proc.stderr}")

    def test_server_reexports_match_extracted_modules(self) -> None:
        self.assertIs(server.infer_expression, expression_policy.infer_expression)
        self.assertIs(server.parse_turn_directives, expression_policy.parse_turn_directives)
        self.assertIs(server._clean_assistant_reply, expression_policy._clean_assistant_reply)
        self.assertIs(server.build_prompt_parts, chat_pipeline.build_prompt_parts)
        self.assertIs(server.build_anti_repetition_note, chat_pipeline.build_anti_repetition_note)
        self.assertIs(server.build_anti_question_note, chat_pipeline.build_anti_question_note)
        self.assertIs(server._dedup_history_for_prompt, chat_pipeline._dedup_history_for_prompt)
        self.assertIs(server._stream_buffered_impl, chat_pipeline._stream_buffered_impl)
        self.assertIs(server._vibe_temperature, chat_pipeline._vibe_temperature)
        self.assertIs(server.resolve_tts_provider, voice_pipeline.resolve_tts_provider)
        self.assertIs(server._LiveSpeaker, voice_pipeline._LiveSpeaker)
        self.assertIs(server._entity_voice_cfg, voice_pipeline._entity_voice_cfg)

    def test_eval_live_dry_run_lists_all_checks(self) -> None:
        script = REPO_ROOT / "scripts" / "eval_live.py"
        self.assertLessEqual(len(script.read_text(encoding="utf-8").splitlines()), 155)
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for cid in (
            "greeting",
            "greeting_latency",
            "paste_speak_fast",
            "post_paste_topic_clean",
            "short_turn_variety",
            "short_turn_closer_spam",
            "unrigged_clap",
            "kb_should_think",
            "no_tag_leak",
            "no_meta_leak",
        ):
            self.assertIn(cid, proc.stdout)


if __name__ == "__main__":
    unittest.main()
