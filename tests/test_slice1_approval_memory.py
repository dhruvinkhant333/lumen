"""Slice 1 unit tests: Hub-accessible approval overlay, grounded persona, and save_memory guard."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.actions.tools import register_default_tools  # noqa: E402
from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.memory.hints import detect_memory_candidate, validate_memory_content  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.permissions.registry import LEVEL_CONFIRM_WRITE, PermissionRegistry  # noqa: E402
from assistant.ui.chat_pipeline import build_anti_question_note  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"


def _css_z_index(css: str, selector: str) -> int:
    m = re.search(rf"{re.escape(selector)}\s*\{{[^}}]*?\bz-index\s*:\s*(\d+)", css, re.DOTALL)
    if m is None:
        raise AssertionError(f"z-index not found for selector {selector!r}")
    return int(m.group(1))


class Slice1ApprovalOverlayTests(unittest.TestCase):
    def test_confirm_modal_outside_chat_panel_and_above_hub_modals(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

        overlay_idx = html.find('id="approval-overlay"')
        confirm_idx = html.find('id="confirm-modal"')
        chat_idx = html.find('id="chat-panel"')
        self.assertGreater(overlay_idx, -1)
        self.assertGreater(confirm_idx, overlay_idx)
        self.assertGreater(chat_idx, confirm_idx)

        # Verify #confirm-modal is not inside #chat-panel
        chat_section = html[chat_idx:]
        self.assertNotIn('id="confirm-modal"', chat_section)
        self.assertIn('aria-modal="true"', html[confirm_idx : confirm_idx + 120])

        z_approval = _css_z_index(css, ".approval-overlay")
        z_hub = _css_z_index(css, ".hub-backdrop")
        z_modal = _css_z_index(css, ".modal-backdrop")
        z_chat = _css_z_index(css, ".chat-panel")
        self.assertGreaterEqual(z_approval, 60)
        self.assertGreater(z_approval, z_modal)
        self.assertGreater(z_approval, z_hub)
        self.assertGreater(z_approval, z_chat)

        # Clean View must not hide .approval-overlay
        self.assertNotIn(".clean-view .approval-overlay", css)
        # JS wires overlay visibility, clickable state pill, focus restore, and Escape guard
        self.assertIn('getElementById("approval-overlay")', app_js)
        self.assertIn("isConfirmVisible()", app_js)
        self.assertIn("focusConfirmOverlay()", app_js)
        self.assertIn("restoreConfirmFocus()", app_js)
        self.assertIn("prevConfirmFocus", app_js)
        # Hub must not be closed inside showConfirm or resolveConfirm
        show_block = app_js[app_js.index("function showConfirm(") : app_js.index("async function runConfirmedAction(")]
        self.assertNotIn("closeDrawer(", show_block)

    def test_chat_tools_popover_study_row_prevents_overlap(self) -> None:
        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        pop_m = re.search(r"\.chat-tools-popover\s*\{([^}]+)\}", css, re.DOTALL)
        row_m = re.search(r"\.popover-study-row\s*\{([^}]+)\}", css, re.DOTALL)
        btn_m = re.search(r"\.popover-study-btn\s*\{([^}]+)\}", css, re.DOTALL)
        self.assertIsNotNone(pop_m)
        self.assertIsNotNone(row_m)
        self.assertIsNotNone(btn_m)
        assert pop_m and row_m and btn_m

        mw_m = re.search(r"min-width\s*:\s*(\d+)px", pop_m.group(1))
        self.assertIsNotNone(mw_m)
        assert mw_m
        self.assertGreaterEqual(int(mw_m.group(1)), 210)
        self.assertIn("flex-wrap: wrap", row_m.group(1))
        self.assertRegex(row_m.group(1), r"gap\s*:\s*[4-9]px")
        self.assertIn("white-space: nowrap", btn_m.group(1))


class Slice1GroundedPersonaTests(unittest.TestCase):
    def test_system_prompt_static_compact_and_grounded(self) -> None:
        cfg = Config(workspace_root=REPO_ROOT)
        p1 = build_system_prompt(cfg)
        p2 = build_system_prompt(cfg)
        self.assertEqual(p1, p2)
        self.assertLessEqual(len(p1.split()), 220)
        self.assertLessEqual(len(build_system_prompt().split()), 220)
        low = p1.lower()
        self.assertIn("user is leo", low)
        self.assertIn("never 3rd person", low)
        self.assertIn("natural, warm english only", low)
        self.assertIn("clarifying question", low)
        self.assertIn("never invent scenes", low)
        self.assertIn("yesterday", low)
        self.assertIn("future time", low)
        self.assertIn("tangents", low)
        self.assertIn("syrupy", low)
        self.assertIn("stt typos", low)
        self.assertIn("mounted rest", low)
        self.assertIn("never claim a reminder/note/file was saved/found without tool call/[project knowledge]", low)
        for banned in ("heart skip", "best friend anyone could ask for", "truly gets the vibe", "game move"):
            self.assertNotIn(banned, low)

    def test_anti_question_note_allows_genuine_clarification(self) -> None:
        from assistant.ui.chat_pipeline import _CLARIFY_EXEMPT_RE

        prev_q = [{"role": "assistant", "content": "What should we work on?"}]
        exempt_cases = (
            "What are they doing?",
            "who is he",
            "who is she?",
            "what happened to it",
            "set a reminder for yesterday",
            "Yesterday I have a meeting, set reminder",
        )
        for text in exempt_cases:
            with self.subTest(text=text):
                self.assertIsNotNone(_CLARIFY_EXEMPT_RE.search(text))
                self.assertEqual(build_anti_question_note(prev_q, text), "")
        self.assertNotEqual(build_anti_question_note(prev_q, "ok"), "")
        self.assertNotEqual(build_anti_question_note([], "stop asking questions"), "")


class Slice1SaveMemoryGuardTests(unittest.TestCase):
    def test_validate_and_detect_reject_junk_and_keep_real_facts(self) -> None:
        junk = [
            "",
            "   ",
            "ok",
            "okay!",
            "hi",
            "hello aria",
            "thanks",
            "I love you",
            "love ya aria",
            "miss you",
            "you're the best",
            "good bot",
            "you make my heart skip a beat",
            "best friend anyone could ask for",
            "truly gets the vibe",
            "save a note named grocery list",
            "save memory about coffee",
            "set a reminder for 10 minutes",
            "open vscode",
            '{"tool": "save_note", "args": {}}',
            "...",
            "a",
        ]
        for text in junk:
            with self.subTest(junk=text):
                self.assertIsNotNone(validate_memory_content(text))
                self.assertIsNone(detect_memory_candidate(text))

        self.assertIsNone(detect_memory_candidate("Remember that I love you"))
        self.assertIsNone(detect_memory_candidate("Remember that save a note named foo"))

        legit = [
            ("I prefer dark themes and concise answers", "preferences"),
            ("my exam is next Friday", "study"),
            ("I am building a local voice assistant", "projects"),
            ("Remember that my birthday is in May.", "personal"),
            ("my goal is to finish v1.1", "goals"),
        ]
        for text, expected_cat in legit:
            with self.subTest(legit=text):
                cand = detect_memory_candidate(text)
                self.assertIsNotNone(cand)
                assert cand is not None
                self.assertEqual(cand[0], expected_cat)
                self.assertIsNone(validate_memory_content(cand[1]))

    def test_save_memory_tool_preserves_permission_and_audit_on_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(workspace_root=root)
            mem = MemoryStore(cfg.memory_db_path)
            try:
                reg = PermissionRegistry(cfg.workspace_root, cfg.audit_log)
                register_default_tools(reg, cfg, memory=mem)

                seen_confirm: list[str] = []

                def approve(preview: str) -> bool:
                    seen_confirm.append(preview)
                    return True

                res_junk = reg.execute(
                    "save_memory",
                    {"category": "preferences", "content": "I love you"},
                    confirm_cb=approve,
                )
                self.assertFalse(res_junk["ok"])
                self.assertEqual(res_junk["status"], "error")
                self.assertEqual(res_junk["level"], LEVEL_CONFIRM_WRITE)
                self.assertIn("Memory rejected", res_junk["error"] or "")
                self.assertEqual(len(seen_confirm), 1)
                self.assertEqual(mem.list_memories(), [])

                res_cmd = reg.execute(
                    "save_memory",
                    {"category": "tasks", "content": "save a note named todo"},
                    confirm_cb=approve,
                )
                self.assertFalse(res_cmd["ok"])
                self.assertIn("Memory rejected", res_cmd["error"] or "")

                res_ok = reg.execute(
                    "save_memory",
                    {"category": "preferences", "content": "I prefer concise replies."},
                    confirm_cb=approve,
                )
                self.assertTrue(res_ok["ok"])
                self.assertEqual(len(mem.list_memories()), 1)

                lines = [
                    json.loads(line)
                    for line in cfg.audit_log.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(lines), 3)
                self.assertEqual([e["outcome"] for e in lines], ["error", "error", "ok"])
                self.assertTrue(all(e["tool"] == "save_memory" and e["level"] == LEVEL_CONFIRM_WRITE for e in lines))
            finally:
                mem.close()


if __name__ == "__main__":
    unittest.main()
