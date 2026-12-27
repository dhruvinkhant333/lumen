"""Offline unit tests for Milestone 12C (KV Prefix Cache, SFT/DPO/KTO Curation, SVG Actions, Scorecard)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.memory.store import MemoryStore, contains_sensitive_secret, scrub_pii  # noqa: E402
from assistant.ui.server import STATIC_DIR, build_prompt_parts, create_server  # noqa: E402


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Milestone12CTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "companion.json").write_text(
            json.dumps({
                "persona": {"name": "Aria"},
                "voice": {"provider": "edge", "model": "en-IN-NeerjaNeural", "rate": "+4%", "thinking_fillers": False},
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

    def _req(self, method: str, path: str, body: dict | None = None, *, token: bool = True) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Companion-Token"] = self.srv.bridge.token
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_static_prefix_invariance_across_turns(self) -> None:
        base_prompt = build_system_prompt(self.cfg)
        p1, s1 = build_prompt_parts(
            base_prompt,
            life_part="\n\nLocal time: 09:05 (morning).",
            vibe_part="\n\n[Turn Vibe: playful_tease] Be witty.",
            anti_rep_part='\n\nVary phrasing (banned openers this turn: "Hello").',
        )
        p2, s2 = build_prompt_parts(
            base_prompt,
            life_part="\n\nLocal time: 23:42 (late_night).",
            vibe_part="\n\n[Turn Vibe: warm_care] Be gentle.",
            style_part="\n\nStyle examples:\nUser: tired\nAria: Long day?",
        )
        full1 = p1 + s1
        full2 = p2 + s2
        self.assertEqual(p1, p2)
        self.assertTrue(full1.startswith(p1))
        self.assertTrue(full2.startswith(p1))
        self.assertNotEqual(s1, s2)
        self.assertLess(full1.index(p1), full1.index("Local time:"))

    def test_curation_dpo_kto_dedup_secret_guard_and_holdout_exclusion(self) -> None:
        # Secret & PII checks
        self.assertTrue(contains_sensitive_secret("my password=secret123"))
        self.assertTrue(contains_sensitive_secret("key is AIzaSyD-1234567890abcdefghij"))
        self.assertNotIn("secret123", scrub_pii("password=secret123"))
        self.assertNotIn("alice@example.com", scrub_pii("mail me at alice@example.com"))

        # Reject secrets at POST /api/feedback
        c_sec, d_sec = self._req("POST", "/api/feedback", {
            "user_text": "save password=secret123",
            "assistant_reply": "Okay noted.",
            "action": "upvote",
        })
        self.assertEqual(c_sec, 400)
        self.assertFalse(d_sec["ok"])

        c_aiza, _ = self._req("POST", "/api/feedback", {
            "user_text": "use AIzaSyD-1234567890abcdefghij",
            "assistant_reply": "Got your key.",
            "action": "upvote",
        })
        self.assertEqual(c_aiza, 400)

        # Edit stores chosen + rejected_reply + category
        c_ed, d_ed = self._req("POST", "/api/feedback", {
            "user_text": "I'm tired after debugging",
            "assistant_reply": "Take a deep breath and relax.",
            "edited_reply": "Rough debugging session — step away for five minutes and tell me what broke.",
            "action": "edit",
            "lang": "en",
            "vibe": "warm_care",
        })
        self.assertEqual(c_ed, 200)
        ex_ed = d_ed["exemplar"]
        self.assertEqual(ex_ed["rating"], "edit")
        self.assertEqual(ex_ed["rejected_reply"], "Take a deep breath and relax.")
        self.assertEqual(ex_ed["category"], "warm_care")

        # Duplicate upvote updates instead of duplicating rows
        c_u1, d_u1 = self._req("POST", "/api/feedback", {
            "user_text": "Hey Aria",
            "assistant_reply": "There you are — what are we breaking today?",
            "action": "upvote",
            "lang": "en",
        })
        c_u2, d_u2 = self._req("POST", "/api/feedback", {
            "user_text": "hey  aria",
            "assistant_reply": "There you are — what are we breaking today?",
            "action": "upvote",
            "lang": "en",
        })
        self.assertEqual(c_u1, 200)
        self.assertEqual(c_u2, 200)
        self.assertEqual(d_u1["exemplar"]["id"], d_u2["exemplar"]["id"])

        # Downvote is saved with rejected_reply and EXCLUDED from search_style_exemplars
        c_dn, d_dn = self._req("POST", "/api/feedback", {
            "user_text": "banana smoothie recipe",
            "assistant_reply": "How can I help you with that today?",
            "action": "downvote",
            "lang": "en",
        })
        self.assertEqual(c_dn, 200)
        self.assertEqual(d_dn["exemplar"]["rating"], "downvote")

        # Holdout row must NOT be returned in retrieval or exports
        db = MemoryStore(self.cfg.memory_db_path)
        try:
            db.add_style_exemplar(
                "aria", "secret holdout prompt", "Holdout reply text",
                lang="en", rating="upvote", source="upvote", split="holdout",
            )
            hits = db.search_style_exemplars("banana smoothie", entity_id="aria", lang="en", limit=5)
            ratings = {h["rating"] for h in hits}
            splits = {h["split"] for h in hits}
            self.assertNotIn("downvote", ratings)
            self.assertNotIn("holdout", splits)
            self.assertFalse(any("How can I help" in h["assistant_reply"] for h in hits))
        finally:
            db.close()

        # Exporter produces clean SFT, DPO, and KTO JSONL excluding holdout rows
        exp = _load_script("export_training_data.py")
        out_dir = self.root / "exports"
        stats = exp.export_datasets(self.cfg.memory_db_path, out_dir, entity_id="aria")
        self.assertEqual(stats["sft"], 2)
        self.assertEqual(stats["dpo"], 1)
        self.assertEqual(stats["kto"], 3)
        self.assertEqual(stats["skipped_holdout"], 1)

        sft_txt = (out_dir / "aria_sft.jsonl").read_text(encoding="utf-8")
        dpo_txt = (out_dir / "aria_dpo.jsonl").read_text(encoding="utf-8")
        kto_txt = (out_dir / "aria_kto.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("Holdout reply text", sft_txt)
        self.assertNotIn("How can I help", sft_txt)
        dpo_row = json.loads(dpo_txt.splitlines()[0])
        self.assertEqual(dpo_row["rejected"], "Take a deep breath and relax.")
        self.assertIn("Rough debugging session", dpo_row["chosen"])
        kto_labels = [json.loads(ln)["label"] for ln in kto_txt.splitlines()]
        self.assertIn(True, kto_labels)
        self.assertIn(False, kto_labels)

    def test_scorecard_offline_helpers(self) -> None:
        sc = _load_script("eval_scorecard.py")
        self.assertEqual(len(sc.HOLDOUT_CASES), 18)
        self.assertEqual(sc.percentile([10, 20, 30, 40, 50], 50), 30.0)
        self.assertAlmostEqual(sc.percentile([10, 20, 30, 40, 50], 95), 48.0, places=2)
        self.assertEqual(sc.compute_wer("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(sc.compute_wer("one two three four", "one two five four"), 0.25, places=3)

        bad_cliche = sc.grade_reply({"id": "t1", "max_words": 45}, "How can I help you today?", [])
        self.assertFalse(bad_cliche["passed"])
        self.assertTrue(bad_cliche["cliches"])

        bad_rep = sc.grade_reply({"id": "t2", "max_words": 45}, "Nice try, tell me more.", ["Nice try, you missed it."])
        self.assertFalse(bad_rep["passed"])
        self.assertTrue(bad_rep["repeated"])

        bad_len = sc.grade_reply({"id": "t3", "max_words": 5}, "one two three four five six seven", [])
        self.assertFalse(bad_len["passed"])
        self.assertTrue(any("too_long" in r for r in bad_len["reasons"]))

        good = sc.grade_reply({"id": "t4", "max_words": 45}, "Fair point — coffee wins at midnight.", ["Nice try."])
        self.assertTrue(good["passed"])

    def test_monochrome_svg_action_bar_and_no_emojis_or_urls(self) -> None:
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        for emoji in ("👍", "👎", "✏️"):
            self.assertNotIn(emoji, app_js)
        for act in ("upvote", "downvote", "edit", "copy"):
            self.assertIn(f'makeActionBtn("{act}"', app_js)
        self.assertIn("www.w3.org/2000/svg", app_js)
        self.assertIn('stroke-width", "1.75"', app_js)
        self.assertIn(".msg-actions", css)
        self.assertIn(".msg-action-btn", css)
        self.assertIn(".is-active", css)

        for p in STATIC_DIR.rglob("*"):
            if not p.is_file() or "vendor" in p.parts:
                continue
            if p.suffix.lower() not in {".html", ".css", ".js", ".mjs"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(re.search(r"https?://", txt), f"External URL found in {p}")


if __name__ == "__main__":
    unittest.main()
