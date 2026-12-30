"""Slice 10 tests: SleepAgent conservative memory curator, provenance proposals, CSRF routes, UI contracts."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.config import Config  # noqa: E402
from assistant.memory.sleep_agent import SleepAgent, sleep_agent_status  # noqa: E402
from assistant.memory.store import MemoryStore  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"
_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)",
    re.IGNORECASE,
)


def _http_json(
    method: str,
    url: str,
    body: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if token:
        headers["X-Companion-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestSlice10SleepAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg_off = Config(workspace_root=self.root)
        self.cfg_on = Config(
            workspace_root=self.root,
            sleep_agent_enabled=True,
            sleep_agent_idle_minutes=15,
            sleep_agent_min_confidence=0.70,
            sleep_agent_max_proposals=20,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_memory_db(self) -> dict[str, int]:
        mem = MemoryStore(self.cfg_on.memory_db_path)
        try:
            m1 = mem.add_memory("preferences", "I prefer dark mode for coding")
            m2 = mem.add_memory("preferences", "I prefer dark mode for coding.")
            m3 = mem.add_memory("preferences", "I like tabs")
            m4 = mem.add_memory("preferences", "I dislike tabs")
            sid = MemoryStore.new_session_id()
            t1 = mem.add_chat_message(sid, "user", "Remember that I am building a local Rust CLI tool.")
            mem.add_chat_message(sid, "user", "My api_key=sk-supersecretvalue12345 should never be promoted.")
            t2 = mem.add_chat_message(sid, "user", "I am studying for my operating systems exam.")
            return {"m1": m1["id"], "m2": m2["id"], "m3": m3["id"], "m4": m4["id"], "t1": t1, "t2": t2}
        finally:
            mem.close()

    def test_disabled_by_default_config_clamping_and_idle_gate(self) -> None:
        self.assertFalse(self.cfg_off.sleep_agent_enabled)
        self.assertEqual(self.cfg_off.sleep_agent_idle_minutes, 15)
        self.assertAlmostEqual(self.cfg_off.sleep_agent_min_confidence, 0.70)
        self.assertEqual(self.cfg_off.sleep_agent_max_proposals, 20)

        res_off = SleepAgent(self.cfg_off).run_curation_pass(dry_run=True, require_idle=True, idle_seconds=99999)
        self.assertTrue(res_off["ok"])
        self.assertTrue(res_off["skipped"])
        self.assertEqual(res_off["reason"], "disabled")
        self.assertEqual(res_off["created"], 0)
        self.assertFalse(self.cfg_off.memory_db_path.exists())
        self.assertFalse(sleep_agent_status(self.cfg_off)["enabled"])

        # Idle threshold blocks active session runs.
        res_not_idle = SleepAgent(self.cfg_on).run_curation_pass(dry_run=True, require_idle=True, idle_seconds=60)
        self.assertTrue(res_not_idle["skipped"])
        self.assertEqual(res_not_idle["reason"], "not_idle")

        # JSON clamping.
        (self.root / "companion.json").write_text(json.dumps({
            "sleep_agent": {
                "enabled": True,
                "idle_minutes": 999,
                "min_confidence": 0.10,
                "max_proposals": 0,
            }
        }), encoding="utf-8")
        clamped = Config(workspace_root=self.root)
        self.assertTrue(clamped.sleep_agent_enabled)
        self.assertEqual(clamped.sleep_agent_idle_minutes, 240)
        self.assertAlmostEqual(clamped.sleep_agent_min_confidence, 0.40)
        self.assertEqual(clamped.sleep_agent_max_proposals, 1)

    def test_curation_pass_provenance_idempotency_and_zero_auto_mutations(self) -> None:
        ids = self._seed_memory_db()
        agent = SleepAgent(self.cfg_on)

        r1 = agent.run_curation_pass(dry_run=True)
        self.assertTrue(r1["ok"])
        self.assertFalse(r1["skipped"])
        self.assertGreaterEqual(r1["created"], 3)

        by_type = {p["proposal_type"]: p for p in r1["proposals"]}
        self.assertIn("merge_duplicate", by_type)
        self.assertIn("flag_conflict", by_type)
        self.assertIn("promote_fact", by_type)

        # Provenance & secret redaction checks.
        for p in r1["proposals"]:
            self.assertIn(p["proposal_type"], ("merge_duplicate", "flag_conflict", "promote_fact"))
            self.assertEqual(p["status"], "pending")
            self.assertTrue(p["evidence"])
            self.assertGreaterEqual(p["confidence"], 0.70)
            self.assertLessEqual(p["confidence"], 1.0)
            self.assertTrue(p["created_at"])
            self.assertNotIn("sk-supersecretvalue12345", p["evidence"])
            self.assertNotIn("sk-supersecretvalue12345", p["proposed_content"])

        fact_props = [p for p in r1["proposals"] if p["proposal_type"] == "promote_fact"]
        self.assertTrue(any(p["source_turn_id"] == ids["t1"] for p in fact_props))
        self.assertTrue(any(p["source_turn_id"] == ids["t2"] for p in fact_props))

        # Repeat run is strictly idempotent.
        r2 = agent.run_curation_pass(dry_run=True)
        self.assertEqual(r2["created"], 0)
        self.assertEqual(len(r2["proposals"]), len(r1["proposals"]))

        # ZERO automatic deletions or silent overwrites on live memories.
        mem = MemoryStore(self.cfg_on.memory_db_path)
        try:
            self.assertEqual(len(mem.list_memories(limit=50)), 4)
        finally:
            mem.close()

    def test_reject_and_approve_lifecycle_with_audit(self) -> None:
        ids = self._seed_memory_db()
        agent = SleepAgent(self.cfg_on)
        run_res = agent.run_curation_pass(dry_run=True)
        props = run_res["proposals"]
        dup_p = next(p for p in props if p["proposal_type"] == "merge_duplicate")
        conf_p = next(p for p in props if p["proposal_type"] == "flag_conflict")
        fact_p = next(p for p in props if p["proposal_type"] == "promote_fact" and p["source_turn_id"] == ids["t1"])

        # Reject conflict -> live memories completely untouched, logged to audit.jsonl.
        c_rej, out_rej = agent.review_proposal(conf_p["id"], "reject")
        self.assertEqual(c_rej, 200)
        self.assertEqual(out_rej["proposal"]["status"], "rejected")
        self.assertTrue(out_rej["audit_logged"])
        mem = MemoryStore(self.cfg_on.memory_db_path)
        try:
            self.assertEqual(len(mem.list_memories(limit=50)), 4)
        finally:
            mem.close()

        # Approve promote_fact -> adds new memory with source='sleep_agent'.
        c_fact, out_fact = agent.review_proposal(fact_p["id"], "approve")
        self.assertEqual(c_fact, 200)
        self.assertEqual(out_fact["proposal"]["status"], "approved")

        # Approve merge_duplicate -> archives duplicate copy safely and removes redundant live row.
        c_dup, out_dup = agent.review_proposal(dup_p["id"], "approve")
        self.assertEqual(c_dup, 200)
        self.assertEqual(out_dup["proposal"]["status"], "approved")

        # Double review rejected with 409.
        c_dbl, _ = agent.review_proposal(dup_p["id"], "reject")
        self.assertEqual(c_dbl, 409)

        mem = MemoryStore(self.cfg_on.memory_db_path)
        try:
            live = mem.list_memories(limit=50)
            # Started with 4 + 1 promoted - 1 archived duplicate = 4 live rows.
            self.assertEqual(len(live), 4)
            self.assertTrue(any(m["source"] == "sleep_agent" for m in live))
        finally:
            mem.close()

        with closing(sqlite3.connect(str(self.cfg_on.memory_db_path))) as conn:
            archived = conn.execute("SELECT original_memory_id, merged_into_id, proposal_id FROM archived_memories").fetchall()
            self.assertEqual(len(archived), 1)
            self.assertEqual(int(archived[0][2]), dup_p["id"])

        # Audit log contains sleep_agent_review entries.
        audit_lines = [
            json.loads(line)
            for line in self.cfg_on.audit_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        sa_audits = [e for e in audit_lines if e.get("tool") == "sleep_agent_review"]
        self.assertEqual(len(sa_audits), 3)

    def test_http_routes_csrf_ui_contracts_and_guardrails(self) -> None:
        self._seed_memory_db()
        srv = create_server(cfg=self.cfg_on, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # GET works read-only.
            c_get, d_get = _http_json("GET", f"{base}/api/memory/proposals")
            self.assertEqual(c_get, 200)
            self.assertTrue(d_get["enabled"])
            self.assertEqual(d_get["proposals"], [])

            # POST endpoints strictly require CSRF token.
            self.assertEqual(_http_json("POST", f"{base}/api/memory/proposals/run", {"dry_run": True})[0], 403)
            self.assertEqual(_http_json("POST", f"{base}/api/memory/proposals/1/review", {"decision": "reject"})[0], 403)

            c_run, d_run = _http_json("POST", f"{base}/api/memory/proposals/run", {"dry_run": True}, token=srv.bridge.token)
            self.assertEqual(c_run, 200)
            self.assertGreaterEqual(d_run["created"], 1)
            pid = d_run["proposals"][0]["id"]

            c_rev, d_rev = _http_json(
                "POST",
                f"{base}/api/memory/proposals/{pid}/review",
                {"decision": "reject"},
                token=srv.bridge.token,
            )
            self.assertEqual(c_rev, 200)
            self.assertEqual(d_rev["proposal"]["status"], "rejected")
            self.assertTrue(d_rev["audit_logged"])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

        # Static UI contracts & guardrails.
        util_js = (STATIC_DIR / "utility_panels.js").read_text(encoding="utf-8")
        cur_js = (STATIC_DIR / "curator_panel.js").read_text(encoding="utf-8")
        index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", util_js)
        self.assertNotIn("innerHTML", cur_js)
        self.assertIn("Curator Proposals", index_html)
        self.assertIn('id="curator-scan-btn"', index_html)
        self.assertIn("/api/memory/proposals", cur_js)
        self.assertLessEqual(len(util_js.splitlines()), 260)

        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)

        cdn_hits = [
            str(p.relative_to(REPO_ROOT))
            for p in STATIC_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".mjs", ".css"}
            and _CDN_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(cdn_hits, [])


if __name__ == "__main__":
    unittest.main()
