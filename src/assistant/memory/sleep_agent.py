"""Conservative zero-VRAM SleepAgent memory curator (provenance-backed proposals only)."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from assistant.config import (
    Config,
    clamp_sleep_idle_minutes,
    clamp_sleep_max_proposals,
    clamp_sleep_min_confidence,
)
from assistant.memory.hints import detect_memory_candidate
from assistant.memory.store import (
    _CATEGORY_ALIASES,
    CATEGORIES,
    MemoryStore,
    contains_sensitive_secret,
    scrub_pii,
)
from assistant.permissions.registry import PermissionRegistry

VALID_PROPOSAL_TYPES = ("merge_duplicate", "flag_conflict", "promote_fact")
VALID_DECISIONS = ("approve", "reject")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    proposal_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    summary TEXT NOT NULL,
    proposed_content TEXT NOT NULL DEFAULT '',
    target_memory_ids TEXT NOT NULL DEFAULT '[]',
    source_turn_id INTEGER NULL,
    evidence TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.0,
    dedup_key TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    reviewed_at TEXT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_proposals_status ON memory_proposals(status, id);
CREATE INDEX IF NOT EXISTS idx_memory_proposals_dedup ON memory_proposals(dedup_key, status);
CREATE TABLE IF NOT EXISTS archived_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_memory_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    original_created_at TEXT NOT NULL,
    merged_into_id INTEGER NULL,
    proposal_id INTEGER NULL,
    archived_at TEXT NOT NULL
);
"""

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "to", "of", "in",
    "on", "at", "for", "and", "or", "but", "it", "this", "that", "very", "really",
})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_POS_PREF_RE = re.compile(r"^(?:i\s+(?:really\s+)?(?:prefer|like|love|use|always\s+use)|always\s+use)\s+(.+)$", re.I)
_NEG_PREF_RE = re.compile(r"^(?:i\s+(?:do\s+not|don'?t|never)\s+(?:prefer|like|love|use)|i\s+(?:hate|dislike|avoid)|never\s+use)\s+(.+)$", re.I)
_KV_RE = re.compile(r"^(?:my\s+)?([a-z][a-z0-9 _-]{1,30}?)\s+(?:is|are|=)\s+(?:on\s+|in\s+|at\s+)?(.+)$", re.I)
_MODE_OPP = (("dark", "light"), ("tabs", "spaces"), ("vim", "emacs"), ("morning", "night"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower().rstrip(".,;!?")


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(_norm_text(text)) if tok not in _STOPWORDS and len(tok) > 1}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _containment(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(min(len(ta), len(tb)))


def _norm_category(raw: str) -> str:
    cat = _CATEGORY_ALIASES.get(str(raw or "").strip().lower(), str(raw or "").strip().lower())
    return cat if cat in CATEGORIES else "preferences"


def ensure_proposals_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA_SQL)
    conn.commit()


def _row_to_proposal(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    raw_ids = row["target_memory_ids"]
    try:
        parsed_ids = json.loads(raw_ids) if isinstance(raw_ids, str) else list(raw_ids or [])
    except (ValueError, TypeError):
        parsed_ids = []
    return {
        "id": int(row["id"]),
        "proposal_type": str(row["proposal_type"]),
        "status": str(row["status"]),
        "summary": str(row["summary"]),
        "proposed_content": str(row["proposed_content"]),
        "target_memory_ids": [int(i) for i in parsed_ids if isinstance(i, int) or str(i).isdigit()],
        "source_turn_id": int(row["source_turn_id"]) if row["source_turn_id"] is not None else None,
        "evidence": str(row["evidence"]),
        "confidence": round(float(row["confidence"]), 3),
        "created_at": str(row["created_at"]),
        "reviewed_at": str(row["reviewed_at"]) if row["reviewed_at"] is not None else None,
    }


def _detect_duplicates(memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(memories, key=lambda m: int(m["id"]))
    out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            a, b = ordered[i], ordered[j]
            aid, bid = int(a["id"]), int(b["id"])
            if (aid, bid) in seen_pairs:
                continue
            ta, tb = str(a["content"]), str(b["content"])
            na, nb = _norm_text(ta), _norm_text(tb)
            sim = 1.0 if na == nb else _jaccard(ta, tb)
            cont = _containment(ta, tb)
            if na != nb and sim < 0.72 and not (cont >= 0.85 and min(len(_tokens(ta)), len(_tokens(tb))) >= 4):
                continue
            seen_pairs.add((aid, bid))
            conf = 0.98 if na == nb else round(min(0.95, 0.72 + (sim - 0.72) * 0.8), 3)
            keep, drop = (a, b) if len(ta.strip()) >= len(tb.strip()) else (b, a)
            kid, did = int(keep["id"]), int(drop["id"])
            out.append({
                "proposal_type": "merge_duplicate",
                "summary": f"Merge duplicate memory #{did} into #{kid} ({keep['category']})",
                "proposed_content": scrub_pii(str(keep["content"]).strip()),
                "target_memory_ids": [kid, did],
                "source_turn_id": None,
                "evidence": scrub_pii(f"#{kid}: {keep['content']} | #{did}: {drop['content']}")[:320],
                "confidence": conf,
                "dedup_key": f"dup:{min(aid, bid)}:{max(aid, bid)}",
            })
    return out


def _detect_conflicts(memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(memories, key=lambda m: int(m["id"]))
    out: list[dict[str, Any]] = []
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            a, b = ordered[i], ordered[j]
            aid, bid = int(a["id"]), int(b["id"])
            ta, tb = str(a["content"]).strip(), str(b["content"]).strip()
            na, nb = _norm_text(ta), _norm_text(tb)
            if na == nb:
                continue
            reason, conf = "", 0.0
            pa, na_m = _POS_PREF_RE.match(na), _NEG_PREF_RE.match(na)
            pb, nb_m = _POS_PREF_RE.match(nb), _NEG_PREF_RE.match(nb)
            if (pa and nb_m and _norm_text(pa.group(1)) == _norm_text(nb_m.group(1))) or (
                pb and na_m and _norm_text(pb.group(1)) == _norm_text(na_m.group(1))
            ):
                subj = (pa.group(1) if pa else pb.group(1)).strip()  # type: ignore[union-attr]
                reason, conf = f"Conflicting preference polarity for '{subj}'", 0.88
            elif (pa and pb):
                va, vb = _norm_text(pa.group(1)), _norm_text(pb.group(1))
                for left, right in _MODE_OPP:
                    if (left in va and right in vb and va.replace(left, right) == vb) or (
                        right in va and left in vb and va.replace(right, left) == vb
                    ):
                        reason, conf = f"Conflicting preference ({left} vs {right})", 0.84
                        break
            if not reason:
                ka, kb = _KV_RE.match(na), _KV_RE.match(nb)
                if ka and kb:
                    key_a, val_a = _norm_text(ka.group(1)), _norm_text(ka.group(2))
                    key_b, val_b = _norm_text(kb.group(1)), _norm_text(kb.group(2))
                    if key_a == key_b and val_a != val_b and len(key_a) >= 3:
                        reason, conf = f"Conflicting saved value for '{key_a}'", 0.85
            if reason:
                out.append({
                    "proposal_type": "flag_conflict",
                    "summary": f"{reason} (#{aid} vs #{bid})",
                    "proposed_content": "",
                    "target_memory_ids": [aid, bid],
                    "source_turn_id": None,
                    "evidence": scrub_pii(f"#{aid}: {ta} <> #{bid}: {tb}")[:320],
                    "confidence": conf,
                    "dedup_key": f"conflict:{aid}:{bid}",
                })
    return out


def _detect_fact_candidates(
    conn: sqlite3.Connection,
    memories: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    has_chat = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_messages'"
    ).fetchone()
    if not has_chat:
        return []
    rows = conn.execute(
        "SELECT id, content FROM chat_messages WHERE role = 'user' ORDER BY id DESC LIMIT 120"
    ).fetchall()
    existing_norm = [_norm_text(str(m["content"])) for m in memories]
    counts: Counter[str] = Counter()
    best: dict[str, tuple[int, str, str, str]] = {}
    for r in rows:
        raw = str(r["content"] or "").strip()
        if not raw or contains_sensitive_secret(raw):
            continue
        cand = detect_memory_candidate(raw)
        if cand is None:
            continue
        cat, fact = cand
        nf = _norm_text(fact)
        if any(nf == em or _jaccard(fact, em) >= 0.80 for em in existing_norm):
            continue
        counts[nf] += 1
        if nf not in best:
            best[nf] = (int(r["id"]), _norm_category(cat), fact, raw)
    out: list[dict[str, Any]] = []
    for nf, (msg_id, cat, fact, raw) in best.items():
        explicit = bool(re.match(r"^(?:please\s+)?(?:remember|don'?t\s+forget|keep\s+in\s+mind|note)\s+that\b", raw, re.I))
        reps = counts[nf]
        conf = 0.86 if explicit else (min(0.95, 0.78 + 0.08 * (reps - 1)) if reps >= 2 else 0.72)
        clean_fact = scrub_pii(fact)
        out.append({
            "proposal_type": "promote_fact",
            "summary": f"Promote {cat} fact from turn #{msg_id}",
            "proposed_content": clean_fact,
            "target_memory_ids": [],
            "source_turn_id": msg_id,
            "evidence": scrub_pii(raw)[:240],
            "confidence": round(conf, 3),
            "dedup_key": f"fact:{cat}:{nf[:120]}",
        })
    return out


class SleepAgent:
    """Zero-VRAM deterministic memory curator producing reviewable provenance-backed proposals."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def _connect(self) -> sqlite3.Connection:
        self.cfg.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        store = MemoryStore(self.cfg.memory_db_path)
        store.close()
        conn = sqlite3.connect(str(self.cfg.memory_db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        ensure_proposals_schema(conn)
        return conn

    def list_proposals(self, status: str | None = "pending", limit: int = 100) -> list[dict[str, Any]]:
        if not self.cfg.memory_db_path.is_file():
            return []
        with closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM memory_proposals WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_proposals ORDER BY id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            return [_row_to_proposal(r) for r in rows]

    def run_curation_pass(
        self,
        *,
        dry_run: bool = True,
        require_idle: bool = False,
        idle_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Run deterministic zero-VRAM curation pass creating deduplicated proposals only."""
        if not bool(getattr(self.cfg, "sleep_agent_enabled", False)):
            return {
                "ok": True, "enabled": False, "skipped": True, "reason": "disabled",
                "dry_run": bool(dry_run), "created": 0, "proposals": self.list_proposals(),
            }
        idle_min = clamp_sleep_idle_minutes(getattr(self.cfg, "sleep_agent_idle_minutes", 15))
        if require_idle and (idle_seconds is None or idle_seconds < idle_min * 60):
            return {
                "ok": True, "enabled": True, "skipped": True, "reason": "not_idle",
                "dry_run": bool(dry_run), "created": 0, "proposals": self.list_proposals(),
            }
        min_conf = clamp_sleep_min_confidence(getattr(self.cfg, "sleep_agent_min_confidence", 0.70))
        max_props = clamp_sleep_max_proposals(getattr(self.cfg, "sleep_agent_max_proposals", 20))
        with closing(self._connect()) as conn:
            memories = [dict(r) for r in conn.execute("SELECT id, category, content, source, created_at FROM memories ORDER BY id ASC").fetchall()]
            candidates = [
                *_detect_duplicates(memories),
                *_detect_conflicts(memories),
                *_detect_fact_candidates(conn, memories),
            ]
            candidates = [c for c in candidates if float(c["confidence"]) >= min_conf]
            existing_keys = {
                str(r["dedup_key"])
                for r in conn.execute("SELECT dedup_key FROM memory_proposals WHERE status IN ('pending', 'approved', 'rejected')").fetchall()
            }
            pending_count = int((conn.execute("SELECT COUNT(*) FROM memory_proposals WHERE status = 'pending'").fetchone() or (0,))[0])
            created: list[dict[str, Any]] = []
            now = _utc_now()
            for cand in sorted(candidates, key=lambda c: float(c["confidence"]), reverse=True):
                if pending_count >= max_props:
                    break
                dk = str(cand["dedup_key"])
                if dk in existing_keys:
                    continue
                cur = conn.execute(
                    "INSERT INTO memory_proposals "
                    "(proposal_type, status, summary, proposed_content, target_memory_ids, source_turn_id, evidence, confidence, dedup_key, created_at) "
                    "VALUES (?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cand["proposal_type"],
                        cand["summary"],
                        cand["proposed_content"],
                        json.dumps(cand["target_memory_ids"]),
                        cand["source_turn_id"],
                        cand["evidence"],
                        float(cand["confidence"]),
                        dk,
                        now,
                    ),
                )
                existing_keys.add(dk)
                pending_count += 1
                row = conn.execute("SELECT * FROM memory_proposals WHERE id = ?", (int(cur.lastrowid or 0),)).fetchone()
                if row is not None:
                    created.append(_row_to_proposal(row))
            conn.commit()
            all_pending = [
                _row_to_proposal(r)
                for r in conn.execute("SELECT * FROM memory_proposals WHERE status = 'pending' ORDER BY id DESC").fetchall()
            ]
        return {
            "ok": True,
            "enabled": True,
            "skipped": False,
            "dry_run": bool(dry_run),
            "created": len(created),
            "new_proposals": created,
            "proposals": all_pending,
        }

    def review_proposal(self, proposal_id: int, decision: str) -> tuple[int, dict[str, Any]]:
        """Explicitly approve or reject a single pending proposal and log a redacted audit entry."""
        dec = str(decision or "").strip().lower()
        if dec not in VALID_DECISIONS:
            return 400, {"ok": False, "error": "decision must be 'approve' or 'reject'."}
        reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM memory_proposals WHERE id = ?", (int(proposal_id),)).fetchone()
            if row is None:
                return 404, {"ok": False, "error": f"Proposal #{proposal_id} not found."}
            if str(row["status"]) != "pending":
                return 409, {"ok": False, "error": f"Proposal #{proposal_id} already {row['status']}."}
            prop = _row_to_proposal(row)
            now = _utc_now()
            applied_detail = ""
            if dec == "approve":
                ptype = prop["proposal_type"]
                if ptype == "promote_fact":
                    cand = detect_memory_candidate(prop["evidence"])
                    cat = _norm_category(cand[0] if cand else "preferences")
                    content = prop["proposed_content"].strip() or (cand[1] if cand else prop["evidence"].strip())
                    if content:
                        cur = conn.execute(
                            "INSERT INTO memories (category, content, source, created_at) VALUES (?, ?, 'sleep_agent', ?)",
                            (cat, content, now),
                        )
                        applied_detail = f"promoted_memory_id={int(cur.lastrowid or 0)}"
                elif ptype == "merge_duplicate" and len(prop["target_memory_ids"]) >= 2:
                    keep_id = int(prop["target_memory_ids"][0])
                    drop_ids = [int(i) for i in prop["target_memory_ids"][1:] if int(i) != keep_id]
                    if prop["proposed_content"].strip():
                        conn.execute("UPDATE memories SET content = ? WHERE id = ?", (prop["proposed_content"].strip(), keep_id))
                    archived_n = 0
                    for did in drop_ids:
                        dup_row = conn.execute("SELECT id, category, content, source, created_at FROM memories WHERE id = ?", (did,)).fetchone()
                        if dup_row is not None:
                            conn.execute(
                                "INSERT INTO archived_memories "
                                "(original_memory_id, category, content, source, original_created_at, merged_into_id, proposal_id, archived_at) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                (dup_row["id"], dup_row["category"], dup_row["content"], dup_row["source"], dup_row["created_at"], keep_id, prop["id"], now),
                            )
                            conn.execute("DELETE FROM memories WHERE id = ?", (did,))
                            archived_n += 1
                    applied_detail = f"kept={keep_id} archived={archived_n}"
                elif ptype == "flag_conflict":
                    applied_detail = f"acknowledged_conflict={prop['target_memory_ids']}"
                new_status = "approved"
            else:
                new_status = "rejected"
                applied_detail = "no_memory_change"
            conn.execute(
                "UPDATE memory_proposals SET status = ?, reviewed_at = ? WHERE id = ?",
                (new_status, now, int(proposal_id)),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM memory_proposals WHERE id = ?", (int(proposal_id),)).fetchone()
        audit_meta = {
            "proposal_id": int(proposal_id),
            "proposal_type": prop["proposal_type"],
            "source_turn_id": prop["source_turn_id"],
            "target_memory_ids": prop["target_memory_ids"],
            "confidence": prop["confidence"],
        }
        reg.log_audit(
            "sleep_agent_review",
            "confirm_write",
            audit_meta,
            "allowed_user" if dec == "approve" else "denied",
            "ok",
            scrub_pii(applied_detail),
        )
        return 200, {
            "ok": True,
            "proposal": _row_to_proposal(updated) if updated is not None else prop,
            "audit_logged": True,
        }


def sleep_agent_status(cfg: Config) -> dict[str, Any]:
    """Read-only SleepAgent status helper (never creates memory.db when missing)."""
    enabled = bool(getattr(cfg, "sleep_agent_enabled", False))
    pending = 0
    if cfg.memory_db_path.is_file():
        try:
            with closing(sqlite3.connect(f"file:{cfg.memory_db_path}?mode=ro", uri=True)) as conn:
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_proposals'"
                ).fetchone()
                if has_tbl:
                    pending = int((conn.execute("SELECT COUNT(*) FROM memory_proposals WHERE status = 'pending'").fetchone() or (0,))[0])
        except sqlite3.Error:
            pending = 0
    return {
        "enabled": enabled,
        "idle_minutes": clamp_sleep_idle_minutes(getattr(cfg, "sleep_agent_idle_minutes", 15)),
        "min_confidence": clamp_sleep_min_confidence(getattr(cfg, "sleep_agent_min_confidence", 0.70)),
        "max_proposals": clamp_sleep_max_proposals(getattr(cfg, "sleep_agent_max_proposals", 20)),
        "pending_count": pending,
    }
