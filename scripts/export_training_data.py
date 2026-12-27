"""Export Aria's curated feedback into clean SFT, DPO, and KTO JSONL datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.memory.store import (  # noqa: E402
    _VALID_EXEMPLAR_CATEGORIES, classify_exemplar_category, contains_sensitive_secret, scrub_pii,
)

DEFAULT_DB = REPO_ROOT / "data" / "memory.db"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "exports"
DEFAULT_SYSTEM = "You are Aria, a sharp, warm, playful close friend speaking naturally in crisp English (or polite feminine Roman-script Hinglish when asked)."


def _norm_key(*parts: str) -> tuple[str, ...]:
    return tuple(" ".join(str(p or "").lower().split()) for p in parts)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def _sft_item(u: str, a: str, meta: dict[str, str]) -> dict[str, Any]:
    return {"messages": [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": u}, {"role": "assistant", "content": a}], "meta": meta}


def export_datasets(db_path: Path, out_dir: Path, entity_id: str = "aria", *, include_history: bool = False, history_limit: int = 80) -> dict[str, Any]:
    """Write aria_sft.jsonl, aria_dpo.jsonl, and aria_kto.jsonl (holdout-excluded, PII-scrubbed)."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")
    eid = entity_id.strip().lower() or "aria"
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    sft_rows: list[dict[str, Any]] = []; dpo_rows: list[dict[str, Any]] = []; kto_rows: list[dict[str, Any]] = []
    seen_sft: set[tuple[str, ...]] = set(); seen_dpo: set[tuple[str, ...]] = set(); seen_kto: set[tuple[str, ...]] = set()
    cat_counts: Counter[str] = Counter(); skipped_holdout = skipped_secret = 0

    try:
        tables = {str(r["name"]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "style_exemplars" in tables:
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(style_exemplars)").fetchall()}
            sel = [
                "lang", "vibe", "user_text", "assistant_reply", "source",
                "rejected_reply" if "rejected_reply" in cols else "'' AS rejected_reply",
                "rating" if "rating" in cols else "source AS rating",
                "category" if "category" in cols else "'' AS category",
                "split" if "split" in cols else "'train' AS split",
            ]
            for r in conn.execute(f"SELECT {', '.join(sel)} FROM style_exemplars WHERE entity_id = ? ORDER BY id ASC", (eid,)).fetchall():
                if str(r["split"] or "train").strip().lower() == "holdout":
                    skipped_holdout += 1; continue
                raw_u, raw_a, raw_rej = str(r["user_text"] or "").strip(), str(r["assistant_reply"] or "").strip(), str(r["rejected_reply"] or "").strip()
                if not raw_u or not raw_a:
                    continue
                if contains_sensitive_secret(raw_u) or contains_sensitive_secret(raw_a) or contains_sensitive_secret(raw_rej):
                    skipped_secret += 1; continue
                u, a, rej = scrub_pii(raw_u), scrub_pii(raw_a), scrub_pii(raw_rej) if raw_rej else ""
                rating, lang, vibe = str(r["rating"] or r["source"] or "upvote").strip().lower(), str(r["lang"] or "en").strip().lower(), str(r["vibe"] or "").strip().lower()
                cat = str(r["category"] or "").strip().lower()
                if cat not in _VALID_EXEMPLAR_CATEGORIES:
                    cat = classify_exemplar_category(vibe, u, a)
                meta = {"rating": rating, "category": cat, "lang": lang, "vibe": vibe}
                if rating in {"upvote", "edit"}:
                    if (sk := _norm_key(u, a)) not in seen_sft:
                        seen_sft.add(sk); sft_rows.append(_sft_item(u, a, meta)); cat_counts[cat] += 1
                    if rating == "edit" and rej and rej != a and (dk := _norm_key(u, a, rej)) not in seen_dpo:
                        seen_dpo.add(dk); dpo_rows.append({"prompt": u, "chosen": a, "rejected": rej, "meta": meta})
                    if (kk := _norm_key(u, a, "true")) not in seen_kto:
                        seen_kto.add(kk); kto_rows.append({"prompt": u, "completion": a, "label": True, "meta": meta})
                elif rating == "downvote":
                    bad = rej or a
                    if (kk := _norm_key(u, bad, "false")) not in seen_kto:
                        seen_kto.add(kk); kto_rows.append({"prompt": u, "completion": bad, "label": False, "meta": meta})
        if include_history and "chat_messages" in tables and history_limit > 0:
            msg_rows = list(reversed(conn.execute("SELECT session_id, role, content FROM chat_messages WHERE entity_id = ? ORDER BY id DESC LIMIT ?", (eid, history_limit * 2)).fetchall()))
            pending_u: tuple[str, str] | None = None
            for r in msg_rows:
                sid, role, txt = str(r["session_id"]), str(r["role"]), str(r["content"]).strip()
                if role == "user":
                    pending_u = (sid, txt)
                elif role == "assistant" and pending_u and pending_u[0] == sid:
                    u_raw = pending_u[1]; pending_u = None
                    if not u_raw or len(txt) < 12 or contains_sensitive_secret(u_raw) or contains_sensitive_secret(txt):
                        continue
                    u, a = scrub_pii(u_raw), scrub_pii(txt)
                    if (sk := _norm_key(u, a)) not in seen_sft:
                        seen_sft.add(sk); cat = classify_exemplar_category("", u, a)
                        sft_rows.append(_sft_item(u, a, {"rating": "history", "category": cat})); cat_counts[cat] += 1
    finally:
        conn.close()

    _write_jsonl(out_dir / "aria_sft.jsonl", sft_rows)
    _write_jsonl(out_dir / "aria_dpo.jsonl", dpo_rows)
    _write_jsonl(out_dir / "aria_kto.jsonl", kto_rows)
    sparse = [c for c in sorted(_VALID_EXEMPLAR_CATEGORIES) if cat_counts.get(c, 0) < 5]
    return {"sft": len(sft_rows), "dpo": len(dpo_rows), "kto": len(kto_rows), "skipped_holdout": skipped_holdout, "skipped_secret": skipped_secret, "categories": dict(cat_counts), "sparse_categories": sparse}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export curated Aria feedback to SFT/DPO/KTO JSONL.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--entity", default="aria")
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--history-limit", type=int, default=80)
    args = parser.parse_args()
    stats = export_datasets(args.db, args.out_dir, entity_id=args.entity, include_history=args.include_history, history_limit=args.history_limit)
    print(f"Exported to {args.out_dir}: SFT={stats['sft']} DPO={stats['dpo']} KTO={stats['kto']} (skipped holdout={stats['skipped_holdout']}, secret={stats['skipped_secret']})")
    print(f"Categories: {stats['categories'] or '{}'}")
    if stats["sparse_categories"]:
        print(f"Warning — sparse categories (<5): {', '.join(stats['sparse_categories'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
