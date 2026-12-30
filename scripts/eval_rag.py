#!/usr/bin/env python3
"""Offline English RAG evaluation harness comparing FTS5-only vs Hybrid RRF across similarity floors."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.knowledge.index import KnowledgeIndex  # noqa: E402
from assistant.knowledge.semantic import (  # noqa: E402
    DEFAULT_RRF_K,
    DEFAULT_SIM_FLOOR,
    cosine_scores,
    embed_texts,
    rrf_merge,
    semantic_status,
)

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "rag_eval_en.json"
DEFAULT_FLOORS = (0.25, 0.50, 0.58, 0.62, 0.65, 0.70)


def load_fixture(path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data.get("documents"), list) or not isinstance(data.get("queries"), list):
        raise ValueError("Invalid RAG eval fixture: expected 'documents' and 'queries' lists.")
    return data


def _score_hits(queries: list[dict[str, Any]], search_fn: Any, *, k: int = 3) -> dict[str, Any]:
    pos_total = neg_total = recall_hits = neg_fp = 0
    rr_sum = 0.0
    cat_hits: dict[str, list[int]] = {}
    for q in queries:
        cat = str(q["category"])
        expected = set(q.get("expected_paths") or [])
        hits = search_fn(q["query"], k)
        got_paths = [str(h["path"]) for h in hits[:k]]
        if not expected:
            neg_total += 1
            if got_paths:
                neg_fp += 1
            continue
        pos_total += 1
        cat_hits.setdefault(cat, [0, 0])
        cat_hits[cat][1] += 1
        rank = next((idx for idx, p in enumerate(got_paths, start=1) if p in expected), 0)
        if rank > 0:
            recall_hits += 1
            cat_hits[cat][0] += 1
            rr_sum += 1.0 / rank
    return {
        "positive_queries": pos_total,
        "negative_queries": neg_total,
        "recall_at_3": round(recall_hits / pos_total, 4) if pos_total else 0.0,
        "mrr": round(rr_sum / pos_total, 4) if pos_total else 0.0,
        "negative_fp_rate": round(neg_fp / neg_total, 4) if neg_total else 0.0,
        "negative_fp_count": neg_fp,
        "by_category": {c: f"{h}/{t}" for c, (h, t) in sorted(cat_hits.items())},
    }


def _vector_hits_at_floor(kb: KnowledgeIndex, query: str, q_vec: list[float], floor: float, limit: int = 20) -> list[dict[str, Any]]:
    rows = kb._conn_ok().execute(
        "SELECT path, line_start, line_end, symbol, kind, snippet, vec FROM knowledge_vectors"
    ).fetchall()
    if not rows:
        return []
    sims = cosine_scores(q_vec, [bytes(r["vec"]) for r in rows])
    scored = [(sim, r) for sim, r in zip(sims, rows) if sim >= floor]
    scored.sort(key=lambda pair: -pair[0])
    return [
        {
            "path": r["path"],
            "symbol": r["symbol"],
            "kind": r["kind"],
            "line_start": r["line_start"],
            "line_end": r["line_end"],
            "snippet": r["snippet"],
            "score": round(float(sim), 6),
        }
        for sim, r in scored[:limit]
    ]


def evaluate_fixture(
    fixture_path: Path = DEFAULT_FIXTURE,
    *,
    floors: tuple[float, ...] = DEFAULT_FLOORS,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = 3,
    use_semantic: bool = True,
) -> dict[str, Any]:
    data = load_fixture(fixture_path)
    docs: list[dict[str, str]] = data["documents"]
    queries: list[dict[str, Any]] = data["queries"]

    sem_stat = semantic_status(enabled=use_semantic)
    sem_active = bool(use_semantic and sem_stat["available"])

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "corpus"
        root.mkdir(parents=True)
        for doc in docs:
            target = root / doc["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(doc["content"], encoding="utf-8")

        db_path = Path(tmp) / "knowledge.db"
        with KnowledgeIndex(db_path, [root], semantic_enabled=sem_active) as kb:
            kb.index_path(root)
            fts_metrics = _score_hits(queries, lambda q, lim: kb._fts_search(q, lim), k=top_k)

            vec_results: list[dict[str, Any]] = []
            hybrid_results: list[dict[str, Any]] = []
            if sem_active and kb._vector_count(kb._conn_ok()) > 0:
                q_vecs = embed_texts([q["query"] for q in queries], model_name=kb.semantic_model) or []
                vec_map = {q["query"]: v for q, v in zip(queries, q_vecs)}
                fts_cache = {q["query"]: kb._fts_search(q["query"], max(top_k * 3, 20)) for q in queries}
                for floor in floors:
                    v_metrics = _score_hits(
                        queries,
                        lambda q, lim, fl=floor: _vector_hits_at_floor(kb, q, vec_map[q], fl, limit=lim),
                        k=top_k,
                    )
                    h_metrics = _score_hits(
                        queries,
                        lambda q, lim, fl=floor: rrf_merge(
                            fts_cache[q],
                            _vector_hits_at_floor(kb, q, vec_map[q], fl, limit=max(lim * 3, 20)),
                            k=rrf_k,
                            limit=lim,
                        ),
                        k=top_k,
                    )
                    vec_results.append({"floor": floor, **v_metrics})
                    hybrid_results.append({"floor": floor, **h_metrics})

    return {
        "fixture": str(fixture_path),
        "documents": len(docs),
        "queries": len(queries),
        "semantic": sem_stat,
        "rrf_k": rrf_k,
        "default_sim_floor": DEFAULT_SIM_FLOOR,
        "fts5_only": fts_metrics,
        "vector_only": vec_results,
        "hybrid_rrf": hybrid_results,
    }


def _print_table(report: dict[str, Any]) -> None:
    print(
        f"RAG Eval: {report['documents']} docs, {report['queries']} queries, "
        f"semantic={report['semantic']['backend']} ({report['semantic']['reason']})"
    )
    print(f"Active defaults: DEFAULT_SIM_FLOOR={report['default_sim_floor']}, DEFAULT_RRF_K={report['rrf_k']}")
    print("-" * 82)
    print(f"{'MODE':<18}  {'FLOOR':>5}  {'R@3':>6}  {'MRR':>6}  {'NEG_FP':>8}  BY_CAT")
    print("-" * 82)
    f = report["fts5_only"]
    print(f"{'FTS5-only':<18}  {'n/a':>5}  {f['recall_at_3']:>6.3f}  {f['mrr']:>6.3f}  {f['negative_fp_rate']:>8.3f}  {f['by_category']}")
    for row in report["vector_only"]:
        print(f"{'Vector-only':<18}  {row['floor']:>5.2f}  {row['recall_at_3']:>6.3f}  {row['mrr']:>6.3f}  {row['negative_fp_rate']:>8.3f}  {row['by_category']}")
    for row in report["hybrid_rrf"]:
        print(f"{'Hybrid-RRF':<18}  {row['floor']:>5.2f}  {row['recall_at_3']:>6.3f}  {row['mrr']:>6.3f}  {row['negative_fp_rate']:>8.3f}  {row['by_category']}")
    print("-" * 82)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline English RAG evaluation harness.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    args = parser.parse_args(argv)
    report = evaluate_fixture(args.fixture, rrf_k=args.rrf_k, use_semantic=not args.fts_only)
    print(json.dumps(report, indent=2)) if args.json else _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
