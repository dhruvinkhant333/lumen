"""Offline labeled evaluator for the deterministic <1ms complexity router."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.models.complexity_router import score_turn_complexity  # noqa: E402

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "router_eval_en.json"


def evaluate_fixture(fixture_path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    """Run offline complexity router evaluation and return structured metrics."""
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    cases = list(data.get("cases") or [])
    threshold = float(data.get("threshold", 0.65))
    latencies: list[float] = []
    tp = tn = fp = fn = 0
    errors: list[dict[str, Any]] = []

    for case in cases:
        res = score_turn_complexity(
            str(case.get("message") or ""),
            kb_hits=int(case.get("kb_hits", 0)),
            attached_files=int(case.get("attached_files", 0)),
            history_len=int(case.get("history_len", 0)),
            threshold=threshold,
        )
        latencies.append(res.latency_ms)
        want = str(case.get("label") or "local")
        got = res.tier
        if want == "cloud_suggested" and got == "cloud_suggested":
            tp += 1
        elif want == "local" and got == "local":
            tn += 1
        elif want == "local" and got == "cloud_suggested":
            fp += 1
            errors.append({"id": case.get("id"), "want": want, "got": got, "score": res.score, "reasons": list(res.reasons)})
        else:
            fn += 1
            errors.append({"id": case.get("id"), "want": want, "got": got, "score": res.score, "reasons": list(res.reasons)})

    total = max(1, len(cases))
    local_total = max(1, tn + fp)
    cloud_total = max(1, tp + fn)
    sorted_lat = sorted(latencies) or [0.0]
    p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
    return {
        "total": len(cases),
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / total,
        "false_cloud_rate": fp / local_total,
        "cloud_recall": tp / cloud_total,
        "p95_latency_ms": sorted_lat[p95_idx],
        "max_latency_ms": sorted_lat[-1],
        "errors": errors,
    }


def main() -> int:
    metrics = evaluate_fixture(DEFAULT_FIXTURE)
    print(f"Offline Complexity Router Eval ({metrics['total']} cases, threshold={metrics['threshold']:.2f})")
    print(f"  Accuracy:         {metrics['accuracy'] * 100:.1f}% ({metrics['tp'] + metrics['tn']}/{metrics['total']})")
    print(f"  False-cloud rate: {metrics['false_cloud_rate'] * 100:.1f}% (target <= 10.0%, fp={metrics['fp']})")
    print(f"  Cloud recall:     {metrics['cloud_recall'] * 100:.1f}% (target >= 85.0%, tp={metrics['tp']}/{metrics['tp'] + metrics['fn']})")
    print(f"  p95 latency:      {metrics['p95_latency_ms']:.4f} ms (target < 1.0 ms)")
    print(f"  max latency:      {metrics['max_latency_ms']:.4f} ms")
    if metrics["errors"]:
        print("\nMisclassifications:")
        for e in metrics["errors"]:
            print(f"  - {e['id']}: want={e['want']} got={e['got']} score={e['score']} reasons={e['reasons']}")
    ok = (
        metrics["false_cloud_rate"] <= 0.10
        and metrics["cloud_recall"] >= 0.85
        and metrics["p95_latency_ms"] < 1.0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
