"""Deterministic <1ms pure-stdlib complexity scorer for advisory cloud escalation."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

DEFAULT_COMPLEXITY_THRESHOLD = 0.65
MIN_COMPLEXITY_THRESHOLD = 0.30
MAX_COMPLEXITY_THRESHOLD = 0.95

_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\."
    r"(?:py|js|ts|tsx|jsx|mjs|go|rs|cpp|cc|cxx|c|h|hpp|java|kt|sql|yaml|yml|toml|json|css|html|sh)\b"
)
_PY_FRAME_RE = re.compile(r'File\s+"[^"\n]+",\s+line\s+\d+')
_JS_FRAME_RE = re.compile(r"\bat\s+[A-Za-z0-9_$.<>]+\s+\([^)\n]*:\d+(?::\d+)?\)")
_RUST_ERR_RE = re.compile(r"\berror\[E\d+\]")
_CODE_LINE_PREFIXES = (
    "def ", "async def ", "class ", "import ", "from ", "return ", "yield ",
    "function ", "async function ", "const ", "let ", "var ", "export ",
    "SELECT ", "INSERT ", "UPDATE ", "DELETE ", "CREATE TABLE", "ALTER TABLE",
    "#include", "fn ", "pub fn ", "impl ", "func ", "public ", "private ",
)
_RUNTIME_ERRORS = (
    "typeerror:", "attributeerror:", "referenceerror:", "syntaxerror:",
    "runtimeerror:", "keyerror:", "valueerror:", "importerror:",
    "assertionerror:", "zerodivisionerror:", "indexerror:", "nameerror:",
    "nullpointerexception", "segfault", "segmentation fault", "sigsegv",
    "sigabrt", "undefined reference to", "linker command failed",
    "ld returned", "panic:", "borrow checker", "cannot borrow",
    "use after free", "buffer overflow", "memory leak", "stack overflow",
)
_MULTI_FILE_CTX = (
    "across files", "across multiple", "across the codebase", "across modules",
    "across services", "multiple files", "several files", "split into",
    "extract module", "extract into", "modularize", "decouple", "monolith",
    "reorganize", "entire codebase", "whole repo",
)
_ARCH_TERMS = (
    "system architecture", "architectural", "design doc", "trade-off", "tradeoff",
    "distributed", "microservice", "event-driven", "state machine",
    "pipeline design", "high availability", "sharding", "consensus",
    "cqrs", "event sourcing", "end-to-end design", "migration plan",
    "migration strategy", "zero-downtime", "api contract", "scalable system",
    "architecture", "design a ", "architect a ", "architect the ",
)
_CONCURRENCY_TERMS = (
    "deadlock", "race condition", "thread-safe", "thread safety", "mutex",
    "semaphore", "lock-free", "async race", "concurrency bug",
    "event loop blocking", "memory ordering", "data race", "starvation",
    "livelock", "asyncio", "multiprocessing", "contention",
)
_MIGRATION_TERMS = (
    "schema migration", "database migration", "alembic", "rollback strategy",
    "backfill", "zero-downtime migration", "normalize schema",
    "foreign key migration", "partitioning", "composite index",
    "query plan", "explain analyze", "n+1 query", "dead tuple", "vacuum",
)
_PROOF_TERMS = (
    "formal proof", "prove that", "induction proof", "mathematical derivation",
    "derive the", "big-o proof", "amortized analysis", "time complexity proof",
    "invariant proof", "correctness proof", "recurrence relation",
    "eigenvalue", "lagrangian", "gradient derivation", "by contradiction",
    "theorem", "lemma",
)
_AUDIT_TERMS = (
    "security audit", "threat model", "vulnerability", "sql injection",
    "xss", "csrf", "privilege escalation", "cryptograph", "timing attack",
    "ssrf", "auth bypass", "performance audit", "profile bottleneck",
    "memory profiling", "flamegraph", "cache invalidation",
    "latency bottleneck", "root cause analysis", "deep audit",
)
_DEEP_ENG_TERMS = (
    "step-by-step plan", "compare approaches", "evaluate options",
    "backward compatible", "backwards compatible", "breaking change",
    "rollback", "failure mode", "fault tolerance", "idempotenc",
    "rate limiter", "circuit breaker", "distributed lock",
    "consistent hashing", "write-ahead log", "b-tree", "lsm tree",
    "garbage collector", "redesign", "trade-offs", "tradeoffs",
)


def clamp_complexity_threshold(raw: Any, default: float = DEFAULT_COMPLEXITY_THRESHOLD) -> float:
    """Clamp complexity threshold safely to [0.30, 0.95], falling back to default."""
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val != val:  # NaN guard
        return default
    return round(max(MIN_COMPLEXITY_THRESHOLD, min(MAX_COMPLEXITY_THRESHOLD, val)), 4)


@dataclass(frozen=True)
class ComplexityDecision:
    """Structured result from deterministic complexity scoring."""

    tier: str
    score: float
    threshold: float
    reasons: tuple[str, ...]
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "score": self.score,
            "threshold": self.threshold,
            "reasons": list(self.reasons),
            "latency_ms": self.latency_ms,
        }


def _has_any(text_low: str, phrases: tuple[str, ...]) -> bool:
    return any(p in text_low for p in phrases)


def _count_hits(text_low: str, phrases: tuple[str, ...]) -> int:
    return sum(1 for p in phrases if p in text_low)


def _count_code_lines(lines: list[str]) -> tuple[int, int]:
    """Return (fenced_block_count, code_like_line_count) in a single linear pass."""
    fences = 0
    in_fence = False
    code_lines = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            fences += 1
            in_fence = not in_fence
            continue
        if in_fence:
            if stripped:
                code_lines += 1
            continue
        if stripped.startswith(_CODE_LINE_PREFIXES) or (
            line.startswith(("    ", "\t")) and stripped and any(ch in stripped for ch in "()={}:;")
        ):
            code_lines += 1
    return fences // 2, code_lines


def score_turn_complexity(
    message: str,
    *,
    kb_hits: int = 0,
    attached_files: int = 0,
    history_len: int = 0,
    threshold: float = DEFAULT_COMPLEXITY_THRESHOLD,
) -> ComplexityDecision:
    """Score prompt complexity deterministically in <1ms using pure Python stdlib."""
    t0 = time.perf_counter()
    thresh = clamp_complexity_threshold(threshold)
    text = str(message or "")
    text_low = text.lower()
    words = len(text.split())
    score = 0.0
    reasons: list[str] = []

    def _add(weight: float, reason: str = "") -> None:
        nonlocal score
        score += weight
        if reason and reason not in reasons:
            reasons.append(reason)

    lines = text.splitlines()
    fenced_blocks, code_lines = _count_code_lines(lines)
    if fenced_blocks >= 2:
        _add(0.28, "multiple code blocks")
    elif fenced_blocks == 1 and code_lines >= 12:
        _add(0.28, "long code block")
    elif code_lines >= 18:
        _add(0.26, "long code block")
    elif fenced_blocks == 1 and code_lines >= 6:
        _add(0.10, "code block")

    unique_files = len({m.group(0).lower() for m in _FILE_PATH_RE.finditer(text)})
    if unique_files >= 3:
        _add(0.32, "multi-file scope")
    elif unique_files == 2:
        _add(0.20, "multiple files")

    py_frames = len(_PY_FRAME_RE.findall(text))
    js_frames = len(_JS_FRAME_RE.findall(text))
    has_trace = (
        "traceback (most recent call last)" in text_low
        or py_frames >= 2
        or js_frames >= 2
        or bool(_RUST_ERR_RE.search(text))
        or "deadlock detected" in text_low
        or "undefined reference to" in text_low
        or "segmentation fault" in text_low
        or "nullpointerexception" in text_low
    )
    has_err_line = _has_any(text_low, _RUNTIME_ERRORS) or (
        "error: " in text_low and (unique_files >= 1 or fenced_blocks >= 1 or code_lines >= 3)
    )
    if has_trace:
        _add(0.68, "stack trace")
    elif has_err_line and (code_lines >= 2 or unique_files >= 1 or words >= 12):
        _add(0.45, "runtime/compiler error")

    has_refactor = "refactor" in text_low
    if _has_any(text_low, _MULTI_FILE_CTX) and (has_refactor or unique_files >= 1 or "service" in text_low or "module" in text_low):
        _add(0.62, "multi-file refactor")
    elif has_refactor and (unique_files >= 2 or code_lines >= 12):
        _add(0.34, "multi-file refactor")

    arch_hits = _count_hits(text_low, _ARCH_TERMS)
    if arch_hits:
        _add(0.68 if (arch_hits >= 2 and words >= 12) else (0.50 if words >= 12 else 0.30), "architecture design")
    conc_hits = _count_hits(text_low, _CONCURRENCY_TERMS)
    if conc_hits:
        _add(0.68 if (conc_hits >= 2 and words >= 12) else (0.50 if words >= 12 else 0.30), "concurrency/deadlock")
    mig_hits = _count_hits(text_low, _MIGRATION_TERMS)
    if mig_hits:
        _add(0.68 if (mig_hits >= 2 and words >= 12) else (0.50 if words >= 12 else 0.30), "schema migration")
    proof_hits = _count_hits(text_low, _PROOF_TERMS)
    if proof_hits:
        _add(0.68 if (proof_hits >= 2 or words >= 10) else 0.35, "formal proof/derivation")
    audit_hits = _count_hits(text_low, _AUDIT_TERMS)
    if audit_hits:
        _add(0.68 if (audit_hits >= 2 and words >= 12) else (0.50 if words >= 12 else 0.30), "security/perf audit")
    if _has_any(text_low, _DEEP_ENG_TERMS):
        _add(0.28, "multi-step analysis")

    if words >= 120:
        _add(0.24, "long prompt")
    elif words >= 60:
        _add(0.14, "detailed prompt")
    elif words >= 30:
        _add(0.08)

    if attached_files >= 3:
        _add(0.30, "multiple attached files")
    elif attached_files == 2:
        _add(0.20, "2 attached files")
    elif attached_files == 1 and words >= 20:
        _add(0.12, "attached file")

    if kb_hits >= 4 and words >= 25:
        _add(0.18, "heavy KB context")
    elif kb_hits >= 2 and words >= 45:
        _add(0.10, "KB context")

    if history_len >= 12 and words >= 35:
        _add(0.08, "long session context")

    norm = round(max(0.0, min(1.0, score)), 4)
    tier = "cloud_suggested" if norm >= thresh else "local"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return ComplexityDecision(
        tier=tier,
        score=norm,
        threshold=thresh,
        reasons=tuple(reasons),
        latency_ms=latency_ms,
    )
