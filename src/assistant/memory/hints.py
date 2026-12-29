"""Zero-latency deterministic memory candidate detector (English)."""

from __future__ import annotations

import re

_GREETINGS = frozenset({
    "hi", "hii", "hiii", "hello", "hey", "heya", "yo", "sup",
    "good morning", "good afternoon", "good evening", "good night",
    "thanks", "thank you", "ok", "okay", "bye", "goodbye",
    "how are you", "whats up", "what's up",
})

_QUESTION_START_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|whom|whose|can\s+you|could\s+you|would\s+you|will\s+you|do\s+you|does|did|is|are|am\s+i|should\s+i)\b",
    re.IGNORECASE,
)

_EXPLICIT_REMEMBER_RE = re.compile(
    r"^(?:please\s+)?(?:remember\s+that|don'?t\s+forget\s+that|keep\s+in\s+mind\s+that|note\s+that)\s+(.+)$",
    re.IGNORECASE,
)

_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("study", re.compile(
        r"\b(?:exam|exams|test|midsem|endsem|quiz|viva)\b"
        r"|\bmy\s+(?:assignment|course|syllabus|semester|subject|class)\b"
        r"|\b(?:i\s+am|i'?m)\s+(?:studying|preparing\s+for)\b",
        re.IGNORECASE,
    )),
    ("projects", re.compile(
        r"\b(?:i\s+am|i'?m)\s+(?:working\s+on|building)\b"
        r"|\bmy\s+project\b",
        re.IGNORECASE,
    )),
    ("goals", re.compile(
        r"\bmy\s+(?:goal|target|aim|plan)\b"
        r"|\bi\s+(?:want\s+to\s+become|want\s+to\s+learn|plan\s+to|aim\s+to)\b",
        re.IGNORECASE,
    )),
    ("preferences", re.compile(
        r"\bi\s+(?:prefer|always\s+use|really\s+like|like|love|hate|dislike)\b"
        r"|\bmy\s+fav(?:ou?rite)?\b",
        re.IGNORECASE,
    )),
    ("personal", re.compile(
        r"\b(?:my\s+name\s+is|i\s+live\s+in|i\s+am\s+from|i'?m\s+from|my\s+birthday\s+is)\b",
        re.IGNORECASE,
    )),
)


def _clean_fact(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned.strip(" \t\r\n.,;!-")


def _infer_category(text: str) -> str:
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(text):
            return category
    return "personal"


def detect_memory_candidate(text: str) -> tuple[str, str] | None:
    """Return (category, cleaned_fact) for explicit user facts, else None.

    Pure-Python deterministic check (zero LLM calls, zero latency).
    """
    raw = re.sub(r"\s+", " ", str(text or "").strip())
    if len(raw) < 6 or len(raw) > 280:
        return None
    low = raw.lower().rstrip("!.?,")
    if low in _GREETINGS:
        return None

    m = _EXPLICIT_REMEMBER_RE.match(raw)
    if m is not None:
        fact = _clean_fact(m.group(1))
        return (_infer_category(fact), fact) if len(fact) >= 4 else None

    if raw.endswith("?") or _QUESTION_START_RE.match(raw):
        return None

    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(raw):
            fact = _clean_fact(raw)
            return (category, fact) if len(fact) >= 6 else None
    return None
