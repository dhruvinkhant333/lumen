"""Native Ollama tool schemas, per-session PendingActionState, and narrowly-scoped TruthGuard."""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

TRUTH_GUARD_RETRY_NOTE = (
    "You did not call any tool yet. Call the appropriate tool now, "
    "or honestly tell the user nothing has been saved or scheduled yet."
)
TRUTH_GUARD_FALLBACK_REPLY = (
    "I haven't saved or scheduled that yet — give me the exact detail or future time "
    "and I'll queue it for your approval."
)

_CORE_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "set_reminder": {
        "description": "Schedule a persistent reminder minutes from now. Compute minutes from the current local date/time.",
        "parameters": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "Short description of what to remind about."},
                "minutes": {"type": "number", "description": "Positive number of minutes from now until the reminder triggers (0.1 to 10080, up to 7 days)."},
            },
            "required": ["label", "minutes"],
        },
    },
    "list_reminders": {
        "description": "List all pending reminders.",
        "parameters": {"type": "object", "properties": {}},
    },
    "cancel_reminder": {
        "description": "Cancel a pending reminder by numeric id.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "Reminder id to cancel."}},
            "required": ["id"],
        },
    },
    "save_note": {
        "description": "Save a dated Markdown note under data/notes/ (requires user approval).",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short note title."},
                "content": {"type": "string", "description": "Note body content."},
            },
            "required": ["title", "content"],
        },
    },
    "save_memory": {
        "description": "Save a durable user preference, study, project, or decision memory (requires user approval).",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["preferences", "project", "study", "decisions", "history", "tasks"],
                },
                "content": {"type": "string", "description": "Concise durable fact to remember."},
            },
            "required": ["category", "content"],
        },
    },
    "recall_memory": {
        "description": "Search saved long-term memories.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    "delete_memory": {
        "description": "Delete a long-term memory entry by numeric id (requires user approval).",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    "search_knowledge": {
        "description": "Search indexed local project knowledge files.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    "find_files": {
        "description": "Search filenames and small UTF-8 text files inside the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    "system_status": {
        "description": "Report RAM, disk, and GPU status.",
        "parameters": {"type": "object", "properties": {}},
    },
    "git_status": {
        "description": "Report git branch, status, and diff stat.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
    },
}

_ACTION_INTENT_RE = re.compile(
    r"\b(?:remind(?:er|ers)?|alarm|schedule|save\s+(?:a\s+|this\s+|that\s+|the\s+)?(?:note|memory|to\s+memory)|"
    r"take\s+a\s+note|make\s+a\s+note|write\s+(?:a\s+)?note|remember\s+(?:that|this|my)|"
    r"delete\s+(?:the\s+|my\s+)?memory|forget\s+(?:that\s+)?memory|list\s+reminders|cancel\s+reminder|"
    r"find\s+(?:the\s+|a\s+)?file|search\s+(?:my\s+|the\s+)?(?:files|knowledge|project|code|kb)|"
    r"git\s+status|system\s+status|ram\s+usage|disk\s+space|gpu\s+status|vram)\b",
    re.IGNORECASE,
)


def build_ollama_tool_schemas(registry: Any) -> list[dict[str, Any]]:
    """Build compact Ollama function-tool schemas for registered core tools."""
    raw_tools = getattr(registry, "_tools", None)
    if not isinstance(raw_tools, dict):
        return []
    out: list[dict[str, Any]] = []
    for name, spec_def in _CORE_TOOL_SCHEMAS.items():
        if name not in raw_tools:
            continue
        reg_spec = raw_tools[name]
        desc = spec_def["description"] or getattr(reg_spec, "description", "")
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": spec_def["parameters"],
            },
        })
    return out


def should_attach_tools(user_text: str, *, pending_active: bool = False) -> bool:
    """Return True on action-relevant turns or when a multi-turn slot is active."""
    if pending_active:
        return True
    return bool(_ACTION_INTENT_RE.search(str(user_text or "")))


_REMINDER_MENTION_RE = re.compile(r"\b(?:remind\s+me|set\s+(?:a\s+|an\s+|my\s+)?reminder|reminder\s+for|set\s+an?\s+alarm)\b", re.IGNORECASE)
_PAST_DATE_RE = re.compile(r"\b(?:yesterday|last\s+(?:night|week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|\d+\s+(?:mins?|minutes?|hours?|days?)\s+ago)\b", re.IGNORECASE)
_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0, "mon": 0, "munday": 0, "mondy": 0,
    "tuesday": 1, "tue": 1, "tues": 1, "teusday": 1, "tuesdy": 1,
    "wednesday": 2, "wed": 2, "wednsday": 2, "wensday": 2, "wednesdy": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "thursdy": 3, "thrusday": 3,
    "friday": 4, "fri": 4, "frieday": 4, "fridy": 4, "firday": 4,
    "saturday": 5, "sat": 5, "saturdy": 5, "saterday": 5,
    "sunday": 6, "sun": 6, "sundy": 6,
}
_WEEKDAY_ALT = "|".join(sorted(_WEEKDAY_MAP, key=len, reverse=True))
_WEEKDAY_RE = re.compile(rf"\b(?:(next)\s+)?({_WEEKDAY_ALT})\b", re.IGNORECASE)
_FUTURE_TIME_RE = re.compile(
    rf"\b(?:in\s+\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\b|"
    rf"tomorrow\b|tonight\b|noon\b|midnight\b|next\s+(?:week|month|{_WEEKDAY_ALT})\b|(?:on\s+)?(?:{_WEEKDAY_ALT})\b|"
    rf"(?:at\s+)?(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:am|pm)\b|"
    rf"(?:at\s+)?(?:[01]?\d|2[0-3]):[0-5]\d\b)",
    re.IGNORECASE,
)
_REL_DURATION_RE = re.compile(
    r"\bin\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\b",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(
    r"\b(?:at\s+)?(\d{1,2})(?::([0-5]\d))?\s*(am|pm)?\b",
    re.IGNORECASE,
)
_DAYPART_DEFAULT_HOUR = {
    "morning": 9,
    "afternoon": 14,
    "evening": 18,
    "night": 21,
}


def parse_future_minutes(text: str, now: datetime | None = None) -> int | None:
    """Parse common English future-time expressions into positive minutes from now."""
    raw = str(text or "").strip().lower()
    raw = re.sub(r"\b([ap])\.m\.?(?!\w)", r"\1m", raw)
    if not raw or _PAST_DATE_RE.search(raw):
        return None
    cur = now if now is not None else datetime.now()

    m_rel = _REL_DURATION_RE.search(raw)
    if m_rel:
        val = float(m_rel.group(1))
        unit = m_rel.group(2)
        if unit.startswith("s"):
            mins = math.ceil(val / 60.0)
        elif unit.startswith("m"):
            mins = math.ceil(val)
        elif unit.startswith("h"):
            mins = math.ceil(val * 60.0)
        else:
            mins = math.ceil(val * 1440.0)
        return mins if mins >= 1 else None

    day_offset: int | None = None
    weekday_matched = False
    if "tomorrow" in raw:
        day_offset = 1
    elif "today" in raw or "tonight" in raw:
        day_offset = 0
    else:
        wm = _WEEKDAY_RE.search(raw)
        if wm:
            target_wd = _WEEKDAY_MAP[wm.group(2).lower()]
            delta = (target_wd - cur.weekday()) % 7
            if wm.group(1) and delta == 0:
                delta = 7
            day_offset = delta
            weekday_matched = True

    daypart_match = re.search(r"\b(morning|afternoon|evening|night)\b", raw)
    daypart = daypart_match.group(1) if daypart_match else ("night" if "tonight" in raw else None)

    hour: int | None = None
    minute = 0
    if re.search(r"\bnoon\b", raw):
        hour, minute = 12, 0
    elif re.search(r"\bmidnight\b", raw):
        hour, minute = 0, 0
    for cm in ([] if hour is not None else _CLOCK_RE.finditer(raw)):
        h_val = int(cm.group(1))
        m_val = int(cm.group(2) or 0)
        ampm = cm.group(3)
        explicit_at = cm.group(0).lstrip().startswith("at ")
        has_colon = cm.group(2) is not None
        if not (ampm or has_colon or explicit_at):
            continue
        if ampm:
            if not (1 <= h_val <= 12):
                continue
            if ampm == "pm" and h_val != 12:
                h_val += 12
            elif ampm == "am" and h_val == 12:
                h_val = 0
        else:
            if not (0 <= h_val <= 23):
                continue
            if daypart in {"afternoon", "evening", "night"} and 1 <= h_val <= 11:
                h_val += 12
        hour, minute = h_val, m_val
        break

    if hour is None:
        if day_offset is not None and daypart in _DAYPART_DEFAULT_HOUR:
            hour, minute = _DAYPART_DEFAULT_HOUR[daypart], 0
        else:
            return None

    target_date = cur.date() + timedelta(days=day_offset if day_offset is not None else 0)
    target = datetime(target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=cur.tzinfo)
    if target <= cur:
        if weekday_matched:
            target += timedelta(days=7)
        elif day_offset is None or re.search(r"\bmidnight\b", raw):
            target += timedelta(days=1)
        else:
            return None
    mins = int(math.ceil((target - cur).total_seconds() / 60.0))
    return mins if mins >= 1 else None
_CANCEL_SLOT_RE = re.compile(r"^\s*(?:never\s*mind|cancel(?:\s+that|\s+it)?|forget\s+it|skip\s+it|stop|no\s+thanks?)\s*[.!]*\s*$", re.IGNORECASE)
_TITLE_STRIP_RE = re.compile(
    r"\b(?:please|can\s+you|could\s+you|set\s+(?:a\s+|an\s+|my\s+)?reminder(?:\s+for|\s+about|\s+to)?|"
    r"remind\s+me(?:\s+about|\s+to|\s+for)?|i\s+have\s+(?:a\s+|an\s+)?|yesterday|today|last\s+\w+)\b",
    re.IGNORECASE,
)


def _extract_reminder_title(text: str) -> str:
    cleaned = _TITLE_STRIP_RE.sub(" ", str(text or ""))
    cleaned = re.sub(r"[,.;:!?]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" -:")
    return cleaned[:80] if cleaned else "reminder"


class PendingActionState:
    """Thread-safe per-session slot tracker for incomplete multi-turn reminder requests."""

    def __init__(self, ttl_s: float = 300.0) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self._lock = threading.Lock()
        self._slots: dict[str, dict[str, Any]] = {}

    def _evict_expired(self, session_id: str, now: float) -> None:
        entry = self._slots.get(session_id)
        if entry is not None and (now - float(entry.get("created_at", 0.0))) > self.ttl_s:
            self._slots.pop(session_id, None)

    def get(self, session_id: str, *, now: float | None = None) -> dict[str, Any] | None:
        cur = time.monotonic() if now is None else float(now)
        with self._lock:
            self._evict_expired(session_id, cur)
            entry = self._slots.get(session_id)
            return dict(entry) if entry is not None else None

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._slots.pop(session_id, None)

    def ensure_reminder_slot(
        self,
        session_id: str,
        title: str,
        *,
        past_date: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Keep or populate a pending reminder slot (e.g. after a failed set_reminder call)."""
        cur = time.monotonic() if now is None else float(now)
        clean_title = _extract_reminder_title(title) if title else "reminder"
        with self._lock:
            self._evict_expired(session_id, cur)
            existing = self._slots.get(session_id)
            if existing is not None:
                if title and existing.get("title", "reminder") == "reminder":
                    existing["title"] = clean_title
                if past_date:
                    existing["user_time"] = None
                    existing["computed_minutes"] = None
                    existing["past_date"] = True
                existing["updated_at"] = cur
                return dict(existing)
            slot = {
                "action": "set_reminder",
                "title": clean_title,
                "missing": "time",
                "past_date": past_date,
                "user_time": None,
                "computed_minutes": None,
                "created_at": cur,
            }
            self._slots[session_id] = slot
            return dict(slot)

    def observe_user_turn(
        self,
        session_id: str,
        user_text: str,
        *,
        now: float | None = None,
        now_dt: datetime | None = None,
    ) -> dict[str, Any] | None:
        cur = time.monotonic() if now is None else float(now)
        raw = str(user_text or "").strip()
        if not raw:
            return self.get(session_id, now=cur)
        with self._lock:
            self._evict_expired(session_id, cur)
            active = self._slots.get(session_id)
            if active is not None and _CANCEL_SLOT_RE.match(raw):
                self._slots.pop(session_id, None)
                return None
            if active is not None and _FUTURE_TIME_RE.search(raw) and not _PAST_DATE_RE.search(raw):
                active["user_time"] = raw
                active["computed_minutes"] = parse_future_minutes(raw, now=now_dt)
                active["updated_at"] = cur
                return dict(active)
            if _REMINDER_MENTION_RE.search(raw):
                has_past = bool(_PAST_DATE_RE.search(raw))
                has_future = bool(_FUTURE_TIME_RE.search(raw)) and not has_past
                if has_past or not has_future:
                    slot = {
                        "action": "set_reminder",
                        "title": _extract_reminder_title(raw),
                        "missing": "time",
                        "past_date": has_past,
                        "user_time": None,
                        "computed_minutes": None,
                        "created_at": cur,
                    }
                    self._slots[session_id] = slot
                    return dict(slot)
            return dict(active) if active is not None else None

    def format_slot_note(self, session_id: str, *, now: float | None = None) -> str:
        slot = self.get(session_id, now=now)
        if slot is None:
            return ""
        title = slot.get("title") or "reminder"
        user_time = slot.get("user_time")
        if user_time:
            comp_mins = slot.get("computed_minutes")
            mins_hint = f" exact computed minutes: {comp_mins}." if isinstance(comp_mins, int) and comp_mins >= 1 else ""
            return (
                f"Pending reminder slot: title='{title}', user supplied time='{user_time}'.{mins_hint} "
                "Call the set_reminder tool NOW with label and positive minutes from the current local time. "
                "Do NOT claim it is set without calling set_reminder."
            )
        if slot.get("past_date"):
            return (
                f"Pending reminder slot: title='{title}' referenced a past date. "
                "Ask briefly what future date/time they want; do NOT call set_reminder or claim it is set."
            )
        return (
            f"Pending reminder slot: title='{title}' is missing a future time. "
            "Ask briefly when to remind them; do NOT claim it is set yet."
        )


@dataclass(frozen=True)
class TruthVerdict:
    """Result from TruthGuard.check()."""

    blocked: bool
    reason: str = ""
    claimed_action: str | None = None


_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:haven'?t|have\s+not|didn'?t|did\s+not|not|can'?t|cannot|won'?t|will\s+not|unable\s+to|couldn'?t|could\s+not|before\s+i|once\s+i|need\s+to|want\s+me\s+to)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "set_reminder",
        re.compile(
            r"\b(?:i'?ve\s+set(?:\s+up)?\s+(?:(?:the|a|your)\s+reminder|(?:it|that|this)\s+for\b)|"
            r"i\s+set\s+(?:the|a|your)\s+reminder|"
            r"i\s+set\s+(?:it|that|this)\s+for\b|"
            r"setting\s+(?:it|this|that|the\s+reminder|your\s+reminder|a\s+reminder)\s+for\b|"
            r"setting\s+(?:tomorrow|today|tonight|next\s+\w+|this\s+\w+)\b.{0,24}\b(?:for|at)\b|"
            r"(?:the|your)\s+reminder\s+(?:is|has\s+been)\s+set\b|"
            r"reminder\s+set\s+for\b|"
            r"scheduled\s+(?:the|a|your)\s+reminder\b|"
            r"scheduled(?:\s+it|\s+that|\s+this)?\s+for\s+(?:tomorrow|today|tonight|next\s+\w+|\d))",
            re.IGNORECASE,
        ),
    ),
    (
        "save_note",
        re.compile(
            r"\b(?:i'?ve\s+saved\s+(?:the|a|your)\s+note|"
            r"i\s+saved\s+(?:the|a|your)\s+note|"
            r"saved\s+(?:your|the|that)\s+note\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "save_memory",
        re.compile(
            r"\b(?:i'?ve\s+saved\s+(?:that|this|it)\s+to\s+(?:my\s+|your\s+)?memory|"
            r"saved\s+(?:that|this|it)\s+to\s+(?:my\s+|your\s+)?memory|"
            r"added\s+(?:that|this|it)\s+to\s+(?:my\s+|your\s+)?memory)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delete_memory",
        re.compile(
            r"\b(?:i'?ve\s+deleted\s+(?:the|that|your)\s+memory|"
            r"deleted\s+(?:the|that|your)\s+memory\b|"
            r"deleted\s+memory\s*#\d+|"
            r"removed\s+(?:it|that)\s+from\s+(?:my\s+|your\s+)?memory)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "search_knowledge",
        re.compile(
            r"\b(?:i\s+found\s+(?:a|the|your)\s+(?:matching\s+)?file|"
            r"i\s+located\s+(?:the|your)\s+file|"
            r"found\s+(?:it|that)\s+in\s+your\s+project\s+files)\b",
            re.IGNORECASE,
        ),
    ),
)


class TruthGuard:
    """Narrowly-scoped post-check blocking explicit false action/file confirmations."""

    @staticmethod
    def check(reply_text: str, *, tool_called: bool, has_kb_hits: bool) -> TruthVerdict:
        if tool_called:
            return TruthVerdict(blocked=False)
        text = str(reply_text or "").strip()
        if not text:
            return TruthVerdict(blocked=False)
        for action, pattern in _CLAIM_PATTERNS:
            if action == "search_knowledge" and has_kb_hits:
                continue
            for m in pattern.finditer(text):
                prefix = text[max(0, m.start() - 32):m.start()]
                if _NEGATION_PREFIX_RE.search(prefix):
                    continue
                return TruthVerdict(
                    blocked=True,
                    reason=f"Reply claimed '{action}' without executing a matching tool call.",
                    claimed_action=action,
                )
        return TruthVerdict(blocked=False)
