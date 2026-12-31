"""Expression resolution, tag stripping, reply cleanup, and directive parsing."""

from __future__ import annotations

import re
from typing import Any, Callable

from assistant.life.vibe import build_expression_timeline
from assistant.ui.envelope import (
    ALL_EXPRESSION_NAMES as _ALL_EXPR_NAMES,
    SHOWCASE_EXPRESSIONS as _SHOWCASE_EXPRS,
    detect_expression_showcase as _detect_expr_showcase,
    detect_requested_expression as _detect_req_expr,
    detect_unrigged_body_action as _detect_unrigged_body,
    extract_inline_expression as _extract_inline_expr,
    infer_sentiment_expression as _infer_sentiment_expr,
    join_stream_chunk as _join_stream_chunk,
    resolve_expression as _resolve_expr,
    strip_all_expression_tags as _strip_all_expr_tags,
    strip_expression_tags as _strip_expr_global,
    strip_expression_tags_stream as _strip_expr_stream,
)

EmitFn = Callable[[str, dict[str, Any]], None]

DANCE_FALLBACKS: tuple[str, ...] = ("dance", "hip_hop", "wave_dance", "samba")
GESTURE_ALIASES: dict[str, str] = {
    "idle": "idle", "idle_loop": "idle", "stand": "idle", "breathing": "idle",
    "wave": "wave", "waving": "wave", "wave_hello": "wave", "greeting": "wave", "greet": "wave",
    "wave_both": "wave_both", "waving_both": "wave_both", "double_wave": "wave_both",
    "clap": "clap", "clapping": "clap", "applause": "clap", "applaud": "clap",
    "nod": "nod", "nodding": "nod", "yes": "nod",
    "shake": "shake", "shake_head": "shake", "head_shake": "shake", "shaking": "shake",
    "think": "think", "thinking": "think", "ponder": "think",
    "laugh": "laugh", "laughing": "laugh", "giggle": "laugh", "chuckle": "laugh",
    "shrug": "shrug", "shrugging": "shrug",
    "bow": "bow", "bowing": "bow",
    "salute": "salute", "saluting": "salute",
    "surprised": "surprised", "shock": "surprised", "shocked": "surprised",
    "bashful": "bashful", "shy": "bashful", "blush": "bashful", "blushing": "bashful", "embarrassed": "bashful",
    "facepalm": "facepalm", "face_palm": "facepalm",
    "happy": "happy", "joy": "happy", "joyful": "happy", "excited": "happy",
    "dance": "dance", "dancing": "dance",
    "hip_hop": "hip_hop", "hiphop": "hip_hop",
    "wave_dance": "wave_dance", "wavedance": "wave_dance",
    "samba": "samba",
    "uprock": "uprock", "up_rock": "uprock",
    "breakdance": "breakdance", "break_dance": "breakdance",
    "backflip": "backflip", "back_flip": "backflip",
    "run_flip": "run_flip", "runflip": "run_flip", "running_flip": "run_flip",
    "catwalk": "catwalk", "cat_walk": "catwalk",
    "happy_idle": "happy_idle",
    "arms_crossed": "arms_crossed", "cross_arms": "arms_crossed", "crossed_arms": "arms_crossed",
    "weight_shift": "weight_shift", "shift_weight": "weight_shift",
    "sit": "sit", "seated": "sit", "desk": "sit",
    "walk": "walk", "walking": "walk",
    "talk": "talk", "talking": "talk", "speaking": "talk",
}


def resolve_gesture(name: str | None, available: set[str] | None = None) -> str:
    """Resolve gesture name to its canonical clip stem (clap never aliases to wave)."""
    low = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    canon = GESTURE_ALIASES.get(low, low or "idle")
    if available is not None and canon == "dance" and "dance" not in available:
        for alt in DANCE_FALLBACKS[1:]:
            if alt in available:
                return alt
    return canon


_PARTIAL_INLINE_TAG_RE = re.compile(r"\[[a-z0-9_:| -]{0,48}$", re.IGNORECASE)
_EXPR_BUF_PREFIXES = tuple(sorted({f"{e}_" for e in _ALL_EXPR_NAMES} | {e for e in _ALL_EXPR_NAMES if "_" in e}))

_VOICE_STOP_RE = re.compile(r"^(?:aria[, ]+|please\s+|ok(?:ay)?[, ]+)*(?:stop|quiet|be\s+quiet|hush)[.!?\s]*$", re.IGNORECASE)
_REPLY_EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\U00002600-\U000027BF"
    "\U00002300-\U000023FF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3]+",
    flags=re.UNICODE,
)
_META_LEAK_RE = re.compile(r"\s*\([^)]*(?:no\s+emoji|per\s+your\s+rules|emoji\w*\s+allowed)[^)]*\)", re.IGNORECASE)
_CODE_SPAN_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]*`)")
_UNKNOWN_BRACKET_TAG_RE = re.compile(
    r"(?<!\w)\[[a-z][a-z0-9]*(?:[_ ][a-z][a-z0-9]*){0,2}"
    r"(?:\s*,\s*[a-z][a-z0-9]*(?:[_ ][a-z][a-z0-9]*){0,2}){0,4}\](?!\()"
)


def strip_unregistered_bracket_tags(text: str) -> str:
    """Strip unknown lowercase/snake_case (and comma-separated) stage-direction tags outside code and citations."""
    raw = str(text or "")
    if "[" not in raw:
        return raw
    parts = _CODE_SPAN_SPLIT_RE.split(raw)
    out: list[str] = []
    for idx, seg in enumerate(parts):
        # Odd indices are fenced or inline code blocks — keep verbatim.
        if idx % 2 == 1:
            out.append(seg)
        else:
            cleaned = _UNKNOWN_BRACKET_TAG_RE.sub(" ", seg)
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
            cleaned = re.sub(r"[ \t]+([,.;!?])", r"\1", cleaned)
            out.append(cleaned)
    joined = "".join(out)
    return joined.lstrip(" \t") if not raw[:1].isspace() else joined


def _clean_assistant_reply(text: str) -> str:
    """Silently strip ALL stacked/inline expression tags, unknown stage tags, stray emojis, and meta-rule disclaimers."""
    cleaned = _META_LEAK_RE.sub("", _strip_all_expr_tags(str(text or "")))
    cleaned = strip_unregistered_bracket_tags(cleaned)
    cleaned = _REPLY_EMOJI_RE.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()

_CAMERA_CLOSE_CLAUSE_RE = re.compile(
    r"(?:please\s+)?(?:come\s+closer?(?:\s+to\s+me)?|zoom\s+in|close\s*-?\s*up)",
    re.IGNORECASE,
)
_CAMERA_ROOM_CLAUSE_RE = re.compile(
    r"(?:please\s+)?(?:go\s+back(?:\s+to\s+(?:your|the)\s+spot)?|step\s+back|zoom\s+out|back\s+to\s+(?:the\s+)?room|room\s+view)",
    re.IGNORECASE,
)
_CAMERA_CLOSE_RE = _CAMERA_CLOSE_CLAUSE_RE
_CAMERA_ROOM_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*(?:" + _CAMERA_ROOM_CLAUSE_RE.pattern + r")[.!?\s]*$",
    re.IGNORECASE,
)
_REPEAT_SPEAK_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*"
    r"(?:(?:again|agian|agin)\s+(?:speak|speek)(?:\s+(?:it|that))?"
    r"|(?:speak|speek)(?:\s+(?:it|that|this))?(?:\s+(?:again|agian|agin|aloud|out\s+loud))?"
    r"|say\s+(?:that|it)(?:\s+(?:again|agian|agin))?"
    r"|read\s+(?:it|that)(?:\s+(?:aloud|again|agian|out\s+loud))?"
    r"|repeat(?:\s+(?:that|it))?(?:\s+(?:again|agian))?)[.!?\s]*$",
    re.IGNORECASE,
)
_SPEAK_EXACT_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*"
    r"(speak|speek|say)\b([:\s,]+)(.+?)[.!?\s]*$",
    re.IGNORECASE,
)
_SPEAK_EXACT_MARK_RE = re.compile(r"(?:\b(?:only|just|like|word|aloud|out\s+loud)\b|['\":])", re.IGNORECASE)
_SPEAK_EXACT_GREET_ONLY = frozenset({"hi", "hello", "hey", "yo", "bye", "thanks", "ok", "okay", "gm", "gn"})
_SPEAK_EXACT_BLOCK_START = frozenset({
    "about", "what", "why", "how", "when", "where", "who", "which",
    "something", "anything", "me", "to", "with", "in", "for", "of", "on",
    "if", "whether", "you", "your", "more", "less", "it", "that", "this",
    "again", "agian", "agin", "aloud", "out",
})
_SPEAK_REPLY_CLAUSE_RE = re.compile(
    r"\b(?:read\s+(?:it\s+|that\s+|this\s+)?aloud|"
    r"(?:speak|speek)\s+(?:it|that|this|aloud|out\s+loud)(?:\s+(?:again|agian|agin))?|"
    r"answer\s+out\s+loud|out\s+loud|aloud)\b",
    re.IGNORECASE,
)
_SPEAK_PROMPT_RE = _SPEAK_REPLY_CLAUSE_RE
_TRIVIAL_REPEAT_RE = re.compile(
    r"^(?:i'm\s+(?:already\s+)?right\s+here|right\s+here\b|heading\s+back|"
    r"nothing\s+to\s+repeat|sent\s+\S+\s+back\.|"
    r"okay,\s+cancelled|done,\s+i\s+opened)",
    re.IGNORECASE,
)


def _clean_clause_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.sub(r"^(?:(?:hey|aria|please|ok|okay|and|with|then|also)\b[,:\s-]*|[,:\s-]+)+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:[,:\s-]+|\b(?:and|with|then|also|please)\b)+$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^[,.\s!?]+|[,.\s!?]+$", "", s).strip()
    return s


def _clean_exact_spoken_text(raw_target: str) -> str:
    t = str(raw_target or "").strip().strip('"\'`')
    t = re.sub(r"^(?:only|just|like|the\s+word|word|aloud|out\s+loud)\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:only|just|like|the\s+word|word|aloud|out\s+loud)\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+(?:word|only|aloud|out\s+loud|please|pls)$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+(?:word|only|aloud|out\s+loud|please|pls)$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^[,.\s!?]+|[,.\s!?]+$", "", t).strip().strip('"\'`')
    if not t:
        return ""
    return t[0].upper() + t[1:] if t[0].islower() else t


def parse_turn_directives(text: str) -> dict[str, Any]:
    """Parse composable camera & speak directives from an English user turn."""
    raw = str(text or "").strip()
    camera: str | None = None
    rem = raw
    m_room = _CAMERA_ROOM_CLAUSE_RE.search(rem)
    m_close = _CAMERA_CLOSE_CLAUSE_RE.search(rem)
    if m_room is not None and (m_close is None or m_room.start() <= m_close.start()):
        camera = "room"
        rem = (rem[:m_room.start()] + " " + rem[m_room.end():]).strip()
    elif m_close is not None:
        camera = "closeup"
        rem = (rem[:m_close.start()] + " " + rem[m_close.end():]).strip()
    if camera is not None:
        rem = _clean_clause_text(rem)
    else:
        rem = re.sub(r"\s+", " ", rem).strip()

    speak_mode: str | None = None
    speak_text = ""
    if rem:
        if _REPEAT_SPEAK_RE.match(rem):
            speak_mode = "repeat_last"
            rem = ""
        else:
            m_exact = _SPEAK_EXACT_RE.match(rem)
            if m_exact is not None:
                verb, sep, after = m_exact.group(1).lower(), m_exact.group(2), m_exact.group(3).strip()
                first_tok = (after.split()[0].lower().strip(",:;.!?") if after.split() else "")
                has_mark = bool(_SPEAK_EXACT_MARK_RE.search(sep + after))
                is_bare_greet = (verb == "say" and not has_mark and after.lower().strip(",.!?'\"") in _SPEAK_EXACT_GREET_ONLY)
                if first_tok and first_tok not in _SPEAK_EXACT_BLOCK_START and not is_bare_greet:
                    cand = _clean_exact_spoken_text(after)
                    if cand and len(cand.split()) <= 16:
                        speak_mode = "say_exact"
                        speak_text = cand
                        rem = ""
            if speak_mode is None and _SPEAK_REPLY_CLAUSE_RE.search(rem):
                stripped = _clean_clause_text(_SPEAK_REPLY_CLAUSE_RE.sub(" ", rem))
                if stripped:
                    speak_mode = "speak_reply"
                    rem = stripped
                else:
                    speak_mode = "repeat_last"
                    rem = ""

    return {
        "camera": camera,
        "speak_mode": speak_mode,
        "speak_text": speak_text,
        "remaining_text": rem,
    }


def _find_last_substantive_reply(hist: list[dict[str, Any]]) -> str:
    """Pick the most recent substantive assistant reply, skipping trivial camera/ack lines."""
    asst = [
        str(m.get("content") or "").strip()
        for m in reversed(hist)
        if m.get("role") == "assistant" and str(m.get("content") or "").strip()
    ]
    if not asst:
        return ""
    for txt in asst:
        if not _TRIVIAL_REPEAT_RE.match(txt) and len(txt) > 40:
            return txt
    for txt in asst:
        if not _TRIVIAL_REPEAT_RE.match(txt):
            return txt
    return asst[0]


def _intent_from_directives(text: str, *, is_voice_turn: bool = False) -> dict[str, Any]:
    """Deterministic fallback adapter for route_turn_intent when Ollama is unavailable/mocked."""
    d = parse_turn_directives(text)
    sm = d["speak_mode"] or ("speak_reply" if is_voice_turn else "none")
    cam = d["camera"] or "keep"
    rem = d["remaining_text"]
    if not rem and (cam == "keep" and sm in {"none", "speak_reply"}):
        rem = str(text or "").strip()
    return {
        "speak_mode": sm,
        "say_text": d["speak_text"],
        "camera": cam,
        "move_place": "",
        "move_anchor": "",
        "clean_prompt": rem,
    }


def _detect_camera_intent(text: str) -> str | None:
    return parse_turn_directives(text)["camera"]


def _detect_repeat_speak_intent(text: str) -> bool:
    return parse_turn_directives(text)["speak_mode"] == "repeat_last"


def _detect_speak_with_prompt(text: str) -> bool:
    return parse_turn_directives(text)["speak_mode"] in {"speak_reply", "say_exact"}


def infer_expression(reply_text: str, user_text: str = "") -> str:
    """Deterministic fallback emotion classifier when the LLM omits [expr:...]."""
    rep = str(reply_text or "").strip().lower()
    usr = str(user_text or "").strip().lower()
    if any(w in usr for w in ("tired", "sad", "stuck", "frustrated", "exhausted", "stress", "stressed", "upset", "anxious")) or any(
        w in rep for w in ("i'm here", "take a break", "rest", "tough", "sorry to hear", "don't worry")
    ):
        return "warm_care"
    if any(w in rep for w in ("laugh", "laughing", "giggle", "grin")):
        return "super_happy"
    if any(w in rep for w in ("haha", "lol", "nice try", "gotcha", "challenge", "cheeky", "roast", "boom", "joke", "funny")):
        return "teasing_smirk"
    if any(w in rep for w in ("whoa", "wow", "no way", "oh!", "wait what", "shocked", "surprised")):
        return "surprised"
    if any(w in rep for w in ("hmm", "one sec", "let me think")):
        return "thinking"
    if "?" in rep or any(w in rep for w in ("because", "here's how", "basically", "step ", "means", "first,")):
        return "curious_tilt"
    return _infer_sentiment_expr(reply_text, user_text)

def emit_expression_event(bridge: Any, name: str, emit: EmitFn, *, entity_id: str | None = None) -> dict[str, Any]:
    """Resolve and emit an expression recipe event for the active entity."""
    ent_id = entity_id or bridge.active_entity()["id"]
    resolved = _resolve_expr(name)
    blend = bridge.life.entities.resolve_expression(ent_id, resolved)
    payload = {"name": resolved, "recipe": resolved, "blend": blend}
    emit("expression", payload)
    return payload

def emit_expression_beats(
    bridge: Any,
    reply_text: str,
    emit: EmitFn,
    *,
    user_text: str = "",
    cues: list[dict[str, Any]] | None = None,
    base_expr: str = "soft_smile",
    entity_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build and emit expression_beats for voiced or silent turns."""
    ent_id = entity_id or bridge.active_entity()["id"]
    beats = build_expression_timeline(reply_text, user_text=user_text, cues=cues or [], base_expr=base_expr)
    emit("expression_beats", {"entity_id": ent_id, "beats": beats})
    return beats
