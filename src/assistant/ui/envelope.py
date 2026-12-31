"""Single-pass structured TurnEnvelope schema and incremental streaming parser."""

from __future__ import annotations

import difflib, json, re
from collections.abc import Callable
from typing import Any

CANONICAL_EXPRESSIONS = (
    "neutral", "soft_smile", "happy", "super_happy", "shy", "warm_care",
    "sad", "pout", "angry", "annoyed", "surprised", "confused",
    "thinking", "smug", "sleepy", "deadpan", "wink", "eyes_closed",
)
VALID_EXPRESSIONS = (*CANONICAL_EXPRESSIONS, "teasing_smirk", "curious_tilt")
EXPRESSION_ALIASES: dict[str, str] = {
    "teasing_smirk": "smug", "smirk": "smug", "teasing": "smug",
    "curious_tilt": "confused", "curious": "confused",
    "blush": "shy", "blushing": "shy", "embarrassed": "shy",
    "unimpressed": "annoyed", "irritated": "annoyed",
    "shocked": "surprised", "wow": "surprised",
    "joyful": "super_happy", "excited": "super_happy", "thrilled": "super_happy",
    "tired": "sleepy", "flat": "deadpan", "blank": "deadpan",
    "care": "warm_care", "caring": "warm_care", "warm": "warm_care",
    "smile": "soft_smile", "winking": "wink",
}
ALL_EXPRESSION_NAMES: tuple[str, ...] = tuple(dict.fromkeys((*VALID_EXPRESSIONS, *EXPRESSION_ALIASES.keys())))
VALID_CAMERAS = ("keep", "closeup", "room")
TURN_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expression": {"type": "string", "enum": list(VALID_EXPRESSIONS)},
        "camera": {"type": "string", "enum": list(VALID_CAMERAS)},
        "move_place": {"type": "string"},
        "move_anchor": {"type": "string"},
        "speak": {"type": "boolean"},
        "repeat_last": {"type": "boolean"},
        "reply": {"type": "string"},
    },
    "required": ["expression", "camera", "move_place", "move_anchor", "speak", "repeat_last", "reply"],
    "additionalProperties": False,
}
_EXPR_TOKEN_ALT = "|".join(sorted(ALL_EXPRESSION_NAMES, key=len, reverse=True))
_SNAKE_EXPR_ALT = "|".join(sorted((e for e in ALL_EXPRESSION_NAMES if "_" in e), key=len, reverse=True))
_EXPR_PART = rf"(?:{_EXPR_TOKEN_ALT})(?:_(?:{_EXPR_TOKEN_ALT}))*"
_EXPR_LIST = rf"{_EXPR_PART}(?:\s*\|\s*{_EXPR_PART})*"
_EXPR_TAG_RE = re.compile(
    rf"\s*\[(?:expr\s*:\s*[a-z0-9_-]+(?:\s*\|\s*[a-z0-9_-]+)*|{_EXPR_LIST})\]\s*",
    re.IGNORECASE,
)
_BARE_EXPR_PREFIX_RE = re.compile(
    rf"^\s*(?:(?:{_EXPR_TOKEN_ALT})(?:_(?:{_EXPR_TOKEN_ALT}))+|{_SNAKE_EXPR_ALT})(?:\s*[:—\-]\s*|\s+|$)",
    re.IGNORECASE,
)
_PARTIAL_EXPR_RE = re.compile(r"\[[a-z0-9_:| -]{0,48}$", re.IGNORECASE)
_STR_RES = {k: re.compile(rf'"{k}"\s*:\s*"((?:\\.|[^"\\])*)"') for k in ("expression", "camera", "move_place", "move_anchor")}
_BOOL_RES = {k: re.compile(rf'"{k}"\s*:\s*(true|false)\b', re.IGNORECASE) for k in ("speak", "repeat_last")}
_REPLY_START_RE = re.compile(r'"reply"\s*:\s*"')
_TOOL_KEY_RE = re.compile(r'"tool"\s*:\s*"')
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}

def _resolve_single_expression(name: str | None) -> str | None:
    low = str(name or "").strip().lower()
    if not low:
        return None
    if low in EXPRESSION_ALIASES:
        return EXPRESSION_ALIASES[low]
    if low in CANONICAL_EXPRESSIONS:
        return low
    for part in sorted(ALL_EXPRESSION_NAMES, key=len, reverse=True):
        if "_" in low and part in low:
            return EXPRESSION_ALIASES.get(part, part)
    return None


def resolve_expression(name: str | None) -> str:
    """Resolve canonical expression, alias, or pipe-joined tag to its first valid recipe key."""
    raw = str(name or "").strip().lower()
    if "|" in raw:
        for seg in raw.split("|"):
            if (resolved := _resolve_single_expression(seg)) is not None:
                return resolved
    return _resolve_single_expression(raw) or "soft_smile"

def infer_sentiment_expression(reply_text: str, user_text: str = "") -> str:
    """Lightweight punctuation/keyword sentiment fallback when the LLM omits a mood tag."""
    rep, usr = str(reply_text or "").strip().lower(), str(user_text or "").strip().lower()
    if any(w in usr for w in ("tired", "sad", "stuck", "frustrated", "exhausted", "stress", "stressed", "upset", "anxious", "hurt", "tough")) or any(
        w in rep for w in ("sorry", "tough", "i'm here", "take a break", "don't worry")
    ):
        return "warm_care"
    if any(w in rep for w in ("good night", "sleepy", "yawn", "take a nap", "bedtime", "get some sleep")):
        return "sleepy"
    if any(w in rep for w in ("whoa", "wow", "no way", "shocked", "surprised", "wait what", "oh!", "what?!")):
        return "surprised"
    if any(w in rep for w in ("furious", "unacceptable", "makes me mad", "so angry", "angry")):
        return "angry"
    if any(w in rep for w in ("unimpressed", "eye roll", "annoyed", "seriously?", "come on...")) or re.search(r"\bugh+\b", rep):
        return "annoyed"
    if any(w in rep for w in ("hmph", "not fair", "pout", "meanie", "hmpf")):
        return "pout"
    if any(w in rep for w in ("blush", "embarrass", "flatter", "aww stop", "shy", "stop it you")):
        return "shy"
    if any(w in rep for w in ("wink", "winking", "😉", "just between us", "our little secret")):
        return "wink"
    if any(w in rep for w in ("obviously", "told you so", "easy peasy", "smug", "naturally")):
        return "smug"
    if any(w in rep for w in ("deadpan", "bruh", "cool story", "very funny.")):
        return "deadpan"
    if any(w in rep for w in ("heartbreak", "miss you", "so sad", "unfortunate")):
        return "sad"
    if any(w in rep for w in ("laugh", "laughing", "giggle", "grin", "woohoo", "yay!", "so excited", "thrilled", "awesome!", "amazing!")):
        return "super_happy"
    if any(w in rep for w in ("haha", "lol", "awesome", "glad", "great", "love", "happy", "yay", "perfect")):
        return "happy"
    if any(w in rep for w in ("hmm", "let me think", "one sec")):
        return "thinking"
    if "?" in rep or any(w in rep for w in ("confused", "not sure", "weird", "wait,")):
        return "confused"
    return "soft_smile"

SHOWCASE_EXPRESSIONS: tuple[str, ...] = (
    "happy", "wink", "shy", "pout", "smug", "surprised", "angry", "sleepy", "soft_smile",
)

_SHOWCASE_RE = re.compile(
    r"\b(?:(?:do|show(?:\s+me)?|try|cycle(?:\s+through)?|demonstrate|run|display)\s+(?:all\s+(?:the\s+|your\s+)?|your\s+|different\s+)(?:facial\s+)?(?:expressions?|moods?|feelings?|faces?)"
    r"|express\s+different\s+(?:feelings?|emotions?|moods?|expressions?)"
    r"|all\s+(?:the\s+|your\s+)?(?:facial\s+)?expressions?)\b",
    re.IGNORECASE,
)

def detect_expression_showcase(user_text: str) -> bool:
    """Return True when user asks Aria to cycle/show all or multiple facial expressions."""
    raw = " ".join(str(user_text or "").strip().split())
    return bool(raw and _SHOWCASE_RE.search(raw))

_UNRIGGED_BODY_RE = re.compile(
    r"\b(?:clap(?:ping)?|raise\s+(?:your\s+)?hands?|hands?\s+up|wave(?:\s+at\s+me|\s+hello|\s+hi)?|waving|"
    r"(?:fix|brush|touch|twirl)\s+(?:your\s+)?hair|hug(?:\s+me)?|high[\s-]+five|thumbs?\s+up|cross\s+(?:your\s+)?arms)\b",
    re.IGNORECASE,
)

_GESTURE_STEM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wave_both", re.compile(r"\b(?:wave\s+both(?:\s+hands?)?|double\s+wave)\b", re.IGNORECASE)),
    ("wave_dance", re.compile(r"\bwave[\s-]+dance\b", re.IGNORECASE)),
    ("hip_hop", re.compile(r"\bh[io]?p[\s-]+hop\b", re.IGNORECASE)),
    ("samba", re.compile(r"\bsamba+\b", re.IGNORECASE)),
    ("run_flip", re.compile(r"\brun(?:ning)?[\s-]+flip\b", re.IGNORECASE)),
    ("backflip", re.compile(r"\bback[\s-]*flip\b", re.IGNORECASE)),
    ("breakdance", re.compile(r"\bbreak[\s-]*danc(?:e|ing)\b", re.IGNORECASE)),
    ("uprock", re.compile(r"\bup[\s-]*rock\b", re.IGNORECASE)),
    ("catwalk", re.compile(r"\bcat[\s-]*walk\b", re.IGNORECASE)),
    ("clap", re.compile(r"\b(?:clap(?:ping)?|applau(?:se|d))\b", re.IGNORECASE)),
    ("wave", re.compile(r"\bwav(?:e|ing)\b", re.IGNORECASE)),
    ("shake", re.compile(r"\b(?:shake\s+(?:your\s+)?head|head\s+shake)\b", re.IGNORECASE)),
    ("nod", re.compile(r"\bnod(?:ding)?\b", re.IGNORECASE)),
    ("laugh", re.compile(r"\b(?:laugh(?:ing)?|giggle|chuckle)\b", re.IGNORECASE)),
    ("shrug", re.compile(r"\bshrug(?:ging)?\b", re.IGNORECASE)),
    ("bow", re.compile(r"\bbow(?:ing)?\b", re.IGNORECASE)),
    ("salute", re.compile(r"\bsalut(?:e|ing)\b", re.IGNORECASE)),
    ("facepalm", re.compile(r"\bface[\s-]*palm\b", re.IGNORECASE)),
    ("dance", re.compile(r"\b(?:danc(?:e|ing)|boogie|bust\s+a\s+move)\b", re.IGNORECASE)),
    ("arms_crossed", re.compile(r"\b(?:cross\s+(?:(?:your|the)\s+)?arms|arms?\s+crossed)\b", re.IGNORECASE)),
    ("weight_shift", re.compile(r"\b(?:shift\s+(?:your\s+)?weight|weight\s+shift)\b", re.IGNORECASE)),
    ("bashful", re.compile(r"\b(?:bashful|act\s+shy)\b", re.IGNORECASE)),
    ("hands_up", re.compile(r"\b(?:raise\s+(?:your\s+)?hands?|hands?\s+up)\b", re.IGNORECASE)),
    ("hair", re.compile(r"\b(?:fix|brush|touch|twirl)\s+(?:your\s+)?hair\b", re.IGNORECASE)),
    ("hug", re.compile(r"\bhug(?:\s+me)?\b", re.IGNORECASE)),
    ("high_five", re.compile(r"\bhigh[\s-]+five\b", re.IGNORECASE)),
    ("thumbs_up", re.compile(r"\bthumbs?\s+up\b", re.IGNORECASE)),
)

def match_gesture_stem(user_text: str) -> str | None:
    """Return canonical gesture stem (e.g. 'clap', 'wave') for an unrigged body-action prompt."""
    raw = " ".join(str(user_text or "").strip().split())
    if not raw:
        return None
    for stem, pat in _GESTURE_STEM_PATTERNS:
        if pat.search(raw):
            return stem
    return None

def detect_unrigged_body_action(user_text: str) -> bool:
    """Return True when user explicitly asks for an unrigged arm/hand/hair/hug body gesture."""
    raw = " ".join(str(user_text or "").strip().split())
    return bool(raw and _UNRIGGED_BODY_RE.search(raw))

_REQ_EXPR_MAP: dict[str, str] = {
    "soft smile": "soft_smile", "soft_smile": "soft_smile", "warm smile": "soft_smile", "smile": "soft_smile",
    "super happy": "super_happy", "super_happy": "super_happy", "joyful": "super_happy", "excited": "super_happy", "thrilled": "super_happy",
    "laugh": "super_happy", "laughing": "super_happy", "giggle": "super_happy", "giggling": "super_happy",
    "happy": "happy", "grin": "happy", "grinning": "happy",
    "warm care": "warm_care", "warm_care": "warm_care", "caring": "warm_care", "care": "warm_care",
    "shy": "shy", "blush": "shy", "blushing": "shy", "embarrassed": "shy",
    "sad": "sad", "pout": "pout", "pouting": "pout", "pouty": "pout",
    "angry": "angry", "mad": "angry",
    "annoyed": "annoyed", "unimpressed": "annoyed", "irritated": "annoyed",
    "surprised": "surprised", "shocked": "surprised", "surprise": "surprised",
    "close your eyes": "eyes_closed", "close eyes": "eyes_closed", "shut your eyes": "eyes_closed", "eyes closed": "eyes_closed",
    "confused": "confused", "curious tilt": "confused", "curious_tilt": "confused", "curious": "confused",
    "thinking": "thinking", "think": "thinking",
    "smug": "smug", "teasing smirk": "smug", "teasing_smirk": "smug", "smirk": "smug",
    "sleepy": "sleepy", "tired": "sleepy",
    "deadpan": "deadpan", "blank": "deadpan", "flat": "deadpan", "bored": "deadpan",
    "wink": "wink", "winking": "wink", "close one eye": "wink", "colse one eye": "wink", "one eye": "wink", "close 1 eye": "wink",
}
_REQ_EXPR_ALT = "|".join(sorted((re.escape(k) for k in _REQ_EXPR_MAP), key=len, reverse=True))
_REQ_STANDALONE_RE = re.compile(
    rf"^(?:hey\s+|aria[, ]+|please\s+|pls\s+|ok(?:ay)?[, ]+|now\s+)*(?:a\s+|an\s+)?({_REQ_EXPR_ALT})(?:\s+(?:face|expression|look|mood|please|pls|for\s+me|right\s+now))*[.!?\s]*$",
    re.IGNORECASE,
)
_REQ_DEMO_RE = re.compile(
    rf"^(?:hey\s+|aria[, ]+|please\s+|pls\s+|ok(?:ay)?[, ]+|now\s+)*"
    rf"(?:(?:can|could|will|would)\s+you\s+|try\s+|let'?s\s+see\s+(?:you\s+)?)?"
    rf"(?:show(?:\s+me)?|do|give(?:\s+me)?|make|act|look|be|pull|try|put\s+on|flash|give\s+us|start)\s+"
    rf"(?:me\s+|us\s+)?(?:a\s+|an\s+|your\s+|that\s+|the\s+)?({_REQ_EXPR_ALT})"
    rf"(?:\s+(?:face|expression|look|mood|smile|one|please|pls|for\s+me|right\s+now|like\s+you\s+can))*[.!?\s]*$",
    re.IGNORECASE,
)

_FUZZY_LEAD_RE = re.compile(
    r"^(?:(?:hey|aria|please|pls|ok|okay|now|can|could|will|would|you|let'?s|see|show|me|us|do|give|make|act|look|be|pull|try|put|on|flash|start|a|an|your|that|the)\b[, ]*)+",
    re.IGNORECASE,
)
_FUZZY_TAIL_RE = re.compile(
    r"(?:[, ]*\b(?:face|expression|look|mood|one|please|pls|for\s+me|right\s+now)\b)+$",
    re.IGNORECASE,
)
_REQ_EXPR_KEYS: tuple[str, ...] = tuple(_REQ_EXPR_MAP.keys())
_REQ_EXPR_SHORT_KEYS: tuple[str, ...] = tuple(k for k in _REQ_EXPR_KEYS if len(k) <= 4 and " " not in k)
_FUZZY_SKIP_TOKENS = frozenset({
    "what", "when", "where", "which", "that", "this", "with", "from", "have", "your",
    "about", "hello", "good", "very", "just", "like", "know", "want", "need", "help",
    "code", "file", "test", "plan", "look", "face", "mood", "please", "tell", "explain",
    "make", "show", "give", "some", "more", "time", "okay", "yeah", "stop", "wait",
})

def _fuzzy_match_expression(raw: str) -> str | None:
    """Fallback difflib matcher for 1-2 letter typos on short expression requests (<= 6 words)."""
    words = [w.strip(".,!?;:\"'()") for w in raw.lower().split() if w.strip(".,!?;:\"'()")]
    if not words or len(words) > 6:
        return None
    joined = " ".join(words)
    stripped = _FUZZY_TAIL_RE.sub("", _FUZZY_LEAD_RE.sub("", joined)).strip()
    for cand in dict.fromkeys(c for c in (stripped, joined) if c):
        if len(cand) >= 4:
            hits = difflib.get_close_matches(cand, _REQ_EXPR_KEYS, n=1, cutoff=0.78)
            if hits:
                return _REQ_EXPR_MAP.get(hits[0])
        elif len(cand) == 3 and not re.search(r"[aeiouy]", cand):
            # Allow vowel-less 3-char typo (e.g. "wnk" -> "wink") without matching words like "win"/"ink".
            hits = difflib.get_close_matches(cand, _REQ_EXPR_SHORT_KEYS, n=1, cutoff=0.78)
            if hits:
                return _REQ_EXPR_MAP.get(hits[0])
    return None

def detect_requested_expression(user_text: str) -> str | None:
    """Detect explicit face/expression demo requests (<1ms) and return canonical recipe name or None."""
    raw = " ".join(str(user_text or "").strip().split())
    if not raw or len(raw) > 84:
        return None
    m = _REQ_STANDALONE_RE.match(raw) or _REQ_DEMO_RE.match(raw)
    if m is not None:
        key = m.group(1).strip().lower()
        if key == "think" and raw.lower().strip(".!? ") == "think":
            return None
        return _REQ_EXPR_MAP.get(key)
    if re.search(r"\b(?:close|colse)\s+(?:one|1)\s+eye\b", raw, re.IGNORECASE):
        return "wink"
    if re.search(r"\b(?:can|could)\s+you\s+wink\b", raw, re.IGNORECASE):
        return "wink"
    return _fuzzy_match_expression(raw)

_EXPR_FIND_RE = re.compile(
    rf"\[(?:expr\s*:\s*([a-z0-9_-]+(?:\s*\|\s*[a-z0-9_-]+)*)|({_EXPR_LIST}))\]",
    re.IGNORECASE,
)

_JOIN_CLOSING_PUNCT = frozenset(".,!?;:)]}\"\u201d")


def join_stream_chunk(acc: str, chunk: str) -> str:
    """Join streamed chunks, inserting one space at alphanumeric/closing-punct boundaries."""
    a, c = str(acc or ""), str(chunk or "")
    if not c:
        return a
    if not a:
        return c
    if (a[-1].isalnum() or a[-1] in _JOIN_CLOSING_PUNCT) and c[0].isalnum():
        return f"{a} {c}"
    return f"{a}{c}"


def strip_all_expression_tags(text: str) -> str:
    """Loop-strip ALL stacked/inline [expr:...] / [tag] and leading bare snake_case expression tags."""
    raw = str(text or "")
    prev = None
    while raw and raw != prev:
        prev = raw
        if "[" in raw:
            raw = _EXPR_TAG_RE.sub(" ", raw)
        raw = strip_expression_prefix(raw)
    cleaned = re.sub(r"[ \t]{2,}", " ", raw)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    return cleaned.strip()


def strip_expression_tags_stream(text: str) -> str:
    """Stream-safe tag strip that preserves boundary whitespace between deltas."""
    raw = str(text or "")
    if not raw:
        return ""
    had_edge_ws = raw[0].isspace() or raw[-1].isspace()
    prev = None
    while raw and raw != prev:
        prev = raw
        if "[" in raw:
            raw = _EXPR_TAG_RE.sub(" ", raw)
        if _BARE_EXPR_PREFIX_RE.match(raw):
            raw = strip_expression_prefix(raw)
    cleaned = re.sub(r"[ \t]{2,}", " ", raw)
    cleaned = re.sub(r"[ \t]+([,.;!?])", r"\1", cleaned)
    if not cleaned.strip():
        if not had_edge_ws:
            return ""
        return cleaned if "\n" in cleaned else " "
    return cleaned

def extract_inline_expression(chunk: str) -> tuple[str | None, str]:
    """Extract resolved inline [tag] (first valid in pipe-joined [a|b], last in stacked [a][b]) and strip all tags."""
    raw = str(chunk or "")
    expr: str | None = None
    for m in _EXPR_FIND_RE.finditer(raw):
        tok = (m.group(1) or m.group(2) or "").strip().lower()
        if tok:
            for seg in tok.split("|"):
                if (resolved := _resolve_single_expression(seg)) is not None:
                    expr = resolved
                    break
            else:
                expr = resolve_expression(tok)
    return expr, strip_all_expression_tags(raw)

def strip_expression_prefix(text: str) -> str:
    """Strip leading bracketed [expr] or bare snake_case expression tokens (e.g. sleepy_warm_care)."""
    raw = str(text or "")
    prev = None
    while raw and raw != prev:
        prev = raw
        m_br = _EXPR_TAG_RE.match(raw)
        if m_br and m_br.start() == 0:
            raw = raw[m_br.end():]
            continue
        m_bare = _BARE_EXPR_PREFIX_RE.match(raw)
        if m_bare:
            raw = raw[m_bare.end():]
    return raw

def strip_expression_tags(text: str) -> str:
    """Globally remove any [expr:...] tags and leading bare snake_case expression tokens."""
    raw = str(text or "")
    had_prefix = bool(_BARE_EXPR_PREFIX_RE.match(raw))
    if "[" in raw:
        raw = _EXPR_TAG_RE.sub(" ", raw)
    if "_" in raw:
        raw = strip_expression_prefix(raw)
    return raw.strip() if had_prefix or str(text or "").lstrip().startswith("[") or str(text or "").rstrip().endswith("]") else raw

def default_meta() -> dict[str, Any]:
    return {"expression": "neutral", "camera": "keep", "move_place": "", "move_anchor": "", "speak": False, "repeat_last": False}

def _norm_meta(meta: dict[str, Any]) -> dict[str, Any]:
    raw_expr = str(meta.get("expression") or "neutral").strip().lower()
    expr = raw_expr if raw_expr in VALID_EXPRESSIONS else (EXPRESSION_ALIASES.get(raw_expr) or "neutral")
    cam = str(meta.get("camera") or "keep").strip().lower()
    return {"expression": expr, "camera": cam if cam in VALID_CAMERAS else "keep", "move_place": str(meta.get("move_place") or "").strip().lower(), "move_anchor": str(meta.get("move_anchor") or "").strip().lower(), "speak": bool(meta.get("speak", False)), "repeat_last": bool(meta.get("repeat_last", False))}

def build_envelope_instruction(places: list[dict[str, Any]], active_place_id: str) -> str:
    """Return concise schema guidance listing valid places and anchors for the active world."""
    pids = [str(p.get("id") or "") for p in places if p.get("id")]
    alines = [
        f"{p['id']}{' (current)' if p['id'] == active_place_id else ''}: "
        + ", ".join(str(a["id"]) for a in p.get("anchors") or [] if a.get("id"))
        for p in places if p.get("id") and p.get("anchors")
    ]
    return (
        "Response format: return ONE JSON object matching TurnEnvelope (expression, camera, move_place, move_anchor, speak, repeat_last, reply):\n"
        f"- move_place (valid id or \"\"): {', '.join(pids) or 'home'}\n"
        f"- move_anchor (valid id or \"\"): {' | '.join(alines) or 'desk'}\n"
        "- camera: \"closeup\" (come closer/zoom in), \"room\" (step/go back/zoom out), else \"keep\".\n"
        "- speak: true ONLY if user explicitly asks to speak/say/read aloud/use voice (e.g. \"with voice\", \"speak\", \"say it\"); else false.\n"
        "- repeat_last: true ONLY if user asks to repeat/speak your previous reply (any wording or typo).\n"
        "- reply: natural conversational answer with NO [expr:...] tags inside."
    )

class StreamingEnvelopeParser:
    """Incrementally parses streamed TurnEnvelope JSON (or plain text mocks) live."""
    def __init__(self, on_meta: Callable[[dict[str, Any]], None] | None = None, on_delta: Callable[[str], None] | None = None) -> None:
        self._on_meta, self._on_delta = on_meta, on_delta
        self.mode, self.is_tool_call, self.meta_emitted = "pending", False, False
        self.meta, self._buf, self._tag_tail, self._reply_parts = default_meta(), "", "", []
        self._reply_started = self._reply_done = False; self._reply_pos = 0

    def _emit_meta(self) -> None:
        if self.meta_emitted or self.is_tool_call: return
        self.meta, self.meta_emitted = _norm_meta(self.meta), True
        if self._on_meta is not None: self._on_meta(dict(self.meta))

    def _emit_clean(self, chunk: str, *, flush: bool = False) -> None:
        text, self._tag_tail = self._tag_tail + chunk, ""
        if not text: return
        if not flush and (m := _PARTIAL_EXPR_RE.search(text)) and len(text) - m.start() < 52:
            self._tag_tail, text = text[m.start():], text[:m.start()]
        if clean := strip_expression_tags_stream(text):
            if self._reply_parts and self._reply_parts[-1][-1] in " \t" and clean[0] in " \t":
                clean = clean.lstrip(" \t")
            if clean:
                self._reply_parts.append(clean)
                if self._on_delta is not None: self._on_delta(clean)

    def _scan_meta(self) -> int:
        seen = 0
        for k, pat in _STR_RES.items():
            if (m := pat.search(self._buf)) is not None:
                try: self.meta[k] = json.loads(f'"{m.group(1)}"')
                except json.JSONDecodeError: self.meta[k] = m.group(1)
                seen += 1
        for k, pat in _BOOL_RES.items():
            if (m := pat.search(self._buf)) is not None:
                self.meta[k] = m.group(1).lower() == "true"; seen += 1
        return seen

    def _decode_reply(self) -> None:
        if not self._reply_started:
            if (m := _REPLY_START_RE.search(self._buf)) is None: return
            self._reply_started, self._reply_pos = True, m.end(); self._emit_meta()
        buf, pos, n, out = self._buf, self._reply_pos, len(self._buf), []
        while pos < n and not self._reply_done:
            ch = buf[pos]
            if ch == '"': self._reply_done = True; pos += 1; break
            if ch == "\\":
                if pos + 1 >= n: break
                nxt = buf[pos + 1]
                if nxt in _ESC: out.append(_ESC[nxt]); pos += 2
                elif nxt == "u":
                    if pos + 6 > n: break
                    try: out.append(chr(int(buf[pos + 2:pos + 6], 16)))
                    except ValueError: pass
                    pos += 6
                else: out.append(nxt); pos += 2
            else: out.append(ch); pos += 1
        self._reply_pos = pos
        if out: self._emit_clean("".join(out))

    def feed(self, chunk: str) -> None:
        if not chunk: return
        if self.mode == "pending":
            self._buf += chunk; s = self._buf.lstrip()
            if not s: return
            if s.startswith("{"): self.mode = "json"
            elif s.startswith("```"): self.mode = "raw_fence"; return
            elif s in {"`", "``"}: return
            else: self.mode, raw, self._buf = "plain", self._buf, ""; self._emit_clean(raw); return
        elif self.mode == "raw_fence": self._buf += chunk; return
        elif self.mode == "plain": self._emit_clean(chunk); return
        else: self._buf += chunk
        if self.is_tool_call: return
        if not self._reply_started and _TOOL_KEY_RE.search(self._buf): self.is_tool_call = True; return
        if not self.meta_emitted and self._scan_meta() == 6: self._emit_meta()
        self._decode_reply()

    def finish(self) -> dict[str, Any]:
        if self.mode == "pending" and self._buf and not (s := self._buf.lstrip()).startswith(("{", "```")) and s:
            self.mode = "plain"; self._emit_clean(self._buf, flush=True); self._buf = ""
        elif self.mode == "json" and not self.is_tool_call:
            try:
                parsed = json.loads(self._buf.strip())
                if isinstance(parsed, dict):
                    for k in ("expression", "camera", "move_place", "move_anchor", "speak", "repeat_last"):
                        if k in parsed: self.meta[k] = parsed[k]
                    if not self.meta_emitted: self._emit_meta()
                    if not self._reply_parts and isinstance(parsed.get("reply"), str): self._emit_clean(parsed["reply"], flush=True)
            except json.JSONDecodeError:
                self._scan_meta(); self._emit_meta()
        if self._tag_tail: self._emit_clean("", flush=True)
        return {"mode": self.mode, "is_tool_call": self.is_tool_call, "meta": _norm_meta(self.meta), "reply": "".join(self._reply_parts).strip()}