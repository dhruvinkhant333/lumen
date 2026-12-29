"""Ultra-compact sparse-JSON micro-intent router with 0 ms cue gate."""

from __future__ import annotations

import inspect, json, re, time
from collections.abc import Callable
from typing import Any

from assistant.ui import future_world_intents as _fw

_NEGATE_SPEECH_RE = re.compile(
    r"(?:\bdon'?t\s+speak\b|\bdo\s+not\s+speak\b|\bsilently\b)",
    re.IGNORECASE,
)
_TYPED_VOICE_ON_RE = re.compile(
    r"(?:\b(?:keep\s+)?(?:speaking|talking)\s+while\s+i\s+type\b|"
    r"\byou\s+(?:speak|talk)\s*,?\s*i(?:'?ll|\s+will)?\s+type\b|"
    r"\bspeak\s+(?:all\s+)?your\s+replies\b|"
    r"\balways\s+speak(?:\s+back)?\b|"
    r"\bvoice\s+mode\s+on\b)",
    re.IGNORECASE,
)
_TYPED_VOICE_OFF_RE = re.compile(
    r"(?:\bstop\s+speaking(?:\s+replies)?\b|"
    r"\bsilent\s+mode\b|"
    r"\btext[\s-]+only(?:\s+mode)?\b|"
    r"\bvoice\s+mode\s+off\b|"
    r"\bdon'?t\s+speak\s+anymore\b)",
    re.IGNORECASE,
)


def is_speech_negated(text: str) -> bool:
    """Return True if the message explicitly asks Aria NOT to speak."""
    return bool(_NEGATE_SPEECH_RE.search(str(text or "")))


def detect_typed_voice_mode(text: str) -> bool | None:
    """Detect conversational 'you speak, I'll type' mode toggles (True/False/None)."""
    raw = str(text or "").strip()
    if not raw:
        return None
    if _TYPED_VOICE_OFF_RE.search(raw):
        return False
    if _TYPED_VOICE_ON_RE.search(raw):
        return True
    return None
_PURE_CAM_RE = _fw.PURE_CAM_RE
_CHAIR_DESK_RE = _fw.CHAIR_DESK_RE
_BED_LOUNGE_RE = _fw.BED_LOUNGE_RE

SPEAK_MODES = ("none", "speak_reply", "repeat_last", "say_exact")
CAMERA_MODES = ("keep", "closeup", "room")
_SPARSE_SPEAK = {"r": "speak_reply", "p": "repeat_last", "q": "say_exact"}
_SPARSE_CAM = {"in": "closeup", "out": "room"}
_SPARSE_KEYS = frozenset({"s", "q", "c", "pl", "an", "only"})
_FULL_KEYS = frozenset({"speak_mode", "camera", "clean_prompt", "move_place", "move_anchor"})

INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "s": {"type": "string", "enum": ["r", "p", "q"]},
        "q": {"type": "string"},
        "c": {"type": "string", "enum": ["in", "out"]},
        "pl": {"type": "string"},
        "an": {"type": "string"},
        "only": {"type": "boolean"},
    },
    "additionalProperties": False,
}

_SPEECH_CUE_ROOTS = (
    "speak", "speaks", "speaking", "spoken", "speek",
    "say", "says", "saying",
    "voice", "voiced", "voices",
    "aloud", "loud", "loudly",
    "read", "reads", "reading",
    "audio",
    "repeat", "repeats", "repeating",
    "agian", "agin",
    "silent", "silently", "quiet", "quietly", "mute", "muted",
)
_CUE_ROOTS = (*_SPEECH_CUE_ROOTS, *_fw.WORLD_CUE_ROOTS)


def _compile_word_re(words: tuple[str, ...] | set[str]) -> re.Pattern[str]:
    parts = [re.escape(w).replace(r"\ ", r"\s+") for w in sorted(words, key=len, reverse=True) if w]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


_SPEECH_CUE_RE = _compile_word_re(_SPEECH_CUE_ROOTS)
_ALL_CUE_RE = _compile_word_re(_CUE_ROOTS)

_SPEECH_ROUTER_PROMPT = (
    "Output ONLY tiny sparse JSON (omit empty keys, {} if normal chat):\n"
    "s:\"r\"(speak reply)|\"p\"(repeat last reply ONLY if explicitly asked to replay/repeat)|\"q\"(say exact phrase q); only:true(no question left)\n"
    "Negation/trap (\"don't speak\",\"silently\",\"voice recognition\",\"say I have a list\",\"do that again\",\"try again\")->{}\n"
    "Examples:\n"
    "\"explain tuple with voice\"->{\"s\":\"r\"}\n"
    "\"say leo\"->{\"s\":\"q\",\"q\":\"Leo\",\"only\":true}\n"
    "\"speak again\"->{\"s\":\"p\",\"only\":true}\n"
    "\"let's see, you do that again\"->{}"
)
_ROUTER_PROMPT = _fw.WORLD_ROUTER_PROMPT


def _strip_outer_quotes(text: str) -> str:
    s = str(text or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        s = s[1:-1].strip()
    return s


def _collect_ids_and_labels(places: list[Any], anchors: list[Any]) -> tuple[set[str], set[str], set[str]]:
    pids, aids, labels = set(), set(), set()
    for p in places or []:
        if isinstance(p, dict):
            if p.get("id"): pids.add(str(p["id"]).strip().lower())
            if p.get("label"): labels.add(str(p["label"]).strip().lower())
            for a in p.get("anchors") or []:
                if isinstance(a, dict):
                    if a.get("id"): aids.add(str(a["id"]).strip().lower())
                    if a.get("label"): labels.add(str(a["label"]).strip().lower())
        elif isinstance(p, str) and p.strip():
            pids.add(p.strip().lower())
    for a in anchors or []:
        if isinstance(a, dict):
            if a.get("id"): aids.add(str(a["id"]).strip().lower())
            if a.get("label"): labels.add(str(a["label"]).strip().lower())
        elif isinstance(a, str) and a.strip():
            aids.add(a.strip().lower())
    return pids, aids, labels


def _needs_llm_routing(text: str, places: list[Any], anchors: list[Any], *, worlds_3d: bool = True) -> bool:
    """Fast 0 ms cue gate: skip Ollama completely when no command cue appears."""
    raw = str(text or "")
    cue_re = _ALL_CUE_RE if worlds_3d else _SPEECH_CUE_RE
    if cue_re.search(raw):
        return True
    if not worlds_3d:
        return False
    pids, aids, labels = _collect_ids_and_labels(places, anchors)
    toks = pids | aids | labels
    return bool(toks and _compile_word_re(toks).search(raw))


def _empty_intent(clean_prompt: str, is_voice_turn: bool, *, router_used: bool = False) -> dict[str, Any]:
    return {"speak_mode": "speak_reply" if is_voice_turn else "none", "say_text": "", "camera": "keep", "move_place": "", "move_anchor": "", "clean_prompt": clean_prompt, "router_used": router_used}


def _norm_intent(raw: dict[str, Any], user_text: str, place_ids: set[str], anchor_ids: set[str], is_voice_turn: bool) -> dict[str, Any]:
    if not raw or (raw.keys() <= _SPARSE_KEYS):
        sm = _SPARSE_SPEAK.get(str(raw.get("s") or "").strip().lower(), "none")
        say_text = str(raw.get("q") or "").strip() if sm == "say_exact" else ""
        cam = _SPARSE_CAM.get(str(raw.get("c") or "").strip().lower(), "keep")
        mp, ma = str(raw.get("pl") or "").strip().lower(), str(raw.get("an") or "").strip().lower()
        cp = "" if (bool(raw.get("only")) or sm in {"repeat_last", "say_exact"}) else user_text
    else:
        sm = str(raw.get("speak_mode") or "none").strip().lower()
        say_text = str(raw.get("say_text") or "").strip() if sm == "say_exact" else ""
        cam = str(raw.get("camera") or "keep").strip().lower()
        mp, ma = str(raw.get("move_place") or "").strip().lower(), str(raw.get("move_anchor") or "").strip().lower()
        cp = str(raw.get("clean_prompt") if "clean_prompt" in raw else user_text).strip()
    if sm not in SPEAK_MODES or (is_voice_turn and sm == "none"):
        sm = "speak_reply" if is_voice_turn else "none"
    if sm == "say_exact" and not say_text:
        sm = "speak_reply" if is_voice_turn else "none"
    cam = cam if cam in CAMERA_MODES else "keep"
    return {"speak_mode": sm, "say_text": say_text, "camera": cam, "move_place": mp if mp in place_ids else "", "move_anchor": ma if ma in anchor_ids else "", "clean_prompt": cp}


_FAST_REPEAT_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+|can\s+you\s+|could\s+you\s+)*"
    r"(?:repeat(?:\s+(?:that|it|your\s+last(?:\s+(?:reply|message|line))?))?(?:\s+(?:please|again|one\s+more\s+time))?|"
    r"(?:say|speak)\s+(?:it|that)(?:\s+(?:again|agian|agin|out\s+loud|aloud|one\s+more\s+time))?|"
    r"speak(?:\s+(?:again|agian|agin|one\s+more\s+time))|"
    r"read\s+(?:it|that)(?:\s+(?:again|agian|agin|out\s+loud|aloud|one\s+more\s+time))?|"
    r"what\s+did\s+you(?:\s+just)?\s+say|"
    r"one\s+more\s+time|"
    r"again|agian|agin)(?:\s+please)?[.!?\s]*$",
    re.IGNORECASE,
)

_SAY_EXACT_PREFIX_COLON_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+|can\s+you\s+|could\s+you\s+)*"
    r"(?:read|speak|speek|say)(?:\s+(?:this|that|the\s+following)(?:\s+(?:text|message|line|paragraph|quote|passage|note))?)?"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me|with\s+(?:your\s+)?voice))?"
    r"\s*[:\n]+\s*(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_SAY_EXACT_PREFIX_QUOTED_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+|can\s+you\s+|could\s+you\s+)*"
    r"(?:read|speak|speek|say)(?:\s+(?:this|that|only|just|the\s+(?:phrase|line|quote|words?)))?"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me))?"
    r"\s+(?:\"([^\"]+)\"|'([^']+)'|\u201c([^\u201d]+)\u201d|\u2018([^\u2019]+)\u2019)"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me|with\s+(?:your\s+)?voice|please|only))?[.!?\s]*$",
    re.IGNORECASE | re.DOTALL,
)
_SAY_EXACT_SUFFIX_QUOTED_RE = re.compile(
    r"^(?:\"([^\"]+)\"|'([^']+)'|\u201c([^\u201d]+)\u201d|\u2018([^\u2019]+)\u2019)"
    r"(?:[\s,;:\-\u2013\u2014]+)"
    r"(?:please\s+|now\s+|can\s+you\s+|could\s+you\s+|aria[, ]+)*"
    r"(?:speak|speek|read|say)\s+(?:that|this|it)"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me|with\s+(?:your\s+)?voice))?"
    r"(?:\s+(?:please|for\s+me|now))?[.!?\s]*$",
    re.IGNORECASE | re.DOTALL,
)
_SUFFIX_CMD_TAIL_RE = re.compile(
    r"(?:speak|speek|read|say)\s+(?:that|this|it)"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me|with\s+(?:your\s+)?voice))?"
    r"(?:\s+(?:please|for\s+me|now))?[.!\s]*$",
    re.IGNORECASE,
)
_SAY_EXACT_SUFFIX_PASTE_RE = re.compile(
    r"^(.+?)(?:(\n+)|(\s*[\u2014\u2013\-:;,]+\s*)|((?<=[.!])\s+)|\s+)"
    r"(?:please\s+|now\s+|can\s+you\s+|could\s+you\s+|aria[, ]+)*"
    r"(?:(speak|speek|read)\s+(?:that|this|it)|(say)\s+(?:that|this|it))"
    r"(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me|with\s+(?:your\s+)?voice))?"
    r"(?:\s+(?:please|for\s+me|now))?[.!\s]*$",
    re.IGNORECASE | re.DOTALL,
)
_SUFFIX_BLOCK_LAST_WORDS = frozenset({
    "and", "then", "but", "so", "or", "to", "i", "you", "we", "they", "he", "she", "it",
    "me", "us", "let", "let's", "not", "never", "no", "don't", "dont", "didn't", "didnt",
    "won't", "wont", "can't", "cant", "wouldn't", "couldn't", "shouldn't", "do", "does",
    "did", "will", "would", "could", "should", "can", "might", "may", "must", "if",
    "when", "while", "before", "after", "how", "why", "what", "who", "where", "which",
    "please", "also", "just",
})
_PROMPT_START_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+|can\s+you\s+|could\s+you\s+)*"
    r"(?:tell\s+me|explain|describe|summarize|answer|list|compare|help\s+me|give\s+me|write|show\s+me|"
    r"what(?:'s|\s+is|\s+are|\s+was|\s+were|\s+do|\s+does|\s+did)?|why|how|who|when|where|which)\b",
    re.IGNORECASE,
)
_SPEECH_REPLY_MOD_RE = re.compile(
    r"(?:"
    r"(?:(?:and|then|please)\s+)?(?:speak|speek|read|say)\s+(?:it|that|this)(?:\s+(?:out\s+loud|aloud|back(?:\s+to\s+me)?|to\s+me))?"
    r"|\banswer\s+(?:it\s+)?(?:out\s+loud|aloud|by\s+speaking|(?:with|using)\s+(?:your\s+)?voice|in\s+(?:your\s+)?voice)"
    r"|\b(?:speak|answer|reply|respond)\s+your\s+(?:answer|reply|response)(?:\s+(?:out\s+loud|aloud))?"
    r"|\bby\s+speaking(?:\s+(?:out\s+loud|aloud))?"
    r"|\bout\s+loud"
    r"|\baloud"
    r"|\bin\s+(?:your\s+)?voice"
    r")\b",
    re.IGNORECASE,
)
_WITH_VOICE_MOD_RE = re.compile(r"\b(?:with|using)\s+(?:your\s+)?voice\b", re.IGNORECASE)


def _extract_say_exact(text: str) -> str:
    """Extract literal readback text from quoted/pasted say_exact commands without LLM echoing."""
    m = _SAY_EXACT_PREFIX_COLON_RE.match(text)
    if m is not None:
        return _strip_outer_quotes(m.group(1))
    m = _SAY_EXACT_PREFIX_QUOTED_RE.match(text)
    if m is not None:
        return next((g for g in m.groups() if g is not None), "").strip()
    m = _SAY_EXACT_SUFFIX_QUOTED_RE.match(text)
    if m is not None:
        return next((g for g in m.groups() if g is not None), "").strip()
    if not _SUFFIX_CMD_TAIL_RE.search(text[-96:]):
        return ""
    m = _SAY_EXACT_SUFFIX_PASTE_RE.match(text)
    if m is None:
        return ""
    span, sep_nl, sep_punct, sep_sent, verb_sr, _verb_say = m.groups()
    span = span.strip()
    if not span:
        return ""
    if not (sep_nl or sep_punct or sep_sent or verb_sr):
        return ""
    last_tok = span.split()[-1].lower().strip(",:;.!?\"'")
    if last_tok in _SUFFIX_BLOCK_LAST_WORDS:
        return ""
    if not sep_nl and (span.endswith("?") or _PROMPT_START_RE.match(span)):
        return ""
    return _strip_outer_quotes(span)


def _clean_stripped_prompt(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"^(?:[,:;.\-\u2013\u2014]+\s*)+", "", s)
    s = re.sub(r"(?:[,:;\-\u2013\u2014]+|\s+(?:and|then))+\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+([?.!])", r"\1", s)
    s = re.sub(r"^(?:and|then)\s+", "", s, flags=re.IGNORECASE)
    return s.strip()


def _match_speech_reply_fast_path(text: str, *, worlds_3d: bool) -> str | None:
    """Match speech-reply modifiers and return cleaned prompt (or original text if modifier-only)."""
    matched = bool(_SPEECH_REPLY_MOD_RE.search(text))
    # Archived 11B worlds_3d=True router tests assert the LLM router path for "with voice".
    matched_with_voice = (not worlds_3d) and bool(_WITH_VOICE_MOD_RE.search(text))
    if not (matched or matched_with_voice):
        return None
    stripped = _SPEECH_REPLY_MOD_RE.sub(" ", text)
    if not worlds_3d:
        stripped = _WITH_VOICE_MOD_RE.sub(" ", stripped)
    cleaned = _clean_stripped_prompt(stripped)
    return cleaned if cleaned else text


def _fast_path_intent(text: str, is_voice_turn: bool, *, worlds_3d: bool = True) -> dict[str, Any] | None:
    """Resolve unmistakable deterministic intents in <1ms without calling the LLM micro-router."""
    if _FAST_REPEAT_RE.match(text):
        return {"speak_mode": "repeat_last", "say_text": "", "camera": "keep", "move_place": "", "move_anchor": "", "clean_prompt": "", "router_used": False}
    if worlds_3d:
        wh = _fw.match_world_fast_path(text, is_voice_turn)
        if wh is not None:
            return wh
    negated = bool(_NEGATE_SPEECH_RE.search(text))
    world_hit = worlds_3d and bool(_fw.FAST_CAM_OR_PLACE_WORD_RE.search(text))
    if negated:
        if not world_hit:
            return {"speak_mode": "none", "say_text": "", "camera": "keep", "move_place": "", "move_anchor": "", "clean_prompt": text, "router_used": False}
        return None
    if not world_hit:
        say_text = _extract_say_exact(text)
        if say_text:
            return {"speak_mode": "say_exact", "say_text": say_text, "camera": "keep", "move_place": "", "move_anchor": "", "clean_prompt": "", "router_used": False}
        speak_prompt = _match_speech_reply_fast_path(text, worlds_3d=worlds_3d)
        if speak_prompt is not None:
            return {"speak_mode": "speak_reply", "say_text": "", "camera": "keep", "move_place": "", "move_anchor": "", "clean_prompt": speak_prompt, "router_used": False}
    return None


def route_turn_intent(
    ollama: Any, user_text: str, places: list[Any], anchors: list[Any],
    is_voice_turn: bool = False, fallback_fn: Callable[[str], dict[str, Any]] | None = None,
    *, worlds_3d: bool = True,
) -> dict[str, Any]:
    """Classify turn intent via 0 ms cue gate + <1ms fast-path + sparse think=False JSON (1-10 tokens)."""
    text = _strip_outer_quotes(user_text)
    if not text:
        return _empty_intent(text, is_voice_turn, router_used=False)
    fast = _fast_path_intent(text, is_voice_turn, worlds_3d=worlds_3d)
    if fast is not None:
        return fast
    if not _needs_llm_routing(text, places, anchors, worlds_3d=worlds_3d):
        return _empty_intent(text, is_voice_turn, router_used=False)
    place_ids, anchor_ids, _labels = _collect_ids_and_labels(places, anchors) if worlds_3d else (set(), set(), set())
    if worlds_3d:
        ctx_note = f"places:{','.join(sorted(place_ids)) or 'home'} anchors:{','.join(sorted(anchor_ids)) or 'desk'}"
        sys_p = _ROUTER_PROMPT + "\n" + ctx_note
    else:
        sys_p = _SPEECH_ROUTER_PROMPT
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": text}]
    t0, parsed, fb_reason = time.monotonic(), None, ""
    if ollama is not None and hasattr(ollama, "chat"):
        try:
            sig = inspect.signature(ollama.chat).parameters
            kw: dict[str, Any] = {}
            if "think" in sig: kw["think"] = False
            if "temperature" in sig: kw["temperature"] = 0.0
            if "num_predict" in sig: kw["num_predict"] = 28
            if "timeout_s" in sig: kw["timeout_s"] = 12.0
            if "format" in sig: kw["format"] = "json"
            elif "response_format" in sig: kw["response_format"] = "json"
            res = ollama.chat(msgs, **kw)
            raw_c = str(getattr(res, "content", "") or "").strip()
            if not getattr(res, "ok", False):
                fb_reason = str(getattr(res, "error", "") or "ollama returned ok=False")
            elif not raw_c:
                fb_reason = "empty content"
            else:
                cand = json.loads(raw_c)
                if isinstance(cand, dict) and (not cand or bool(cand.keys() & (_SPARSE_KEYS | _FULL_KEYS))):
                    parsed = cand
                else:
                    fb_reason = f"missing intent keys in {raw_c[:80]!r}"
        except Exception as exc:
            fb_reason = f"{type(exc).__name__}: {exc}"
    else:
        fb_reason = "no ollama client"
    if parsed is not None:
        out = _norm_intent(parsed, text, place_ids, anchor_ids, is_voice_turn)
    else:
        print(f"[INTENT-FALLBACK] reason={fb_reason}", flush=True)
        out = _norm_intent(fallback_fn(text), text, place_ids, anchor_ids, is_voice_turn) if fallback_fn else _empty_intent(text, is_voice_turn)
    if _NEGATE_SPEECH_RE.search(text):
        out["speak_mode"] = "none"
        out["say_text"] = ""
    if not worlds_3d:
        out["camera"] = "keep"
        out["move_place"] = ""
        out["move_anchor"] = ""
    elif out["camera"] != "keep" and _PURE_CAM_RE.match(text):
        out["clean_prompt"] = ""
    if worlds_3d and _CHAIR_DESK_RE.search(text) and not _BED_LOUNGE_RE.search(text):
        desk_id = next((a for a in ("study_desk", "desk") if a in anchor_ids), "")
        if desk_id:
            out["move_anchor"] = desk_id
    elif worlds_3d and _BED_LOUNGE_RE.search(text) and not _CHAIR_DESK_RE.search(text):
        bed_id = next((a for a in ("bed", "lounge_spot") if a in anchor_ids), "")
        if bed_id:
            out["move_anchor"] = bed_id
    out["router_used"] = True
    ms = int((time.monotonic() - t0) * 1000.0)
    print(f"[INTENT] speak={out['speak_mode']} camera={out['camera']} place={out['move_place'] or '-'} anchor={out['move_anchor'] or '-'} ({ms}ms)", flush=True)
    return out