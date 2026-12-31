"""Routing, study-mode, prompt assembly, anti-repetition, anti-question, and history-dedup helpers."""

from __future__ import annotations

import re
from typing import Any

from assistant.cli import build_system_prompt
from assistant.config import Config
from assistant.life.engine import LifeEngine, resolve_anchor_alias
from assistant.ui.expression_policy import _detect_req_expr, _strip_expr_global
from assistant.ui.voice_pipeline import _cfg_with

_LANG_RULES = {
    "en": "Reply in natural English only.",
}

_LANG_INLINE_TAGS = {
    "en": "",
}

STUDY_MODES = ("off", "explore", "quiz", "debug")
_STUDY_MODE_NOTES: dict[str, str] = {
    "explore": "Study mode (Explore): Explain concepts step-by-step from first principles using indexed KB citations when available; keep answers clear and structured.",
    "quiz": "Study mode (Quiz): Ask ONE focused, grounded question at a time from the topic/KB, wait for the user's answer, then grade concisely with the exact correction.",
    "debug": "Study mode (Debug): Diagnose root cause first, cite exact file:line from KB if present, and give minimal verifiable fix steps.",
}


def normalize_study_mode(raw: Any, default: str = "off") -> str:
    """Normalize study_mode to off/explore/quiz/debug."""
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in STUDY_MODES:
            return val
    return default if default in STUDY_MODES else "off"


def build_study_mode_note(mode: Any) -> str:
    """Return the compact transient system note for an active study mode (<= 35 words)."""
    return _STUDY_MODE_NOTES.get(normalize_study_mode(mode), "")


def _norm_lang(raw: Any, default: str = "en") -> str:
    return "en"


def _norm_req_lang(raw: Any, default: str = "en") -> str:
    return "en"


def resolve_reply_language(
    user_text: str,
    requested_lang: str = "en",
    detected_stt_lang: str | None = None,
) -> str:
    """Pure English-only base: always resolves to 'en'."""
    return "en"


def _lang_rule(lang: str) -> str:
    return _LANG_RULES[_norm_lang(lang)]


def _lang_inline_tag(lang: str) -> str:
    return _LANG_INLINE_TAGS[_norm_lang(lang)]


_APP_ALIASES = {"vs code": "vscode", "code": "vscode", "file manager": "files", "explorer": "files", "calc": "calculator"}
_EXPLICIT_OPEN_EN_RE = re.compile(r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+|my\s+)?([a-z][a-z0-9 _-]{1,24})[.!]*$", re.IGNORECASE)


def _detect_entity_intent(text: str, life: LifeEngine) -> tuple[str, str, bool] | None:
    """Detect English summon, portal bring, or portal dismiss commands.

    Returns (action, entity_id, switch_world) where action in {'summon','portal_bring','portal_dismiss'}.
    """
    raw = text.strip()
    if not raw:
        return None
    low = raw.lower()
    ents = life.entities.list_entities()
    def _find_ent(frag: str = "") -> dict[str, Any] | None:
        hay = frag.lower() if frag else low
        for ent in ents:
            for al in ent["aliases"]:
                if re.search(rf"\b{re.escape(al)}\b", hay):
                    return ent
        return None
    # Portal dismiss: "Send Paladin back" / "Dismiss Mochi"
    if re.search(r"\b(?:send|dismiss|put)\b", low) and re.search(r"\b(?:back|home|away|dismiss)\b", low):
        if (ent := _find_ent()) is not None:
            return ("portal_dismiss", ent["id"], False)
    # Portal bring: "Bring Paladin here" / "Bring Mochi through the portal"
    if re.search(r"\b(?:bring|invite|summon)\b.{1,36}\b(?:here|portal|over|in)\b", low):
        if (ent := _find_ent()) is not None:
            return ("portal_bring", ent["id"], False)
    # Direct address/summon: "Hey Paladin ..." / "Paladin help me ..." / "Switch to Paladin"
    m_addr = re.match(r"^(?:hey|hi|yo|ok(?:ay)?|switch\s+to|talk\s+to|call)\s+([a-z0-9_-]+)\b", low)
    if m_addr and (ent := _find_ent(m_addr.group(1))) is not None:
        if ent["id"] != life.active_speaker or m_addr.group(0).startswith(("switch", "talk", "call")):
            stay_here = bool(re.search(r"\bhere\b", low))
            return ("summon", ent["id"], not stay_here)
    first_tok = low.split()[0].strip(",.:!?") if low.split() else ""
    if first_tok and (ent := _find_ent(first_tok)) is not None:
        if ent["id"] != life.active_speaker:
            stay_here = bool(re.search(r"\bhere\b", low))
            return ("summon", ent["id"], not stay_here)
    return None


HISTORY_FETCH_LIMIT = 64
HISTORY_PROMPT_MAX_MESSAGES = 24
HISTORY_EVICT_CHUNK = 8


def build_stable_prompt_history(
    history: list[dict[str, Any]],
    *,
    max_messages: int = HISTORY_PROMPT_MAX_MESSAGES,
    evict_chunk: int = HISTORY_EVICT_CHUNK,
) -> list[dict[str, str]]:
    """Return an append-only, KV-cache-friendly prompt history using chunk-aligned eviction.

    Each message is sanitized independently (no cross-turn retroactive mutation or deletion)
    so Turn N's history prefix matches Turn N+1's byte-for-byte until a full evict_chunk rolls off.
    """
    if not history:
        return []
    if len(history) <= max_messages:
        window = history
    else:
        chunk = max(2, int(evict_chunk))
        drop = ((len(history) - max_messages + chunk - 1) // chunk) * chunk
        window = history[drop:]
    out: list[dict[str, str]] = []
    seen_closers: set[str] = set()
    for item in window:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "")
        if role == "assistant":
            clean = strip_stage_directions(_strip_expr_global(content)).strip() or content.strip()
            sents = [s.strip() for s in _HIST_SENT_SPLIT_RE.split(clean) if s.strip()]
            if len(sents) >= 2:
                tail_key = _norm_hist_key(sents[-1])
                if len(tail_key.split()) >= 3:
                    if tail_key in seen_closers:
                        clean = " ".join(sents[:-1]).strip() or clean
                    else:
                        seen_closers.add(tail_key)
            out.append({"role": "assistant", "content": clean})
        else:
            out.append({"role": role or "user", "content": content})
    return out


def assemble_chat_messages(
    static_sys: str,
    history: list[dict[str, Any]],
    trailing_sys: str,
    user_content: str,
    *,
    max_messages: int = HISTORY_PROMPT_MAX_MESSAGES,
    evict_chunk: int = HISTORY_EVICT_CHUNK,
) -> list[dict[str, str]]:
    """Assemble [static_sys, *append_only_history, trailing_sys, user_content] for maximum KV prefix reuse."""
    stable_hist = build_stable_prompt_history(
        history, max_messages=max_messages, evict_chunk=evict_chunk,
    )
    return [
        {"role": "system", "content": str(static_sys or "").rstrip()},
        *stable_hist,
        {"role": "system", "content": str(trailing_sys or "").strip()},
        {"role": "user", "content": str(user_content or "")},
    ]


def build_prompt_parts(
    static_prefix: str,
    *,
    mem_blk: str = "",
    learn_part: str = "",
    life_part: str = "",
    vibe_part: str = "",
    style_part: str = "",
    anti_rep_part: str = "",
) -> tuple[str, str]:
    """Split system prompt cleanly into byte-stable Static Prefix FIRST and Dynamic Suffix LAST (KV cache friendly)."""
    prefix = str(static_prefix or "").rstrip()
    suffix = "".join(p for p in (mem_blk, learn_part, life_part, vibe_part, style_part, anti_rep_part) if p)
    return prefix, suffix


_DATE_TIME_QUERY_RE = re.compile(
    r"\b(?:time|date|day|clock|today|tomorrow|yesterday|tonight|morning|afternoon|evening|"
    r"calendar|schedule|reminder|year|month|weekend|what'?s\s+the\s+date|o'?clock)\b",
    re.IGNORECASE,
)
_STOP_QUESTIONS_RE = re.compile(
    r"\b(?:stop\s+(?:asking(?:\s+questions)?|questioning(?:\s+me)?)|"
    r"no\s+(?:more\s+)?questions|"
    r"don'?t\s+ask(?:\s+me)?|"
    r"answer\s+only|just\s+(?:tell|answer)\s+me|"
    r"tell\s+me\b[^.?!]{1,60}\bonly\b)\b",
    re.IGNORECASE,
)
_SENT_BOUNDARY_Q_RE = re.compile(r"(?<=[.!?])\s+")

NO_STAGE_DIRECTION_RULE = (
    "Speak directly in first person; NEVER narrate physical actions in third person, asterisks, or brackets "
    '(no "Claps along happily.", "Winks playfully.", "*smiles*", "(waves)", or "[relaxed pose: ...]").'
)

_STAGE_VERB_BASE = (
    r"clap|wink|wave|smile|grin|nod|shrug|laugh|giggle|chuckle|bow|salute|blush|sigh|"
    r"facepalm|pout|smirk|tilt|dance|bounce|jump|stretch|yawn|cheer|beam|blink|squint|"
    r"lean|gaze|glance|twirl|fidget|hug|applaud"
)
_STAGE_VERB_3P = (
    r"claps|winks|waves|smiles|grins|nods|shrugs|laughs|giggles|chuckles|bows|salutes|"
    r"blushes|sighs|facepalms|pouts|smirks|tilts|dances|bounces|jumps|stretches|yawns|"
    r"cheers|beams|blinks|squints|leans|gazes|glances|twirls|fidgets|hugs|applauds"
)
_STAGE_VERB_ANY = rf"(?:{_STAGE_VERB_BASE})(?:s|es|ed|ing)?"
_CODE_SPAN_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]*`)")
_ASTERISK_STAGE_RE = re.compile(
    rf"(?<!\*)\*\s*\(?\s*(?:{_STAGE_VERB_ANY})\b[^*\n]{{0,48}}\)?\s*\*(?!\*)",
    re.IGNORECASE,
)
_PAREN_STAGE_RE = re.compile(
    rf"\(\s*(?:{_STAGE_VERB_ANY})\b[^)\n]{{0,48}}\)",
    re.IGNORECASE,
)
_STAGE_TAIL_WORD = (
    r"(?:along|happily|warmly|playfully|softly|gently|slowly|lightly|cheerfully|"
    r"excitedly|shyly|politely|knowingly|quietly|brightly|widely|proudly|sheepishly|"
    r"awkwardly|eagerly|calmly|nervously|sweetly|fondly|broadly|slightly|briefly|"
    r"emphatically|enthusiastically|sarcastically|teasingly|coyly|bashfully|firmly|"
    r"back|away|hard|big|deeply|tightly|together|once|twice|a\s+bit|a\s+little|"
    r"at\s+(?:you|me|the\s+camera|the\s+screen)|to\s+(?:you|me)|in\s+(?:agreement|approval|sync|rhythm)|"
    r"with\s+(?:a\s+)?(?:smile|grin|wink|nod|laugh|chuckle|sigh|smirk|bow|wave)|"
    r"her\s+(?:head|hands?|shoulders?|eyes?)|my\s+(?:head|hands?|shoulders?|eyes?)|"
    r"(?:head|hands?|shoulders?)|and\s+(?:" + _STAGE_VERB_3P + r"))"
)
_BARE_STAGE_SENT_RE = re.compile(
    rf"^(?:{_STAGE_VERB_3P})(?:\s+{_STAGE_TAIL_WORD}){{0,5}}[.!]*$",
    re.IGNORECASE,
)


_STAGE_BRACKET_CAND_RE = re.compile(r"(?<!\w)\[([^\]\n]{2,160})\](?!\()")
_STAGE_BRACKET_CUE_RE = re.compile(
    r"\b(?:animation|playing|plays|on\s+screen|pose|smirk\w*|smil\w*|grin\w*|salut\w*|"
    r"wav(?:e|es|ed|ing)|clap\w*|bow\w*|shrug\w*|nod\w*|danc\w*|hip[\s_-]*hop|samb\w*|sals\w*|"
    r"crossed\s+arms|arms\s+crossed|cross(?:es|ing)?\s+arms|eyes?\s+widen\w*|tilt\w*|"
    r"blush\w*|wink\w*|laugh\w*|giggl\w*|chuckl\w*|pout\w*|sigh\w*|frown\w*|gaze\w*|"
    r"softly|playfully|warmly|gently|slightly|teas\w*|rhythm|gesture|expression|"
    r"warm_care|soft_smile|super_happy|curious_tilt|teasing_smirk|deadpan|sleepy|shy|"
    r"happy|angry|annoyed|confused|thinking|surprised|bashful|backflip|catwalk|uprock|breakdance)\b",
    re.IGNORECASE,
)
_STAGE_BRACKET_COLON_RE = re.compile(r"^[a-z][a-z0-9_ -]{1,36}:\s*[a-z]", re.IGNORECASE)
_STAGE_BRACKET_SNAKE_RE = re.compile(r"^[a-z]+_[a-z0-9_]+$")


def _is_bracket_stage_direction(inner: str) -> bool:
    s = inner.strip()
    if not s or s[0] in "\"'0123456789":
        return False
    if s.startswith("Project Knowledge") or s.startswith("#"):
        return False
    if re.fullmatch(r"[\d\s,.\-]+", s):
        return False
    if _STAGE_BRACKET_SNAKE_RE.match(s):
        return True
    if _STAGE_BRACKET_COLON_RE.match(s) and _STAGE_BRACKET_CUE_RE.search(s):
        return True
    if s[0].islower() and _STAGE_BRACKET_CUE_RE.search(s) and (":" in s or " " in s):
        return True
    if re.match(r"^(?:playful|warm|gentle|soft|relaxed|subtle|quick|slight|crossed|hip[\s-]*hop|salsa|samba)\b", s, re.IGNORECASE) and _STAGE_BRACKET_CUE_RE.search(s):
        return True
    return False


def strip_stage_directions(text: str) -> str:
    """Strip *action*, (action), bracketed [stage prose], and 3rd-person stage narration outside code spans."""
    raw = str(text or "")
    if not raw.strip():
        return ""
    parts = _CODE_SPAN_SPLIT_RE.split(raw)
    out: list[str] = []
    changed = False
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            out.append(seg)
            continue
        cleaned = _ASTERISK_STAGE_RE.sub(" ", seg)
        cleaned = _PAREN_STAGE_RE.sub(" ", cleaned)
        if "[" in cleaned:
            cleaned = _STAGE_BRACKET_CAND_RE.sub(
                lambda m: " " if _is_bracket_stage_direction(m.group(1)) else m.group(0),
                cleaned,
            )
        if cleaned != seg:
            changed = True
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        # Check sentence-by-sentence for bare 3rd-person narration like "Claps along happily."
        lines_out: list[str] = []
        for line in cleaned.split("\n"):
            l_strip = line.strip()
            if not l_strip:
                lines_out.append("")
                continue
            lead_ws = line[:len(line) - len(line.lstrip(" \t"))]
            trail_ws = line[len(line.rstrip(" \t")):]
            sents = _SENT_BOUNDARY_Q_RE.split(l_strip)
            kept = [s.strip() for s in sents if s.strip() and not _BARE_STAGE_SENT_RE.match(s.strip())]
            if len(kept) != len([s for s in sents if s.strip()]):
                changed = True
                if kept:
                    lines_out.append(lead_ws + " ".join(kept) + trail_ws)
            else:
                lines_out.append(line)
        rebuilt = "\n".join(lines_out)
        if changed:
            rebuilt = re.sub(r"\n{3,}", "\n\n", rebuilt)
            rebuilt = re.sub(r"[ \t]{2,}", " ", rebuilt)
            rebuilt = re.sub(r"[ \t]+([,.;!?])", r"\1", rebuilt)
        out.append(rebuilt)
    joined = "".join(out)
    return joined.strip() if changed else raw.strip()


_OPTIONS_OR_CLARIFY_RE = re.compile(
    r"\b(?:options?|suggest|recommend|should\s+(?:i|we)|which\s+(?:one|is|should)|"
    r"what\s+(?:should|can|could)\s+i|whether\s+to\b.{1,40}\bor\b|"
    r"not\s+sure\s+(?:if|whether|which)\b|torn\s+between|can'?t\s+decide|"
    r"help\s+me\s+(?:choose|decide|pick)|ideas?|brainstorm|trade[\s-]*offs?|"
    r"pros\s+and\s+cons|your\s+(?:advice|take|opinion)|any\s+advice|"
    r"compare|explain|debug|why\s+|how\s+)\b",
    re.IGNORECASE,
)
_TRAILING_FILLER_Q_RE = re.compile(
    r"^(?:what'?s\s+(?:your\s+(?:plan|move)|next|up|new|on\s+your\s+mind|going\s+on)|"
    r"what\s+(?:is\s+your\s+(?:plan|move)|are\s+you\s+(?:up\s+to|working\s+on)|do\s+you\s+feel\s+like|else|about\s+you)|"
    r"how'?s\s+(?:your\s+day|it\s+going|that\s+going|everything|life)|"
    r"how\s+(?:are\s+you|are\s+things|about\s+you|is\s+your\s+day|did\s+it\s+go)|"
    r"did\s+you\s+(?:want\s+to|manage\s+to|figure\s+out|get\s+a\s+chance)|"
    r"anything\s+else|need\s+anything|wanna\s+(?:try|see|do|chat|talk|go)|"
    r"want\s+(?:to\s+(?:chat|talk|see|try|learn\s+more|hear\s+more|dive\s+in|keep\s+going|get\s+started)|me\s+to\s+(?:help|do|show|run))|"
    r"ready\s+to\s+(?:tackle|start|go|dive|jump|get\s+started|move)|shall\s+we\b|fancy\s+a\s+chat)\b",
    re.IGNORECASE,
)
_NON_FILLER_Q_RE = re.compile(
    r"\b(?:which\s+(?:file|one|app|time|day|date|folder|option)|what\s+time|when\s+(?:should|would|do)|"
    r"confirm|proceed|overwrite|delete|remove|cancel|save\s+that|do\s+you\s+mean)\b",
    re.IGNORECASE,
)


def strip_trailing_question_if_forbidden(reply: str, user_text: str) -> str:
    """Strip tacked-on trailing question sentence(s) only when the user explicitly forbade questions."""
    text = str(reply or "").strip()
    if not text or not _STOP_QUESTIONS_RE.search(str(user_text or "")):
        return text
    parts = [p.strip() for p in _SENT_BOUNDARY_Q_RE.split(text) if p.strip()]
    if len(parts) < 2:
        return text
    trimmed = list(parts)
    while len(trimmed) >= 2 and trimmed[-1].endswith("?"):
        trimmed.pop()
    return " ".join(trimmed) if len(trimmed) != len(parts) else text


_CASUAL_Q_ALLOW_STRIP_RE = re.compile(
    r"^(?:what'?s|what\s+(?:are|is|do|did|about)|how'?s|how\s+(?:are|is|about|did)|"
    r"want|wanna|would\s+you|do\s+you|did\s+you|are\s+you|have\s+you|can\s+i|"
    r"shall\s+we|ready|anything|need|fancy|care\s+to)\b",
    re.IGNORECASE,
)


_DANGLING_TAIL_WORDS = frozenset({"and", "or", "but", "to", "with", "for", "of", "the", "a", "an", "in", "on", "at", "that"})
_PHYSICAL_REFUSAL_RE = re.compile(
    r"\b(?:can'?t|cannot|can\s+not|unable\s+to|don'?t|do\s+not)\s+"
    r"(?:physically|actually)\s+(?:do|perform|pull\s+off|execute|clap|wave|dance|bow|salute|backflip|flip|walk|shrug)\b"
    r"|\bdon'?t\s+have\s+a\s+(?:physical\s+)?body\b"
    r"|\bnot\s+(?:able|built)\s+to\s+(?:physically\s+)?(?:do|perform|backflip|flip|clap|wave|dance)\b"
    r"|\bcan'?t\s+(?:do\s+(?:a\s+)?)?backflip\b",
    re.IGNORECASE,
)
_GESTURE_REACTION_LINES: dict[str, str] = {
    "backflip": "Nailed that landing!",
    "run_flip": "Boom, nailed the flip!",
    "clap": "Right there with you!",
    "wave": "Hey there!",
    "wave_both": "Hey, big wave for you!",
    "salute": "Aye aye, reporting in!",
    "bow": "At your service!",
    "shrug": "Beats me!",
    "nod": "Got it!",
    "shake": "Nope, not that one.",
    "laugh": "Haha, good one!",
    "bashful": "Aww, stop it.",
    "arms_crossed": "Standing my ground.",
    "dance": "Feeling the beat!",
    "hip_hop": "Dropping some moves!",
    "samba": "Bringing the samba vibes!",
    "wave_dance": "Surfing that beat!",
    "uprock": "Stepping into the groove!",
    "breakdance": "Spinning it out!",
    "catwalk": "Owning the walk!",
    "facepalm": "Oof, classic.",
    "happy": "Loving that energy!",
    "surprised": "Whoa, did not see that coming!",
}


def guard_explicit_gesture_refusal(reply: str, explicit_gesture: str | None) -> str:
    """Replace contradictory physical-inability refusals ONLY when an explicit gesture actually played."""
    text = str(reply or "").strip()
    gest = str(explicit_gesture or "").strip().lower()
    if not text or not gest:
        return text
    if _PHYSICAL_REFUSAL_RE.search(text):
        return _GESTURE_REACTION_LINES.get(gest, "There you go!")
    return text


def strip_trailing_filler_question(
    reply: str,
    user_text: str,
    *,
    pending_confirm: bool = False,
) -> str:
    """Drop tacked-on multi-sentence filler questions on casual/command turns unless advice/clarification applies."""
    text = str(reply or "").strip()
    if not text or pending_confirm or "```" in text:
        return text
    usr = str(user_text or "").strip()
    if _STOP_QUESTIONS_RE.search(usr):
        return strip_trailing_question_if_forbidden(text, usr)
    if _CLARIFY_EXEMPT_RE.search(usr) or _OPTIONS_OR_CLARIFY_RE.search(usr):
        return text
    parts = [p.strip() for p in _SENT_BOUNDARY_Q_RE.split(text) if p.strip()]
    if len(parts) < 2:
        return text
    user_asked_question = "?" in usr
    trimmed = list(parts)
    while len(trimmed) >= 2 and trimmed[-1].endswith("?"):
        tail = trimmed[-1].strip()
        if _NON_FILLER_Q_RE.search(tail):
            break
        is_filler = bool(_TRAILING_FILLER_Q_RE.search(tail))
        is_casual_tackon = (
            not user_asked_question
            and "\u2014" not in tail
            and bool(_CASUAL_Q_ALLOW_STRIP_RE.search(tail))
        )
        if is_filler or is_casual_tackon:
            prev_words = trimmed[-2].rstrip(".!?,;:").split()
            if prev_words and prev_words[-1].lower() in _DANGLING_TAIL_WORDS:
                break
            trimmed.pop()
        else:
            break
    if not trimmed or len(trimmed) == len(parts):
        return text
    return " ".join(trimmed).strip() or text


def needs_datetime_grounding(user_text: str) -> bool:
    """Return True only when the user turn references time, dates, days, or scheduling."""
    return bool(_DATE_TIME_QUERY_RE.search(str(user_text or "")))


_ANTI_QUESTION_DIRECTIVE = "Keep the reply as a short, natural statement ending with a plain period."
_GREETING_EXEMPT_RE = re.compile(
    r"^(?:hi+|hello+|hey+|heya|yo|sup|good\s+(?:morning|afternoon|evening|night))"
    r"(?:[,\s]+(?:aria|paladin|mochi|there|friend))?[!.\s]*$",
    re.IGNORECASE,
)
_CLARIFY_EXEMPT_RE = re.compile(
    r"\b(?:remind(?:er)?|schedule|alarm)\b.{0,50}\b(?:yesterday|last\s+(?:week|month|year|night)|ago)\b"
    r"|\b(?:yesterday|last\s+(?:week|month|year|night))\b.{0,50}\b(?:remind(?:er)?|schedule|alarm)\b"
    r"|^(?:what|who|where)\s+(?:are|is|were|was)\s+(?:they|them|he|she|it|that|this|those|these)\b"
    r"|^(?:what\s+happened\s+to\s+(?:it|them|him|her|that|this)|what\s+about\s+(?:them|him|her|it))\b",
    re.IGNORECASE,
)


def build_anti_question_note(history: list[dict[str, Any]], user_text: str = "") -> str:
    """Emit a brief natural statement cue on stop-request, prior assistant '?', or short non-greeting turns."""
    raw = str(user_text or "").strip()
    if _STOP_QUESTIONS_RE.search(raw):
        return _ANTI_QUESTION_DIRECTIVE
    if raw and (_GREETING_EXEMPT_RE.match(raw) or _CLARIFY_EXEMPT_RE.search(raw)):
        return ""
    assts = [_strip_expr_global(str(m.get("content") or "")).strip() for m in reversed(history or []) if str(m.get("role") or "").lower() == "assistant"]
    if assts and assts[0].endswith("?"):
        return _ANTI_QUESTION_DIRECTIVE
    if raw and "?" not in raw and len(raw.split()) <= 4:
        return _ANTI_QUESTION_DIRECTIVE
    return ""


def format_local_datetime_note(now_dt: Any | None = None) -> str:
    """Return an explicit grounded local date/time line so the LLM never hallucinates dates."""
    from datetime import datetime as _dt
    dt = now_dt if now_dt is not None else _dt.now()
    date_part = f"{dt.strftime('%A')}, {dt.strftime('%B')} {dt.day}, {dt.year}"
    time_part = dt.strftime("%I:%M %p").lstrip("0")
    return (
        f"Current exact local date and time: {date_part}, {time_part} "
        "(use this exact date/time whenever asked; never invent a date or time)."
    )


def _entity_system_prompt(cfg: Config, entity: dict[str, Any], *, lang: str | None = None) -> str:
    """Build a persona-safe system prompt tailored to the active entity (English-clean when lang='en')."""
    if entity["id"] == "aria":
        return build_system_prompt(cfg, lang=lang)
    if entity["kind"] == "pet":
        return (
            f"You are {entity['name']}, a playful companion pet ({entity['persona']}). "
            "Respond in 1 tiny affectionate line (max ~15 words). Never write code, lists, or system actions."
        )
    ent_cfg = _cfg_with(
        cfg,
        persona_name=entity["name"],
        persona_gender=entity.get("gender") or "neutral",
        persona_tone=entity["persona"],
    )
    return build_system_prompt(ent_cfg, lang=lang)


def _detect_explicit_app_request(text: str, apps_map: dict[str, list[str]]) -> tuple[str, dict[str, Any]] | None:
    raw = text.strip()
    if not raw or "?" in raw:
        return None
    m = _EXPLICIT_OPEN_EN_RE.match(raw)
    if m is None:
        return None
    target = " ".join(m.group(1).strip().lower().split())
    target = _APP_ALIASES.get(target, target)
    return ("open_app", {"app": target}) if target in apps_map else None


_PLACE_GO_EN_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)?"
    r"(?:let'?s\s+go(?:\s+back)?\s+(?:to\s+)?(?:the\s+|your\s+|my\s+)?|"
    r"go(?:\s+back)?\s+(?:to\s+)?(?:the\s+|your\s+|my\s+)?|"
    r"switch(?:\s+scene|\s+world|\s+place)?\s+to\s+(?:the\s+|your\s+|my\s+)?|"
    r"move(?:\s+over)?\s+to\s+(?:the\s+|your\s+|my\s+)?|"
    r"take\s+me\s+to\s+(?:the\s+|your\s+|my\s+)?|"
    r"head\s+(?:over\s+)?to\s+(?:the\s+|your\s+|my\s+)?|"
    r"sit\s+(?:at|on|by)\s+(?:the\s+|your\s+|my\s+)?|"
    r"stand\s+(?:at|on|by)\s+(?:the\s+|your\s+|my\s+)?|"
    r"relax\s+(?:at|on|by)\s+(?:the\s+|your\s+|my\s+)?|"
    r"lie\s+(?:down\s+)?on\s+(?:the\s+|your\s+|my\s+)?)"
    r"([a-z0-9][a-z0-9 _-]{1,36}?)[.!]*$",
    re.IGNORECASE,
)
_ANCHOR_ALIASES = {
    "lounge": "bed", "lounge spot": "bed", "couch": "bed", "sofa": "bed",
    "study": "desk", "study desk": "desk", "study table": "desk", "table": "desk",
    "chair": "desk",
}
_FILLER_LEAD_RE = re.compile(r"^(?:(?:to|the|my|your)\s+)+", re.IGNORECASE)


def _match_anchor(target: str, anchors: list[dict[str, Any]]) -> dict[str, Any] | None:
    t = _FILLER_LEAD_RE.sub("", " ".join(target.lower().replace("_", " ").split())).strip()
    if not t:
        return None
    hit = resolve_anchor_alias(t, anchors)
    if hit is not None:
        return hit
    t_alias = _ANCHOR_ALIASES.get(t, t)
    for a in anchors:
        aid = a["id"].lower().replace("_", " ")
        lbl = a["label"].lower().replace("_", " ")
        if t in (aid, lbl) or t_alias in (aid, lbl) or (len(t) >= 3 and t in lbl.split()):
            return a
    return None


def _detect_explicit_place_request(text: str, life: LifeEngine) -> tuple[str, dict[str, Any]] | None:
    raw = text.strip()
    if not raw or "?" in raw:
        return None
    m = _PLACE_GO_EN_RE.match(raw)
    if m is None:
        return None
    target = " ".join(m.group(1).strip().lower().replace("_", " ").split())
    if not target:
        return None
    if target in {"auto", "auto routine", "routine", "life routine"}:
        return ("move_place", {"place": "auto"})
    places = life.list_places()
    # Match exact place id/label first
    for p in places:
        pid = p["id"].lower()
        lbl = p["label"].lower()
        if target == pid.replace("_", " ") or target == lbl or target == pid:
            return ("move_place", {"place": p["id"]})
    # Match anchor in active place first, then any other place
    cur_pid = life.snapshot().get("place_id")
    ordered = sorted(places, key=lambda p: 0 if p["id"] == cur_pid else 1)
    for p in ordered:
        hit = _match_anchor(target, p.get("anchors", []))
        if hit is not None:
            return ("move_place", {"place": p["id"], "anchor": hit["id"]})
    return None


def _short_voice_tool_reply(name: str, args: dict[str, Any], tres: dict[str, Any], lang: str = "en") -> str:
    status = str(tres.get("status", "ok" if tres.get("ok") else "error"))
    if status == "denied":
        return "Okay, cancelled."
    if not tres.get("ok"):
        err = str(tres.get("error") or status).strip()
        if name == "open_app":
            app = str(args.get("app") or "app")
            return f"I couldn't open {app}: {err}"
        return f"Couldn't run {name}: {err}"
    if name == "open_app":
        app = str(args.get("app") or "app")
        return f"Done, I opened {app}."
    if name == "open_url":
        return "Opened the link."
    if name == "set_reminder":
        label = str(args.get("label") or "reminder").strip()
        return f"Done, reminder set for {label}."
    if name == "cancel_reminder":
        return "Cancelled that reminder."
    if name == "move_place":
        anc = str(args.get("anchor") or args.get("place") or "").strip().lower()
        if anc in {"desk", "study_desk", "chair", "study", "table", "study desk"}:
            return "Over at the study desk now."
        if anc in {"bed", "lounge", "lounge_spot", "couch", "sofa"}:
            return "Heading over to relax a bit."
        if anc in {"window"}:
            return "Over by the window now."
        msg = str(tres.get("result") or "").strip()
        return msg or "Alright, I'm over there."
    return str(tres.get("result") or "Done.").strip().splitlines()[0]


def build_anti_repetition_note(history: list[dict[str, Any]], max_recent: int = 3) -> str:
    """Ban repeated opening words and closing clauses from recent assistant replies."""
    openers: list[str] = []
    closers: list[str] = []
    seen_open: set[str] = set()
    seen_close: set[str] = set()
    clause_re = re.compile(r"[^.!?\n]+[.!?]?")
    for msg in reversed(history or []):
        if str(msg.get("role") or "").lower() != "assistant":
            continue
        txt = _strip_expr_global(str(msg.get("content") or "")).strip()
        words = [w.strip(".,!?:;\"'()[]{}") for w in txt.split() if w.strip(".,!?:;\"'()[]{}")]
        if words:
            op = " ".join(words[:2] if len(words) >= 2 else words[:1])
            ok = op.lower()
            if op and ok not in seen_open and len(openers) < max_recent:
                seen_open.add(ok)
                openers.append(op)
        parts = [p.strip() for p in clause_re.findall(txt) if p.strip()]
        if parts:
            tail = re.sub(r"\s+", " ", parts[-1]).strip()
            t_words = tail.split()
            if len(t_words) > 6:
                tail = " ".join(t_words[-5:])
            ck = tail.lower().strip(".,!?:;\"'()[]{}")
            if len(t_words) >= 2 and ck and ck not in seen_close and len(closers) < max_recent:
                seen_close.add(ck)
                closers.append(tail)
        if len(openers) >= max_recent and len(closers) >= max_recent:
            break
    rules: list[str] = []
    if openers:
        rules.append("banned openers this turn: " + ", ".join(f'"{o}"' for o in openers))
    if closers:
        rules.append("banned closers this turn: " + ", ".join(f'"{c}"' for c in closers))
    if not rules:
        return ""
    return f"Vary your phrasing — do NOT repeat recent openings or endings ({'; '.join(rules)})."


def _vibe_temperature(vibe: str, *, has_tools: bool = False) -> float:
    """Return sampling temperature tuned to turn vibe and tool/grounding usage."""
    if has_tools:
        return 0.30
    v = str(vibe or "").strip().lower()
    if v == "focused_sharp":
        return 0.30
    if v == "warm_care":
        return 0.45
    return 0.58


_HIST_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _norm_hist_key(text: str) -> str:
    cleaned = _strip_expr_global(str(text or "")).strip().lower()
    return re.sub(r"\s+", " ", cleaned).strip(" .,!?:;\"'()[]{}")


def _word_overlap(norm_a: str, norm_b: str) -> float:
    wa, wb = set(norm_a.split()), set(norm_b.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def _dedup_history_for_prompt(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate repeated assistant closers, clones, >=75% overlap replies, and expr-demo loops for prompt only."""
    if not history:
        return []
    out: list[dict[str, str]] = []
    seen_closers: set[str] = set()
    recent_closers: list[str] = []
    seen_asst_full: set[str] = set()
    recent_asst_norms: list[str] = []
    seen_short_asst: set[str] = set()
    expr_demo_count = 0
    for item in history:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        if role.lower() != "assistant":
            out.append({"role": role, "content": content})
            continue
        prev_is_user = bool(out and out[-1]["role"].lower() == "user")
        prev_user_txt = out[-1]["content"] if prev_is_user else ""
        prev_user_words = prev_user_txt.strip().split()
        is_expr_demo = (
            prev_is_user
            and 1 <= len(prev_user_words) <= 2
            and _detect_req_expr(prev_user_txt) is not None
        )
        if is_expr_demo:
            if expr_demo_count >= 1:
                out.pop()
                continue
            expr_demo_count += 1
        stripped = strip_stage_directions(_strip_expr_global(content)).strip()
        full_key = _norm_hist_key(stripped)
        if not full_key:
            out.append({"role": role, "content": content})
            continue
        sents = [s.strip() for s in _HIST_SENT_SPLIT_RE.split(stripped) if s.strip()]
        deduped_txt = stripped
        tail_key = _norm_hist_key(sents[-1]) if sents else ""
        if len(sents) >= 2:
            if len(tail_key.split()) >= 3:
                if tail_key in recent_closers[-4:] or tail_key in seen_closers:
                    deduped_txt = " ".join(sents[:-1]).strip()
                else:
                    seen_closers.add(tail_key)
                recent_closers.append(tail_key)
        else:
            if len(tail_key.split()) >= 3:
                if tail_key in recent_closers[-4:]:
                    deduped_txt = ""
                else:
                    seen_closers.add(tail_key)
                recent_closers.append(tail_key)
        norm_after = _norm_hist_key(deduped_txt)
        if not norm_after:
            if prev_is_user and (is_expr_demo or len(prev_user_words) <= 2):
                out.pop()
            continue
        words_after = norm_after.split()
        near_dup = len(words_after) >= 3 and any(_word_overlap(norm_after, prev) >= 0.75 for prev in recent_asst_norms[-6:])
        if (norm_after in seen_asst_full) or near_dup or (len(words_after) <= 2 and norm_after in seen_short_asst):
            if prev_is_user and (near_dup or is_expr_demo or len(prev_user_words) <= 2 or _norm_hist_key(prev_user_txt) == _norm_hist_key(content)):
                out.pop()
            continue
        seen_asst_full.add(norm_after)
        recent_asst_norms.append(norm_after)
        if len(words_after) <= 2:
            seen_short_asst.add(norm_after)
        out.append({"role": role, "content": deduped_txt})
    return out
