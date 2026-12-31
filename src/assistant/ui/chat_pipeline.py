"""Prompt assembly, anti-repetition, history dedup, streaming buffer, and chat turn pipeline."""

from __future__ import annotations

import json, re, sys, threading, time
from pathlib import Path
from typing import Any, Callable

from assistant.actions.action_guard import (
    PendingActionState,
    TRUTH_GUARD_FALLBACK_REPLY,
    TRUTH_GUARD_RETRY_NOTE,
    TruthGuard,
    build_ollama_tool_schemas,
    should_attach_tools,
)
from assistant.cli import _VOICE_REPLY_HINT, build_runtime, build_system_prompt, parse_tool_call, pick_num_predict, should_think
from assistant.config import Config
from assistant.knowledge.index import should_query_knowledge
from assistant.life.engine import LifeEngine, resolve_anchor_alias
from assistant.life.vibe import analyze_turn_vibe, build_expression_timeline, format_vibe_note
from assistant.memory.learning import build_learning_context
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient
from assistant.ui.data_routes import maybe_emit_escalation_hint
from assistant.ui.envelope import StreamingEnvelopeParser, TURN_ENVELOPE_SCHEMA, build_envelope_instruction, match_gesture_stem
from assistant.ui.expression_policy import (
    _EXPR_BUF_PREFIXES,
    _META_LEAK_RE,
    _PARTIAL_INLINE_TAG_RE,
    _REPLY_EMOJI_RE,
    _SHOWCASE_EXPRS,
    _clean_assistant_reply,
    _detect_expr_showcase,
    _detect_req_expr,
    _detect_unrigged_body,
    _extract_inline_expr,
    _find_last_substantive_reply,
    _intent_from_directives,
    _join_stream_chunk,
    _resolve_expr,
    _strip_all_expr_tags,
    _strip_expr_global,
    _strip_expr_stream,
    infer_expression,
    resolve_gesture,
    parse_turn_directives,
    strip_unregistered_bracket_tags,
)
from assistant.ui.intent_router import detect_typed_voice_mode, is_speech_negated, route_turn_intent
from assistant.ui.voice_pipeline import _cfg_with, _entity_voice_cfg, resolve_tts_provider

EmitFn = Callable[[str, dict[str, Any]], None]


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
        stripped = _strip_expr_global(content).strip()
        full_key = _norm_hist_key(stripped)
        if not full_key:
            out.append({"role": role, "content": content})
            continue
        sents = [s.strip() for s in _HIST_SENT_SPLIT_RE.split(stripped) if s.strip()]
        deduped_txt = content.strip()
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


class _TurnCancelled(Exception):
    """Internal control-flow signal raised when an active turn is cancelled."""


def _get_pending_actions(bridge: Any) -> PendingActionState:
    state = getattr(bridge, "_pending_actions", None)
    if state is None:
        state = PendingActionState()
        setattr(bridge, "_pending_actions", state)
    return state


def _extract_native_tool_call(res: Any) -> tuple[str, dict[str, Any]] | None:
    calls = getattr(res, "tool_calls", None)
    if not isinstance(calls, list) or not calls:
        return None
    first = calls[0]
    if not isinstance(first, dict):
        return None
    name = str(first.get("name") or "").strip()
    if not name:
        return None
    args = first.get("arguments")
    return (name, dict(args) if isinstance(args, dict) else {})


def _stream_buffered_impl(
    client: OllamaClient,
    msgs: list[dict[str, str]],
    think: bool,
    emit: EmitFn,
    on_stream_tok: Callable[[str], None] | None = None,
    on_expr: Callable[[str], None] | None = None,
    on_inline_expr: Callable[[str], None] | None = None,
    defer_emit: bool = False,
    repeat_penalty: float | None = 1.14,
    num_predict: int | None = None,
    temperature: float | None = None,
    cancel_event: threading.Event | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[Any, str]:
    import inspect
    from assistant.entities.registry import extract_expression_tag
    state, buf, expr_sent, tag_tail = "pending", [], False, ""
    emitted_acc, tag_gap = "", False

    def _send_tok(piece: str) -> None:
        nonlocal emitted_acc, tag_gap
        if cancel_event is not None and cancel_event.is_set():
            raise _TurnCancelled()
        if not piece:
            return
        out = piece
        if emitted_acc and emitted_acc[-1] in " \t" and out[0] in " \t":
            out = out.lstrip(" \t")
            if not out:
                return
        if tag_gap:
            joined = _join_stream_chunk(emitted_acc, out)
            out = joined[len(emitted_acc):]
            tag_gap = False
            if not out:
                return
        emitted_acc += out
        if not defer_emit:
            emit("token", {"text": out})
        if on_stream_tok is not None:
            on_stream_tok(out)

    def _emit_clean(text: str, *, flush: bool = False) -> None:
        nonlocal tag_tail, tag_gap
        raw = tag_tail + text
        tag_tail = ""
        if not raw:
            return
        if not flush and (pm := _PARTIAL_INLINE_TAG_RE.search(raw)) is not None and len(raw) - pm.start() < 48:
            tag_tail, raw = raw[pm.start():], raw[:pm.start()]
        if not raw:
            return
        if "[" in raw:
            from assistant.ui.envelope import _EXPR_FIND_RE
            pos = 0
            for m in _EXPR_FIND_RE.finditer(raw):
                seg = strip_unregistered_bracket_tags(_strip_expr_stream(raw[pos:m.start()]))
                if seg:
                    _send_tok(seg)
                tok = (m.group(1) or m.group(2) or "").strip().lower()
                if tok and on_inline_expr is not None:
                    on_inline_expr(_resolve_expr(tok))
                tag_gap = bool(emitted_acc)
                pos = m.end()
            tail = strip_unregistered_bracket_tags(_strip_expr_stream(raw[pos:]))
            if tail:
                _send_tok(tail)
            return
        elif "_" in raw:
            clean = _strip_expr_stream(raw)
        else:
            clean = raw
        if not clean:
            return
        _send_tok(clean)
    def on_tok(chunk: str) -> None:
        nonlocal state, expr_sent
        if cancel_event is not None and cancel_event.is_set():
            raise _TurnCancelled()
        if state == "stream":
            if chunk:
                _emit_clean(chunk)
            return
        buf.append(chunk)
        if state == "json" or not (s := (c := "".join(buf)).lstrip()): return
        if s.startswith("```") or s.startswith("{"):
            state = "json"
        elif s in {"`", "``"}:
            return
        elif s.startswith("[") or (not any(ch.isspace() for ch in s) and len(s) < 28 and ("_" in s or any(p.startswith(s.lower()) for p in _EXPR_BUF_PREFIXES))):
            # Buffer leading stacked [expr:<name>], [tag1][tag2], or bare snake_case expression prefix before streaming.
            if s.startswith("["):
                rem = s
                while rem.startswith("["):
                    close = rem.find("]")
                    if close < 0:
                        if len(rem) < 48:
                            return
                        break
                    rem = rem[close + 1:].lstrip()
                if rem.startswith("[") and "]" not in rem and len(rem) < 48:
                    return
                if not rem and len(s) < 64:
                    return
            elif not any(ch.isspace() for ch in s) and len(s) < 28 and ("_" in s or any(p.startswith(s.lower()) for p in _EXPR_BUF_PREFIXES)):
                return
            inline_expr, _ = _extract_inline_expr(c)
            expr_name, rest = extract_expression_tag(c)
            if rest and "[" in rest:
                from assistant.ui.envelope import _EXPR_TAG_RE
                while (ml := _EXPR_TAG_RE.match(rest)) is not None and ml.start() == 0:
                    rest = rest[ml.end():]
            if rest and c[-1].isspace() and not rest[-1].isspace():
                rest = rest + " "
            chosen_expr = inline_expr if ("][" in c and inline_expr) else (expr_name or inline_expr)
            if chosen_expr and not expr_sent:
                expr_sent = True
                if on_expr is not None:
                    on_expr(chosen_expr)
            state = "stream"
            buf.clear()
            if rest:
                _emit_clean(rest)
        else:
            state = "stream"
            buf.clear()
            _emit_clean(c)
    on_think = (lambda: emit("thinking", {"active": True})) if think else None
    opt_kw: dict[str, Any] = {}
    try:
        params = inspect.signature(client.chat_stream).parameters
        if repeat_penalty is not None and "repeat_penalty" in params:
            opt_kw["repeat_penalty"] = repeat_penalty
        if num_predict is not None and "num_predict" in params:
            opt_kw["num_predict"] = int(num_predict)
        if temperature is not None and "temperature" in params:
            opt_kw["temperature"] = float(temperature)
        if tools and ("tools" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())):
            opt_kw["tools"] = tools
    except (TypeError, ValueError):
        pass
    res = client.chat_stream(msgs, think=think, on_token=on_tok, on_thinking=on_think, **opt_kw)
    if cancel_event is not None and cancel_event.is_set():
        raise _TurnCancelled()
    if think and res.ok and not res.content.strip():
        emit("thinking", {"active": False, "notice": "Thinking budget hit — retrying direct answer"}); state, buf, tag_tail, emitted_acc, tag_gap = "pending", [], "", "", False
        res = client.chat_stream(msgs, think=False, on_token=on_tok, **opt_kw)
    if state == "pending" and buf:
        leftover = "".join(buf)
        inline_expr, _ = _extract_inline_expr(leftover)
        expr_name, rest = extract_expression_tag(leftover)
        chosen_expr = inline_expr if ("][" in leftover and inline_expr) else (expr_name or inline_expr)
        if chosen_expr and not expr_sent and on_expr is not None:
            expr_sent = True
            on_expr(chosen_expr)
        if rest and not leftover.lstrip().startswith("{"):
            state = "stream"
            _emit_clean(rest, flush=True)
        buf.clear()
    elif not expr_sent and res.ok and res.content:
        expr_name, _rest = extract_expression_tag(res.content)
        if expr_name and on_expr is not None:
            on_expr(expr_name)
    if tag_tail:
        _emit_clean("", flush=True)
    return res, state

def _kb_hits(self, text: str, reg: Any) -> tuple[str, list[str]]:
    if not self.cfg.knowledge_db_path.is_file() or not should_query_knowledge(text): return "", []
    res = self._exec_tool(reg, "search_knowledge", {"query": text, "limit": 4})
    body = str(res.get("result") or "").strip() if res.get("ok") else ""
    if not body or body == "No matching knowledge entries.": return "", []
    return f"[Project Knowledge]\n{body}\n\nAnswer strictly from these project code excerpts and cite file paths.\n\n", body.splitlines()

def _runtime(self, memory: MemoryStore) -> tuple[Any, OllamaClient]:
    _cfg, reg, cli = build_runtime(config=self.cfg, confirm_cb=self.confirm, memory=memory, life=self.life)
    if hasattr(self, "_session_allow") and hasattr(self, "_always_allow"):
        reg.attach_grants(self._session_allow, self._always_allow, on_grant=self._on_grant, lock=self._grant_lock)
    return reg, (self._client_override or cli)

def _stream_buffered(
    self,
    client: OllamaClient,
    msgs: list[dict[str, str]],
    think: bool,
    emit: EmitFn,
    on_stream_tok: Callable[[str], None] | None = None,
    on_expr: Callable[[str], None] | None = None,
    on_inline_expr: Callable[[str], None] | None = None,
    defer_emit: bool = False,
    repeat_penalty: float | None = 1.14,
    num_predict: int | None = None,
    temperature: float | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[Any, str]:
    return _stream_buffered_impl(
        client, msgs, think, emit,
        on_stream_tok=on_stream_tok, on_expr=on_expr, on_inline_expr=on_inline_expr, defer_emit=defer_emit,
        repeat_penalty=repeat_penalty, num_predict=num_predict, temperature=temperature,
        cancel_event=getattr(self, "cancel_event", None),
        tools=tools,
    )

def _emit_expression_event(self, emit: EmitFn, entity_id: str, expr_name: str) -> None:
    expr_map = self.life.entities.load_expressions(entity_id)
    key = str(expr_name or "soft_smile").strip().lower()
    canon = _resolve_expr(key)
    spec = expr_map.get(key) or expr_map.get(canon) or expr_map.get("soft_smile") or expr_map.get("neutral") or {"blend": {"neutral": 1.0}, "head_tilt": 0.0}
    emit("expression", {"name": key, "recipe": canon, "blend": spec})

def _apply_envelope_meta(self, meta: dict[str, Any], emit: EmitFn, ent_id: str) -> bool:
    """Apply camera, move_place/move_anchor, and expression metadata from TurnEnvelope."""
    pid = str(meta.get("move_place") or "").strip().lower()
    aid = str(meta.get("move_anchor") or "").strip().lower()
    if pid or aid:
        try:
            cur_snap = self.life.snapshot()
            cur_pid = str(cur_snap.get("place_id") or "")
            cur_aid = str(cur_snap.get("anchor_id") or "")
            target_pid = pid or cur_pid
            if target_pid and (target_pid != cur_pid or (aid and aid != cur_aid)):
                places_by_id = {p["id"]: p for p in self.life.list_places()}
                if target_pid in places_by_id:
                    valid_aids = {a["id"] for a in places_by_id[target_pid].get("anchors") or []}
                    clean_aid = aid if aid in valid_aids else None
                    if target_pid != cur_pid or (clean_aid and clean_aid != cur_aid):
                        self.life.set_place(target_pid, anchor_id=clean_aid)
                        emit("world", self.world_payload())
        except Exception:
            pass
    cam = str(meta.get("camera") or "keep").strip().lower()
    if cam in {"closeup", "room"}:
        emit("camera", {"mode": cam, "locked": cam == "closeup"})
    expr = str(meta.get("expression") or "neutral").strip().lower()
    if expr and expr != "neutral":
        self._emit_expression_event(emit, ent_id, expr)
        return True
    return False

def _stream_envelope_turn(
    self,
    client: OllamaClient,
    msgs: list[dict[str, str]],
    think: bool,
    emit: EmitFn,
    ent_id: str,
    *,
    defer_tokens_if_speak: bool = False,
    on_stream_tok: Callable[[str], None] | None = None,
) -> tuple[Any, dict[str, Any]]:
    import inspect
    from assistant.entities.registry import extract_expression_tag

    places = self.life.list_places()
    active_pid = str(self.life.snapshot().get("place_id") or "home")
    env_msg = {"role": "system", "content": build_envelope_instruction(places, active_pid)}
    if len(msgs) >= 2 and msgs[-2].get("role") == "system":
        send_msgs = [*msgs[:-2], env_msg, *msgs[-2:]]
    else:
        send_msgs = [*msgs[:-1], env_msg, msgs[-1]] if msgs else [env_msg]
    sig = inspect.signature(client.chat_stream).parameters
    fmt_kw: dict[str, Any] = {}
    if "format" in sig:
        fmt_kw["format"] = TURN_ENVELOPE_SCHEMA
    elif "response_format" in sig:
        fmt_kw["response_format"] = TURN_ENVELOPE_SCHEMA

    expr_emitted = False
    tokens_emitted = False
    buffered: list[str] = []
    meta_holder: dict[str, Any] = {}

    def _on_meta(meta: dict[str, Any]) -> None:
        nonlocal expr_emitted
        meta_holder.update(meta)
        if self._apply_envelope_meta(meta, emit, ent_id):
            expr_emitted = True

    def _on_delta(chunk: str) -> None:
        nonlocal tokens_emitted
        if meta_holder.get("repeat_last"):
            return
        if defer_tokens_if_speak and meta_holder.get("speak"):
            buffered.append(chunk)
            return
        tokens_emitted = True
        emit("token", {"text": chunk})
        if on_stream_tok is not None:
            on_stream_tok(chunk)

    parser = StreamingEnvelopeParser(on_meta=_on_meta, on_delta=_on_delta)
    on_think = (lambda: emit("thinking", {"active": True})) if think else None
    res = client.chat_stream(send_msgs, think=think, on_token=parser.feed, on_thinking=on_think, **fmt_kw)
    if think and res.ok and not res.content.strip():
        emit("thinking", {"active": False, "notice": "Thinking budget hit — retrying direct answer"})
        parser = StreamingEnvelopeParser(on_meta=_on_meta, on_delta=_on_delta)
        res = client.chat_stream(send_msgs, think=False, on_token=parser.feed, **fmt_kw)
    parsed = parser.finish()
    if not expr_emitted and parsed["mode"] == "plain" and res.ok and res.content:
        expr_name, _rest = extract_expression_tag(res.content)
        if expr_name:
            expr_emitted = True
            self._emit_expression_event(emit, ent_id, expr_name)
    parsed["expr_emitted"] = expr_emitted
    parsed["tokens_emitted"] = tokens_emitted
    parsed["buffered_text"] = "".join(buffered).strip()
    return res, parsed

def _run_tool_and_reply(self, reg: Any, client: OllamaClient, call: tuple[str, dict[str, Any]], user_text: str, active_lang: str, emit: EmitFn, *, voice: bool = False) -> str:
    name, args = call
    self.set_state("EXECUTING"); emit("tool", {"tool": name, "name": name, "status": "running"})
    tres = self._exec_tool(reg, name, args)
    self.tl.last_tool_res = tres
    status = str(tres.get("status", "ok" if tres.get("ok") else "error"))
    out = str(tres.get("result", "")).strip() if tres.get("ok") else f"[{status}] {tres.get('error') or 'failed'}"
    emit("tool", {"tool": name, "name": name, "status": status, "output": out})
    if name in {"move_place", "summon_entity", "dismiss_entity"} and tres.get("ok"):
        emit("world", self.world_payload())
    if voice and name in {"open_app", "open_url", "set_reminder", "cancel_reminder", "move_place"}:
        short = _clean_assistant_reply(_short_voice_tool_reply(name, args, tres, active_lang))
        emit("token", {"text": short})
        return short
    if name == "move_place" and tres.get("ok"):
        short = _clean_assistant_reply(_short_voice_tool_reply(name, args, tres, active_lang))
        emit("token", {"text": short})
        return short
    self.set_state("THINKING")
    extra = ("\n\n" + _VOICE_REPLY_HINT if voice else "") + "\n\nRespond naturally in 1 short sentence confirming the tool outcome (or honestly explaining if it was denied/failed). Do NOT output JSON or bracket tags."
    fmsgs = [
        {"role": "system", "content": build_system_prompt(self.cfg) + extra},
        {"role": "system", "content": _lang_rule(active_lang)},
        {"role": "user", "content": f"User request: {user_text}\nTool `{name}` ({status}): {out}{_lang_inline_tag(active_lang)}"},
    ]
    raw_chunks: list[str] = []
    fres = client.chat_stream(fmsgs, think=False, on_token=lambda ch: raw_chunks.append(ch) if ch else None)
    raw_reply = (fres.content or "".join(raw_chunks)).strip() if fres.ok else ""
    if raw_reply:
        clean_reply = _clean_assistant_reply(raw_reply)
        if clean_reply:
            emit("token", {"text": clean_reply})
            return clean_reply
    fallback = out if tres.get("ok") else f"Couldn't run {name}: {tres.get('error') or status}."
    clean_fallback = _clean_assistant_reply(fallback)
    emit("token", {"text": clean_fallback})
    return clean_fallback

def _run_cloud_approved_chat(self, message: str, sid: str, ent_id: str, memory: MemoryStore, emit: EmitFn, *, approved_preview: bool) -> None:
    from assistant.models.router import CloudClient, redact_secrets
    from assistant.permissions.registry import PermissionRegistry
    if not approved_preview:
        emit("error", {"message": "Cloud route requires explicit approved_preview: true."})
        emit("done", {"reply": "", "route": "cloud", "user_text": message})
        return
    if not (self.cfg.cloud_url and self.cfg.cloud_api_key and self.cfg.cloud_model):
        emit("error", {"message": "Cloud provider is not configured."})
        emit("done", {"reply": "", "route": "cloud", "user_text": message})
        return
    history = memory.recent_chat_messages(session_id=sid, limit=4)
    msgs: list[dict[str, str]] = []
    redactions = 0
    for h in history:
        c, n = redact_secrets(str(h.get("content") or ""))
        redactions += n
        msgs.append({"role": str(h.get("role") or "user"), "content": c})
    clean_msg, n_msg = redact_secrets(message)
    redactions += n_msg
    msgs.append({"role": "user", "content": clean_msg})
    self.set_state("THINKING")
    res = CloudClient.from_config(self.cfg).chat(msgs, model=self.cfg.cloud_model)
    reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
    reg.log_audit(
        "cloud_chat", "confirm_write",
        {"host": res.host, "model": res.model, "redactions": redactions},
        "allowed_preview", "ok" if res.ok else "error", res.error or res.host,
    )
    if res.ok:
        reply = res.content.strip()
        emit("token", {"text": reply})
        memory.add_chat_message(sid, "user", message, entity_id=ent_id)
        memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
        emit("done", {"reply": reply, "lang": "en", "route": "cloud", "model": res.model, "host": res.host, "user_text": message})
    else:
        emit("error", {"message": f"Cloud error: {res.error or 'request failed'}"})
        emit("done", {"reply": "", "lang": "en", "route": "cloud", "user_text": message})


def run_chat(self, message: str, think_mode: str, emit: EmitFn, lang: str = "en", speak: bool = False, *, route_fn: Callable[..., Any] | None = None, route_mode: str = "local", approved_preview: bool = False, study_mode: str | None = None) -> None:
    mode = think_mode if think_mode in {"auto", "on", "off"} else self.think_mode
    active_lang = "en"
    rm = str(route_mode or "local").strip().lower()
    with self.lock:
        if study_mode is not None:
            self.study_mode = normalize_study_mode(study_mode)
        active_study_mode = normalize_study_mode(getattr(self, "study_mode", "off"))
    if rm == "cloud":
        memory, sid = MemoryStore(self.cfg.memory_db_path), self._current_session_id()
        self.tl.emit = emit
        self.begin_turn()
        try:
            ent_id = self.active_entity()["id"]
            _run_cloud_approved_chat(self, message, sid, ent_id, memory, emit, approved_preview=approved_preview)
        finally:
            if hasattr(self, "end_turn"):
                self.end_turn()
            memory.close()
            self.set_state("IDLE")
            self.tl.emit = None
        return
    mode_toggle = detect_typed_voice_mode(message)
    with self.lock:
        self.think_mode = mode
        if mode_toggle is not None:
            self.typed_voice_mode = mode_toggle
        session_voice_on = self.typed_voice_mode
    memory, reply, sid = MemoryStore(self.cfg.memory_db_path), "", self._current_session_id()
    vibe_name = ""
    turn_cancelled = False
    pipe_streamer: Any = None
    self.tl.emit = emit
    self.begin_turn()
    try:
        reg, client = self._runtime(memory); self.set_state("THINKING")
        active_ent = self.active_entity()
        ent_id = active_ent["id"]
        voice_cfg, skip_tts = _entity_voice_cfg(self.cfg, active_ent)
        use_prep = False

        # 1) Fast security/app/portal checks first (zero extra LLM call)
        if active_ent["kind"] != "pet":
            explicit_sec = _detect_explicit_app_request(message, self.cfg.desktop_apps) or (
                _detect_explicit_place_request(message, self.life) if self.cfg.feature_worlds_3d else None
            )
            if explicit_sec is not None:
                reply = _strip_expr_global(self._run_tool_and_reply(reg, client, explicit_sec, message, active_lang, emit, voice=False)).strip()
                self._emit_expression_event(emit, ent_id, infer_expression(reply, message))
                memory.add_chat_message(sid, "user", message, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
                self._maybe_emit_hint(memory, message, emit)
                return
        ent_intent = _detect_entity_intent(message, self.life)
        if ent_intent is not None:
            act, target_eid, switch_w = ent_intent
            if act == "portal_dismiss":
                wp = self.life.portal_dismiss(target_eid)
                emit("world", wp)
                reply = f"Sent {target_eid.title()} back."
                emit("token", {"text": reply})
                memory.add_chat_message(sid, "user", message, entity_id=self.life.active_speaker)
                memory.add_chat_message(sid, "assistant", reply, entity_id=self.life.active_speaker)
                return
            if act == "portal_bring":
                emit("world", self.life.portal_bring(target_eid))
            else:
                emit("world", self.life.summon_entity(target_eid, switch_world=switch_w))
            active_ent = self.active_entity()
            ent_id = active_ent["id"]
            voice_cfg, skip_tts = _entity_voice_cfg(self.cfg, active_ent)

        # 2) Micro-Intent Router (~150ms, think=False, temp=0, zero persona/history)
        places = self.life.list_places()
        cur_pid = str(self.life.snapshot().get("place_id") or "")
        cur_anchors = next((p.get("anchors") or [] for p in places if p.get("id") == cur_pid), [])
        t_rc = time.monotonic()
        intent = (route_fn or route_turn_intent)(
            client, message, places, cur_anchors, is_voice_turn=False,
            fallback_fn=lambda t: _intent_from_directives(t, is_voice_turn=False),
            worlds_3d=bool(self.cfg.feature_worlds_3d),
        )
        c_router_ms = (time.monotonic() - t_rc) * 1000.0
        orig_speak_mode = intent["speak_mode"]
        speak_mode = orig_speak_mode
        cam_mode = intent["camera"]
        clean_prompt = intent["clean_prompt"]
        if mode_toggle is not None and not clean_prompt:
            clean_prompt = message
        self._apply_envelope_meta(
            {"move_place": intent["move_place"], "move_anchor": intent["move_anchor"], "camera": cam_mode, "expression": "neutral"},
            emit, ent_id,
        )
        if speak_mode == "repeat_last":
            hist = memory.recent_chat_messages(session_id=sid, limit=24)
            last_asst = _find_last_substantive_reply(hist)
            if last_asst:
                reply = _strip_expr_global(last_asst).strip()
                rep_expr = infer_expression(reply, message)
                self._emit_expression_event(emit, ent_id, rep_expr)
                emit("token", {"text": reply, "replay": True})
                self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=rep_expr)
                return
            speak_mode = "none"
            clean_prompt = message
        if speak_mode == "say_exact" and intent["say_text"]:
            reply = intent["say_text"]
            uname = (self.cfg.persona_user_name or "").strip()
            if uname:
                reply = re.sub(rf"\b{re.escape(uname)}\b", uname, reply, flags=re.IGNORECASE)
            say_expr = infer_expression(reply, message)
            self._emit_expression_event(emit, ent_id, say_expr)
            emit("token", {"text": reply})
            self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=say_expr)
            return
        if not clean_prompt and speak_mode == "speak_reply" and cam_mode == "keep" and not intent["move_place"] and not intent["move_anchor"]:
            clean_prompt = message
        if not clean_prompt:
            if cam_mode == "closeup":
                reply = "Right here — what's up?"
                expr = "soft_smile"
            elif cam_mode == "room":
                reply = "Heading back to my spot."
                expr = "neutral"
            elif intent["move_anchor"]:
                reply = _short_voice_tool_reply("move_place", {"anchor": intent["move_anchor"]}, {"ok": True}, active_lang)
                expr = "soft_smile"
            else:
                reply = "Moved over."
                expr = "soft_smile"
            self._emit_expression_event(emit, ent_id, expr)
            emit("token", {"text": reply})
            memory.add_chat_message(sid, "user", message, entity_id=ent_id)
            memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            if speak_mode == "speak_reply":
                self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=expr)
            return

        # 3) Unconstrained main chat LLM (zero format schema overhead -> warmer, faster, funnier!)
        effective_msg = clean_prompt
        negated_speech = is_speech_negated(message)
        if mode_toggle is True:
            want_speak = True
        elif mode_toggle is False or negated_speech:
            want_speak = False
        else:
            want_speak = bool(speak) or speak_mode == "speak_reply" or session_voice_on
        ent_names = {e["id"]: e["name"] for e in self.life.entities.list_entities()}
        explicit = None
        if active_ent["kind"] != "pet":
            explicit = _detect_explicit_app_request(effective_msg, self.cfg.desktop_apps) or (
                _detect_explicit_place_request(effective_msg, self.life) if self.cfg.feature_worlds_3d else None
            )
        if explicit is not None:
            reply = _strip_expr_global(self._run_tool_and_reply(reg, client, explicit, effective_msg, active_lang, emit, voice=want_speak)).strip()
            exp_expr = infer_expression(reply, effective_msg)
            self._emit_expression_event(emit, ent_id, exp_expr)
            memory.add_chat_message(sid, "user", message, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            self._maybe_emit_hint(memory, message, emit)
            if want_speak and reply:
                self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=exp_expr)
            return
        mems = memory.search_memories(effective_msg, limit=3)
        mem_blk = "\n\nRelevant memories:\n" + "\n".join(f"- [#{m['id']}] ({m['category']}) {m['content']}" for m in mems) if mems else ""
        self.life.note_interaction(effective_msg)
        learn_blk = (
            build_learning_context(memory, effective_msg, entity_id=ent_id, entity_names=ent_names)
            if self.cfg.feature_auto_lessons else ""
        )
        learn_part = f"\n\n{learn_blk}" if learn_blk else ""
        snap_cur = self.life.snapshot("chatting")
        pending_actions = _get_pending_actions(self)
        pending_slot = pending_actions.observe_user_turn(sid, effective_msg) if active_ent["kind"] != "pet" else None
        slot_note = pending_actions.format_slot_note(sid) if pending_slot is not None else ""
        dt_note = format_local_datetime_note() if (needs_datetime_grounding(effective_msg) or slot_note) else ""
        if self.cfg.feature_life_routines and self.cfg.feature_worlds_3d and self.cfg.ui_stage_mode != "portrait":
            world_note = self.life.prompt_note("chatting", entity=active_ent)
            life_note = f"{dt_note}\n{world_note}".strip() if dt_note else world_note
        else:
            life_note = dt_note
        life_part = f"\n\n{life_note}" if life_note else ""
        if self.cfg.feature_worlds_3d and (cam_mode != "keep" or intent["move_place"] or intent["move_anchor"]):
            life_part += "\n\n[Action already done: moved/camera updated. Answer only the user's question directly without repeating move confirmations or refusing.]"
        if mode_toggle is True:
            life_part += "\n\n[Session voice mode ENABLED: user wants you to speak aloud while they type. React playfully and naturally — keep replying aloud.]"
        elif mode_toggle is False:
            life_part += "\n\n[Session voice mode DISABLED: reply concisely in text only.]"
        kb_blk, kb_hits = self._kb_hits(effective_msg, reg) if active_ent["kind"] != "pet" else ("", [])
        if kb_hits: emit("kb", {"hits": kb_hits})
        history = [{"role": m["role"], "content": m["content"]} for m in memory.recent_chat_messages(session_id=sid, limit=12)]
        vibe = analyze_turn_vibe(effective_msg, history, time_slot=str(snap_cur.get("time_slot") or "night"))
        vibe_name = vibe["vibe"]
        vibe_part = f"\n\n{format_vibe_note(vibe)}"
        needs_clarify = bool(_CLARIFY_EXEMPT_RE.search(effective_msg))
        style_part = "" if needs_clarify else self._format_style_exemplars(memory, effective_msg, ent_id, active_lang)
        anti_rep = build_anti_repetition_note(history)
        anti_q = "" if active_study_mode == "quiz" else build_anti_question_note(history, effective_msg)
        anti_rep_part = f"\n\n{anti_rep}" if anti_rep else ""
        study_note = build_study_mode_note(active_study_mode)
        if want_speak:
            emit("voice_pending", {"voiced": True, "lang": active_lang, "vibe": vibe_name})
        static_sys, dynamic_sys = build_prompt_parts(
            _entity_system_prompt(self.cfg, active_ent, lang=active_lang),
            mem_blk=mem_blk, learn_part=learn_part, life_part=life_part,
            vibe_part=vibe_part, style_part=style_part, anti_rep_part=anti_rep_part,
        )
        is_showcase = _detect_expr_showcase(effective_msg) or _detect_expr_showcase(message)
        req_expr = None if is_showcase else (_detect_req_expr(effective_msg) or _detect_req_expr(message))
        is_unrigged = _detect_unrigged_body(effective_msg) or _detect_unrigged_body(message)
        req_expr_note = (
            " Your avatar IS currently cycling through its facial expressions on screen right now. React playfully in 1 short sentence."
            if is_showcase else (
                f' Your avatar IS currently displaying the "{req_expr}" facial expression on screen right now. '
                "React playfully to making that exact face in 1 fresh short sentence without reusing wording from your previous reply — never say your face is not animated or that something went off track."
                if req_expr else ""
            )
        )
        gesture_stem = match_gesture_stem(effective_msg) or match_gesture_stem(message)
        installed_clips = self.life.entities.list_animation_clips(ent_id) if (gesture_stem or is_unrigged or req_expr) else []
        enabled_clips = [c for c in installed_clips if not c.get("disabled")]
        installed_stems = {str(c.get("stem") or "").lower() for c in enabled_clips}
        installed_canon = {str(c.get("canonical") or "").lower() for c in enabled_clips}
        available_gestures = installed_stems | installed_canon
        resolved_gesture = None
        if gesture_stem:
            cand = resolve_gesture(gesture_stem, available=available_gestures)
            if cand in available_gestures:
                resolved_gesture = cand
        unrigged_note = ""
        if resolved_gesture:
            # Matching enabled .vrma clip exists on disk — trigger it directly and lift any refusal.
            emit("gesture", {"entity_id": ent_id, "gesture": resolved_gesture})
            label = resolved_gesture.replace("_", " ")
            unrigged_note = f' Your avatar IS performing the "{label}" animation on screen right now — never claim you lack legs, hands, or cannot do it.'
        elif is_unrigged:
            clip_label = (gesture_stem or "that gesture").replace("_", " ")
            unrigged_note = (
                f' Do NOT pretend to do this arm/hand action; the "{clip_label}" gesture clip is NOT loaded on disk yet. '
                "Warmly decline in 1 short sentence — do NOT claim or pretend you are waving, clapping, or doing it."
            )
        short_words = len(str(effective_msg or message or "").strip().split())
        if (resolved_gesture or req_expr) and 0 < short_words <= 3:
            unrigged_note += " Reply in 1 playful short sentence ending with a period (no tacked-on question)."
        turn_rule = _lang_rule(active_lang) + (f" {anti_q}" if anti_q else "") + (f" {study_note}" if study_note else "") + req_expr_note + unrigged_note
        if slot_note:
            turn_rule = f"{turn_rule} {slot_note}"
        dyn_tail = dynamic_sys.strip()
        trailing_sys = f"{dyn_tail}\n\n{turn_rule}" if dyn_tail else turn_rule
        attach_tools = active_ent["kind"] != "pet" and should_attach_tools(effective_msg, pending_active=pending_slot is not None)
        ollama_tools = build_ollama_tool_schemas(reg) if attach_tools else []
        prompt_history = _dedup_history_for_prompt(history)
        msgs = [{"role": "system", "content": static_sys}, *prompt_history, {"role": "system", "content": trailing_sys}, {"role": "user", "content": f"{kb_blk}{effective_msg}{_lang_inline_tag(active_lang)}"}]
        expr_emitted = False
        turn_expr = req_expr or vibe["expression_hint"]
        if is_showcase:
            expr_emitted = True
            emit("expression_showcase", {"expressions": list(_SHOWCASE_EXPRS), "step_ms": 1400})
        elif req_expr:
            expr_emitted = True
            self._emit_expression_event(emit, ent_id, req_expr)
        def _on_expr(name: str) -> None:
            nonlocal expr_emitted, turn_expr
            if req_expr or is_showcase:
                return
            expr_emitted = True
            turn_expr = str(name or turn_expr).strip().lower()
            self._emit_expression_event(emit, ent_id, turn_expr)
        eff_prov_c = resolve_tts_provider(voice_cfg, active_lang)
        use_kokoro_pipe = want_speak and (not skip_tts) and (not attach_tools) and eff_prov_c == "kokoro"
        pipe_streamer: Any = None
        pipe_audio_sent = False
        pipe_emit_lock = threading.Lock()
        pipe_gen = self.next_playback_gen() if use_kokoro_pipe else 0
        c_ttft_ms = -1.0
        t_lc = time.monotonic()
        if use_kokoro_pipe:
            from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer
            def _pipe_mouth(level: float) -> None:
                with pipe_emit_lock:
                    emit("mouth", {"level": round(max(0.0, min(1.0, float(level))), 3)})
            def _pipe_audio_start(meta: dict[str, Any] | None = None) -> None:
                nonlocal pipe_audio_sent
                with pipe_emit_lock:
                    if pipe_audio_sent: return
                    pipe_audio_sent = True
                    self.set_state("SPEAKING")
                    m = meta or {}
                    cues = list(m.get("cues") or [])
                    seg_txt = str(m.get("text") or "")
                    seg_expr = str(m.get("expression") or "").strip().lower()
                    beats = build_expression_timeline(
                        seg_txt, user_text=effective_msg, cues=cues or None, base_expr=seg_expr or turn_expr,
                        expr_map=self.life.entities.load_expressions(ent_id),
                    )
                    payload: dict[str, Any] = {
                        "entity_id": ent_id, "duration_ms": int(m.get("duration_ms") or 0),
                        "cues": cues, "visemes": list(m.get("visemes") or []), "expression_beats": beats, "text": seg_txt, "stream": True,
                    }
                    if seg_expr: payload["expression"] = seg_expr
                    emit("audio_start", payload)
            def _pipe_segment(meta: dict[str, Any]) -> None:
                with pipe_emit_lock:
                    cues = list(meta.get("cues") or [])
                    seg_txt = str(meta.get("text") or "")
                    seg_expr = str(meta.get("expression") or "").strip().lower()
                    beats = build_expression_timeline(
                        seg_txt, user_text=effective_msg, cues=cues or None, base_expr=seg_expr or turn_expr,
                        expr_map=self.life.entities.load_expressions(ent_id),
                    )
                    payload = {
                        "entity_id": ent_id, "duration_ms": int(meta.get("duration_ms") or 0),
                        "cues": cues, "visemes": list(meta.get("visemes") or []), "expression_beats": beats, "text": seg_txt, "index": int(meta.get("index") or 1),
                    }
                    if seg_expr: payload["expression"] = seg_expr
                    emit("audio_segment", payload)
            pipe_streamer = KokoroSentenceStreamer(
                voice_cfg, expression=turn_expr,
                stop_check=lambda: self.is_playback_cancelled(pipe_gen),
                on_audio_start=_pipe_audio_start, on_segment=_pipe_segment,
                on_amplitude=_pipe_mouth, t0=t_lc,
            )
            self.set_active_streamer(pipe_streamer)
        def _on_pipe_tok(chunk: str) -> None:
            nonlocal c_ttft_ms
            if c_ttft_ms < 0: c_ttft_ms = (time.monotonic() - t_lc) * 1000.0
            if pipe_streamer is not None:
                pipe_chunk = _META_LEAK_RE.sub("", _strip_expr_stream(chunk)) if ("\n" in chunk or "[" in chunk) else chunk
                pipe_streamer.feed(_REPLY_EMOJI_RE.sub("", pipe_chunk))
        def _on_pipe_inline_expr(expr: str) -> None:
            if pipe_streamer is not None:
                pipe_streamer.set_pending_expression(expr)
        chat_think = False if orig_speak_mode in {"say_exact", "repeat_last"} else (should_think(effective_msg, mode) and active_ent["kind"] != "pet")
        chat_num_predict = None if active_study_mode != "off" else pick_num_predict(effective_msg, default_predict=self.cfg.num_predict, think=chat_think)
        chat_temp = _vibe_temperature(vibe_name, has_tools=bool(kb_hits) or attach_tools)
        if req_expr:
            chat_num_predict = min(chat_num_predict, 56)
            chat_temp = 0.48
        defer_for_guard = want_speak or attach_tools
        sb_kw: dict[str, Any] = {
            "on_stream_tok": (_on_pipe_tok if use_kokoro_pipe else None),
            "on_expr": _on_expr,
            "on_inline_expr": (_on_pipe_inline_expr if use_kokoro_pipe else None),
            "defer_emit": defer_for_guard,
            "repeat_penalty": 1.14,
            "num_predict": chat_num_predict,
            "temperature": chat_temp,
        }
        if ollama_tools:
            sb_kw["tools"] = ollama_tools
        res, state = self._stream_buffered(client, msgs, chat_think, emit, **sb_kw)
        c_llm_ms = (time.monotonic() - t_lc) * 1000.0
        tool_call: tuple[str, dict[str, Any]] | None = None
        if res.ok and active_ent["kind"] != "pet":
            tool_call = _extract_native_tool_call(res)
            if tool_call is None and state != "stream":
                tool_call = parse_tool_call(res.content)
        if not res.ok:
            if pipe_streamer is not None: pipe_streamer.finish()
            emit("error", {"message": res.error or "model request failed"})
        elif self.cancel_event.is_set():
            raise _TurnCancelled()
        elif tool_call is not None:
            if pipe_streamer is not None: pipe_streamer.finish()
            self.tl.last_tool_res = None
            reply = _clean_assistant_reply(self._run_tool_and_reply(reg, client, tool_call, message, active_lang, emit, voice=want_speak))
            if tool_call[0] == "set_reminder":
                last_tres = getattr(self.tl, "last_tool_res", None) or {}
                if last_tres.get("ok"):
                    pending_actions.clear(sid)
                else:
                    pending_actions.ensure_reminder_slot(sid, str(tool_call[1].get("label") or effective_msg))
            if not expr_emitted:
                turn_expr = infer_expression(reply, message)
                self._emit_expression_event(emit, ent_id, turn_expr)
            memory.add_chat_message(sid, "user", message, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            self._maybe_emit_hint(memory, message, emit)
            if active_ent["kind"] != "pet":
                maybe_emit_escalation_hint(
                    self.cfg, message, emit,
                    kb_hits=len(kb_hits), history_len=len(history),
                )
            if want_speak and reply:
                self._speak_reply_sse(
                    reply, active_ent, voice_cfg, skip_tts, active_lang, emit,
                    use_prep=use_prep, expression=turn_expr, user_text=effective_msg,
                    defer_token_to_audio_start=True, router_ms=c_router_ms, llm_ms=c_llm_ms,
                )
            elif reply:
                beats = build_expression_timeline(
                    reply, user_text=effective_msg, cues=None, base_expr=turn_expr,
                    expr_map=self.life.entities.load_expressions(ent_id),
                )
                if beats:
                    emit("expression_beats", {"entity_id": ent_id, "beats": beats})
        else:
            reply = strip_trailing_question_if_forbidden(_clean_assistant_reply(res.content), message)
            verdict = TruthGuard.check(reply, tool_called=False, has_kb_hits=bool(kb_hits))
            if verdict.blocked and active_ent["kind"] != "pet":
                retry_tools = ollama_tools or build_ollama_tool_schemas(reg)
                retry_sys = f"{trailing_sys}\n\n{TRUTH_GUARD_RETRY_NOTE}"
                retry_msgs = [*msgs[:-2], {"role": "system", "content": retry_sys}, msgs[-1]]
                retry_res, retry_state = self._stream_buffered(
                    client, retry_msgs, False, emit,
                    on_stream_tok=None, on_expr=None, on_inline_expr=None,
                    defer_emit=True, repeat_penalty=1.14, num_predict=chat_num_predict, temperature=0.2,
                    **({"tools": retry_tools} if retry_tools else {}),
                )
                retry_call = _extract_native_tool_call(retry_res) if retry_res.ok else None
                if retry_call is None and retry_res.ok and retry_state != "stream":
                    retry_call = parse_tool_call(retry_res.content)
                if retry_call is not None:
                    if pipe_streamer is not None: pipe_streamer.finish()
                    self.tl.last_tool_res = None
                    reply = _clean_assistant_reply(self._run_tool_and_reply(reg, client, retry_call, message, active_lang, emit, voice=want_speak))
                    if retry_call[0] == "set_reminder":
                        last_tres = getattr(self.tl, "last_tool_res", None) or {}
                        if last_tres.get("ok"):
                            pending_actions.clear(sid)
                        else:
                            pending_actions.ensure_reminder_slot(sid, str(retry_call[1].get("label") or effective_msg))
                        if not expr_emitted:
                            turn_expr = infer_expression(reply, message)
                        self._emit_expression_event(emit, ent_id, turn_expr)
                    memory.add_chat_message(sid, "user", message, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
                    self._maybe_emit_hint(memory, message, emit)
                    if want_speak and reply:
                        self._speak_reply_sse(
                            reply, active_ent, voice_cfg, skip_tts, active_lang, emit,
                            use_prep=use_prep, expression=turn_expr, user_text=effective_msg,
                            defer_token_to_audio_start=True, router_ms=c_router_ms, llm_ms=c_llm_ms,
                        )
                    elif reply:
                        beats = build_expression_timeline(
                            reply, user_text=effective_msg, cues=None, base_expr=turn_expr,
                            expr_map=self.life.entities.load_expressions(ent_id),
                        )
                        if beats:
                            emit("expression_beats", {"entity_id": ent_id, "beats": beats})
                    return
                retry_reply = strip_trailing_question_if_forbidden(_clean_assistant_reply(retry_res.content), message) if retry_res.ok else ""
                if not retry_reply or TruthGuard.check(retry_reply, tool_called=False, has_kb_hits=bool(kb_hits)).blocked:
                    reply = TRUTH_GUARD_FALLBACK_REPLY
                else:
                    reply = retry_reply
            if (resolved_gesture or req_expr) and 0 < short_words <= 3 and "?" in reply:
                _parts = [s.strip() for s in re.split(r"(?<=[.!])\s+", reply.strip()) if s.strip()]
                if len(_parts) >= 2 and _parts[-1].endswith("?") and not _parts[0].endswith("?"):
                    reply = " ".join(s for s in _parts if not s.endswith("?")).strip() or reply
            if not expr_emitted:
                inferred = infer_expression(reply, message)
                turn_expr = inferred if inferred != "soft_smile" else vibe["expression_hint"]
                self._emit_expression_event(emit, ent_id, turn_expr)
            if (not want_speak) and (defer_for_guard or state != "stream") and reply:
                emit("token", {"text": reply})
            memory.add_chat_message(sid, "user", message, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            self._maybe_emit_hint(memory, message, emit)
            if active_ent["kind"] != "pet":
                maybe_emit_escalation_hint(
                    self.cfg, message, emit,
                    kb_hits=len(kb_hits), history_len=len(history),
                )
            if want_speak and reply:
                if pipe_streamer is not None:
                    try:
                        if not pipe_streamer.has_pending():
                            pipe_streamer.feed_sentence(reply)
                        pipe_streamer.finish()
                        out_p = pipe_streamer.wait()
                        if not pipe_audio_sent:
                            raise RuntimeError("Kokoro streamer produced no audio")
                        with pipe_emit_lock:
                            emit("mouth", {"level": 0.0})
                            emit("audio_end", {"entity_id": ent_id})
                        print(
                            f"[TURN] provider=kokoro router={c_router_ms:.0f}ms ttft={max(0.0, c_ttft_ms):.0f}ms "
                            f"llm_s1={out_p['llm_s1_ms']:.0f}ms llm_total={c_llm_ms:.0f}ms "
                            f"tts_s1={out_p['tts_s1_ms']:.0f}ms total_to_audio={c_router_ms + out_p['first_audio_ms']:.0f}ms",
                            flush=True,
                        )
                    except Exception as exc:
                        if self.cancel_event.is_set():
                            raise _TurnCancelled()
                        print(f"[TTS fallback] kokoro pipe failed ({type(exc).__name__}: {exc}); falling back to edge", file=sys.stderr, flush=True)
                        if pipe_audio_sent:
                            with pipe_emit_lock:
                                emit("mouth", {"level": 0.0})
                                emit("audio_end", {"entity_id": ent_id})
                        else:
                            fb_vc = _cfg_with(voice_cfg, voice_provider="edge")
                            self._speak_reply_sse(
                                reply, active_ent, fb_vc, skip_tts, active_lang, emit,
                                use_prep=False, expression=turn_expr, user_text=effective_msg,
                                defer_token_to_audio_start=True, router_ms=c_router_ms, llm_ms=c_llm_ms,
                            )
                else:
                    self._speak_reply_sse(
                        reply, active_ent, voice_cfg, skip_tts, active_lang, emit,
                        use_prep=use_prep, expression=turn_expr, user_text=effective_msg,
                        defer_token_to_audio_start=True, router_ms=c_router_ms, llm_ms=c_llm_ms,
                    )
            elif reply:
                beats = build_expression_timeline(
                    reply, user_text=effective_msg, cues=None, base_expr=turn_expr,
                    expr_map=self.life.entities.load_expressions(ent_id),
                )
                if beats:
                    emit("expression_beats", {"entity_id": ent_id, "beats": beats})
    except _TurnCancelled:
        turn_cancelled = True
        if pipe_streamer is not None and hasattr(pipe_streamer, "cancel"):
            pipe_streamer.cancel()
        emit("mouth", {"level": 0.0})
    except Exception as exc:
        if self.cancel_event.is_set():
            turn_cancelled = True
            emit("mouth", {"level": 0.0})
        else:
            emit("error", {"message": str(exc)})
    finally:
        self.set_active_streamer(None)
        if hasattr(self, "end_turn"):
            self.end_turn()
        memory.close()
        self.set_state("IDLE")
        self.tl.emit = None
        done_payload: dict[str, Any] = {"reply": reply, "lang": active_lang, "vibe": vibe_name, "user_text": message}
        if active_study_mode != "off":
            done_payload["study_mode"] = active_study_mode
        if turn_cancelled or self.cancel_event.is_set():
            done_payload["cancelled"] = True
        emit("done", done_payload)
