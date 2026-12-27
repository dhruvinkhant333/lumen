"""Archived / future 3D-world, place, anchor, and camera intent cues (isolated from Portrait hot path)."""

from __future__ import annotations

import re
from typing import Any

WORLD_CUE_ROOTS: tuple[str, ...] = (
    "close", "zoom", "paas", "pass", "samne", "idhar", "back", "wapas", "waps",
    "door", "spot", "bed", "desk", "window", "chair", "kursi", "cher", "table",
    "baith", "petho", "khidki", "lounge", "move", "go to", "jao", "aao", "chalo",
)

FAST_CAM_OR_PLACE_WORD_RE = re.compile(
    r"\b(?:close|zoom|back|bed|desk|window|chair|bench|garden|beach|lab|move|sit|stand|go\s+to)\b",
    re.IGNORECASE,
)

FAST_CLOSEUP_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*(?:come\s+closer?|close\s*-?\s*up|zoom\s+in)[.!?\s]*$",
    re.IGNORECASE,
)

FAST_ROOM_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*(?:go\s+back|step\s+back|zoom\s+out|back\s+to\s+(?:the\s+)?room|room\s+view)[.!?\s]*$",
    re.IGNORECASE,
)

PURE_CAM_RE = re.compile(
    r"^(?:hey\s+|aria[, ]+|please\s+|ok(?:ay)?[, ]+)*(?:go\s+back|come\s+closer?|wapas\s+ja(?:o|iye)?|paas\s+aa(?:o|iye)?|pass\s+aa(?:o|iye)?)[.!?\s]*$",
    re.IGNORECASE,
)

CHAIR_DESK_RE = re.compile(r"\b(?:chair|kursi|cher|study\s+desk|study\s+table|\bdesk\b)\b", re.IGNORECASE)
BED_LOUNGE_RE = re.compile(r"\b(?:bed|lounge|so\s*jao|sojao|couch|sofa)\b", re.IGNORECASE)

WORLD_ROUTER_PROMPT = (
    "Output ONLY tiny sparse JSON (omit empty keys, {} if normal chat):\n"
    "s:\"r\"(speak reply)|\"p\"(repeat last)|\"q\"(say exact phrase q)\n"
    "c:\"in\"(closeup)|\"out\"(room); pl:<place id>; an:<anchor id>; only:true(no question left)\n"
    "Negation/trap (\"don't speak\",\"silently\",\"voice recognition\",\"say I have a list\",\"close to crashing\",\"do that again\")->omit s/c.\n"
    "Examples:\n"
    "\"explain tuple with voice\"->{\"s\":\"r\"}\n"
    "\"go back and explain list with voice\"->{\"s\":\"r\",\"c\":\"out\"}\n"
    "\"come close and say leo\"->{\"s\":\"q\",\"q\":\"Leo\",\"c\":\"in\",\"only\":true}\n"
    "\"speak again\"->{\"s\":\"p\",\"only\":true}\n"
    "\"come close\"->{\"c\":\"in\",\"only\":true}\n"
    "\"go back to bed and explain sets silently\"->{\"c\":\"out\",\"an\":\"bed\"}\n"
    "\"my laptop is close to crashing\"->{}"
)


def match_world_fast_path(text: str, is_voice_turn: bool) -> dict[str, Any] | None:
    if FAST_CLOSEUP_RE.match(text):
        return {"speak_mode": "speak_reply" if is_voice_turn else "none", "say_text": "", "camera": "closeup", "move_place": "", "move_anchor": "", "clean_prompt": "", "router_used": False}
    if FAST_ROOM_RE.match(text):
        return {"speak_mode": "speak_reply" if is_voice_turn else "none", "say_text": "", "camera": "room", "move_place": "", "move_anchor": "", "clean_prompt": "", "router_used": False}
    return None
