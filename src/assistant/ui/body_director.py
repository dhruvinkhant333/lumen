"""Autonomous gesture and expression director for normal conversation turns."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from assistant.ui.envelope import match_gesture_stem, resolve_expression
from assistant.ui.expression_policy import resolve_gesture

EXCLUDED_AUTONOMOUS_GESTURES: frozenset[str] = frozenset({
    "backflip", "run_flip", "breakdance", "uprock", "catwalk",
})
CONVERSATION_SAFE_GESTURES: frozenset[str] = frozenset({
    "wave", "clap", "happy", "laugh", "bashful",
    "shrug", "nod", "shake", "surprised", "bow",
})
BIG_GESTURES: frozenset[str] = frozenset({
    "clap", "laugh", "shrug", "wave", "bow", "bashful", "surprised",
})
BIG_GESTURE_COOLDOWN_TURNS = 2

_MOOD_PATTERNS: tuple[tuple[str, tuple[str, ...], str, re.Pattern[str]], ...] = (
    (
        "praise_celebration", ("clap", "happy"), "super_happy",
        re.compile(
            r"\b(?:congrats?|congratulations|nailed\s+it|great\s+job|nice\s+work|well\s+done|good\s+job|"
            r"proud\s+of\s+you|i\s+passed|we\s+passed|got\s+the\s+job|promoted|we\s+won|i\s+won|"
            r"shipped\s+it|fixed\s+it|finally\s+fixed|fixed\s+(?:that|the|a|my)(?:\s+\w+){0,2}\s+bug|"
            r"solved\s+(?:it|that|the)|got\s+it\s+working|finally\s+works?|it\s+worked|"
            r"yay+|woohoo+|bravo|amazing\s+news|good\s+news|"
            r"awesome\s+news|crushed\s+it|aced\s+it|all\s+tests\s+pass(?:ed)?|tests?\s+are\s+green|deployed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "laugh_joke", ("laugh",), "super_happy",
        re.compile(
            r"\b(?:haha+|hahaha+|lol+|lmao+|rofl|hehe+|hilarious|cracked\s+me\s+up|"
            r"good\s+one|that'?s\s+(?:so\s+)?funny|tell\s+me\s+a\s+joke|made\s+me\s+laugh|joke)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shy_compliment", ("bashful",), "shy",
        re.compile(
            r"\b(?:you'?re\s+(?:so\s+|really\s+|the\s+)?(?:cute|sweet|pretty|adorable|lovely|best|kind|awesome|smart|cool)|"
            r"aww+\s*stop|making\s+me\s+blush|blush(?:ing)?|so\s+flattered|you\s+look\s+(?:great|cute|lovely|nice)|"
            r"compliment|shy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "surprise", ("surprised",), "surprised",
        re.compile(
            r"\b(?:whoa+|wow+|no\s+way|wait\s+what|unbelievable|shocked|surprised|"
            r"plot\s+twist|seriously\?!|really\?!|holy\s+cow|oh\s+my\s+god|omg)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "greeting", ("wave",), "happy",
        re.compile(
            r"\b(?:hi+|hello+|hey+|heya|yo|good\s+(?:morning|afternoon|evening)|"
            r"i'?m\s+back|welcome\s+back|nice\s+to\s+see\s+you|good\s+to\s+see\s+you|long\s+time)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gratitude_farewell", ("bow",), "warm_care",
        re.compile(
            r"\b(?:thank\s+you|thanks\s+(?:so\s+much|a\s+lot|aria)|appreciate\s+(?:it|that|you)|"
            r"grateful|goodbye|good\s+night|(?<!to\s)see\s+you(?:\s+later|\s+soon)?|bye+|take\s+care|farewell)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "uncertainty", ("shrug",), "confused",
        re.compile(
            r"\b(?:not\s+sure|don'?t\s+know|hard\s+to\s+say|no\s+idea|beats\s+me|"
            r"unsure|uncertain|confused|maybe\s+not|it\s+depends|who\s+knows)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disagreement", ("shake",), "annoyed",
        re.compile(
            r"\b(?:actually,?\s+no|not\s+quite|i\s+don'?t\s+think\s+so|i\s+disagree|"
            r"nope|can'?t\s+do\s+that|cannot\s+do\s+that|sorry,?\s+i\s+can'?t|that'?s\s+not\s+right|"
            r"incorrect|wouldn'?t\s+recommend)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "agreement", ("nod",), "soft_smile",
        re.compile(
            r"\b(?:makes\s+sense|got\s+it|sounds\s+good|agreed|exactly|definitely|"
            r"of\s+course|fair\s+enough|understood|totally|right\s+you\s+are|yep|yup|sure\s+thing)\b",
            re.IGNORECASE,
        ),
    ),
)

_EXPR_TO_GESTURES: dict[str, tuple[str, ...]] = {
    "super_happy": ("clap", "happy"),
    "happy": ("happy", "nod"),
    "shy": ("bashful",),
    "surprised": ("surprised",),
    "confused": ("shrug",),
    "warm_care": ("nod",),
    "smug": ("nod",),
    "sad": ("shrug",),
}
_EXPR_FALLBACKS: dict[str, tuple[str, ...]] = {
    "super_happy": ("happy", "soft_smile", "neutral"),
    "happy": ("soft_smile", "neutral"),
    "shy": ("soft_smile", "warm_care", "neutral"),
    "surprised": ("confused", "soft_smile", "neutral"),
    "confused": ("thinking", "soft_smile", "neutral"),
    "warm_care": ("soft_smile", "neutral"),
    "annoyed": ("neutral", "soft_smile"),
    "soft_smile": ("neutral",),
}


@dataclass
class _EntityBodyState:
    turn_index: int = 0
    last_gesture: str | None = None
    last_big_turn: int = -10
    last_big_gesture: str | None = None


@dataclass(frozen=True)
class GestureDecision:
    gesture: str | None
    expression: str
    explicit: bool
    reason: str
    cooldown_active: bool = False
    is_big: bool = False
    candidates: tuple[str, ...] = field(default_factory=tuple)


class BodyDirector:
    """Selects context-aware, cooldown-paced gestures and enabled expressions per entity."""

    def __init__(self, cooldown_turns: int = BIG_GESTURE_COOLDOWN_TURNS) -> None:
        self.cooldown_turns = max(1, int(cooldown_turns))
        self._states: dict[str, _EntityBodyState] = {}

    def _state(self, entity_id: str) -> _EntityBodyState:
        key = str(entity_id or "aria").strip().lower() or "aria"
        st = self._states.get(key)
        if st is None:
            st = _EntityBodyState()
            self._states[key] = st
        return st

    def reset(self, entity_id: str | None = None) -> None:
        if entity_id is None:
            self._states.clear()
        else:
            self._states.pop(str(entity_id).strip().lower(), None)

    @staticmethod
    def _load_media(
        entities: Any | None,
        entity_id: str,
        installed_clips: list[dict[str, Any]] | None = None,
        disabled_animations: set[str] | list[str] | None = None,
        disabled_expressions: set[str] | list[str] | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        if installed_clips is None and entities is not None and hasattr(entities, "list_animation_clips"):
            try:
                installed_clips = list(entities.list_animation_clips(entity_id))
            except Exception:
                installed_clips = []
        dis_anim = {str(x).strip().lower() for x in (disabled_animations or ()) if str(x).strip()}
        dis_expr = {str(x).strip().lower().replace("-", "_") for x in (disabled_expressions or ()) if str(x).strip()}
        if entities is not None and hasattr(entities, "media_prefs"):
            try:
                prefs = entities.media_prefs(entity_id) or {}
                if disabled_animations is None:
                    dis_anim |= {str(x).strip().lower() for x in (prefs.get("disabled_animations") or ()) if str(x).strip()}
                if disabled_expressions is None:
                    dis_expr |= {str(x).strip().lower().replace("-", "_") for x in (prefs.get("disabled_expressions") or ()) if str(x).strip()}
            except Exception:
                pass
        enabled: set[str] = set()
        for clip in installed_clips or ():
            stem = str(clip.get("stem") or "").strip().lower()
            canon = str(clip.get("canonical") or "").strip().lower()
            if clip.get("disabled") or (stem and stem in dis_anim) or (canon and canon in dis_anim):
                continue
            if stem:
                enabled.add(stem)
            if canon:
                enabled.add(canon)
        return enabled, dis_anim, dis_expr

    @staticmethod
    def _filter_expression(expr: str, disabled_expressions: set[str]) -> str:
        raw = str(expr or "soft_smile").strip().lower().replace("-", "_")
        canon = resolve_expression(raw)
        if raw not in disabled_expressions and canon not in disabled_expressions:
            return raw
        for fb in (*_EXPR_FALLBACKS.get(canon, ()), "soft_smile", "neutral"):
            fb_canon = resolve_expression(fb)
            if fb not in disabled_expressions and fb_canon not in disabled_expressions:
                return fb
        return "neutral"

    @staticmethod
    def _match_mood(user_text: str, reply_text: str, base_expr: str) -> tuple[str, tuple[str, ...], str]:
        usr = str(user_text or "").strip()
        rep = str(reply_text or "").strip()
        combined = f"{usr}\n{rep}".strip()
        # Check greeting/gratitude on user first so Aria's polite echo doesn't override real praise.
        for reason, gestures, expr, pat in _MOOD_PATTERNS:
            if reason == "greeting" and pat.search(usr):
                return reason, gestures, expr
            if reason == "gratitude_farewell" and pat.search(combined):
                return reason, gestures, expr
            if reason in {"praise_celebration", "laugh_joke", "shy_compliment", "surprise", "uncertainty", "disagreement", "agreement"} and pat.search(combined):
                return reason, gestures, expr
        canon_expr = resolve_expression(base_expr)
        if canon_expr in _EXPR_TO_GESTURES:
            return f"expr:{canon_expr}", _EXPR_TO_GESTURES[canon_expr], canon_expr
        return "neutral_turn", (), (base_expr or "soft_smile")

    def select(
        self,
        *,
        entity_id: str,
        user_text: str,
        reply_text: str = "",
        expression: str = "soft_smile",
        entities: Any | None = None,
        explicit_gesture: str | None = None,
        installed_clips: list[dict[str, Any]] | None = None,
        disabled_animations: set[str] | list[str] | None = None,
        disabled_expressions: set[str] | list[str] | None = None,
        advance_turn: bool = True,
    ) -> GestureDecision:
        """Choose the best allowed gesture + expression for this turn."""
        st = self._state(entity_id)
        if advance_turn:
            st.turn_index += 1
        enabled, dis_anim, dis_expr = self._load_media(
            entities, entity_id,
            installed_clips=installed_clips,
            disabled_animations=disabled_animations,
            disabled_expressions=disabled_expressions,
        )
        safe_expr = self._filter_expression(expression, dis_expr)

        # 1) Explicit user gesture commands always win immediately (respecting disabled_animations).
        exp_raw = explicit_gesture if explicit_gesture is not None else match_gesture_stem(user_text)
        if exp_raw:
            cand = resolve_gesture(exp_raw, available=enabled)
            if cand in enabled and cand not in dis_anim:
                st.last_gesture = cand
                if cand in BIG_GESTURES:
                    st.last_big_turn = st.turn_index
                    st.last_big_gesture = cand
                return GestureDecision(
                    gesture=cand, expression=safe_expr, explicit=True,
                    reason=f"explicit:{cand}", is_big=(cand in BIG_GESTURES),
                    candidates=(cand,),
                )
            return GestureDecision(
                gesture=None, expression=safe_expr, explicit=False,
                reason=f"explicit_unavailable:{exp_raw}", candidates=(exp_raw,),
            )

        # 2) Autonomous conversation-safe selection with strict exclusion of extreme acrobatics.
        reason, raw_cands, mood_expr = self._match_mood(user_text, reply_text, safe_expr)
        final_expr = self._filter_expression(
            mood_expr if (not expression or expression in {"soft_smile", "neutral"}) else expression,
            dis_expr,
        )
        allowed = [
            g for g in raw_cands
            if g in CONVERSATION_SAFE_GESTURES
            and g not in EXCLUDED_AUTONOMOUS_GESTURES
            and g in enabled
            and g not in dis_anim
        ]
        if not allowed:
            return GestureDecision(gesture=None, expression=final_expr, explicit=False, reason=reason, candidates=raw_cands)

        cooldown_active = (st.turn_index - st.last_big_turn) <= self.cooldown_turns
        picked: str | None = None
        for g in allowed:
            if g in BIG_GESTURES and cooldown_active:
                continue
            if g == st.last_gesture:
                continue
            if g in BIG_GESTURES and g == st.last_big_gesture and len(allowed) > 1:
                continue
            picked = g
            break

        # If every candidate was blocked by big-gesture cooldown, try subtle `nod` lightly (no back-to-back repeat).
        if picked is None and cooldown_active:
            if "nod" in enabled and "nod" not in dis_anim and st.last_gesture != "nod":
                picked = "nod"
                reason = f"{reason}:cooldown_nod"
            else:
                reason = f"{reason}:cooldown_face_only"

        if picked is not None:
            st.last_gesture = picked
            is_big = picked in BIG_GESTURES
            if is_big:
                st.last_big_turn = st.turn_index
                st.last_big_gesture = picked
            return GestureDecision(
                gesture=picked, expression=final_expr, explicit=False,
                reason=reason, cooldown_active=cooldown_active, is_big=is_big,
                candidates=tuple(allowed),
            )
        return GestureDecision(
            gesture=None, expression=final_expr, explicit=False,
            reason=reason, cooldown_active=cooldown_active, candidates=tuple(allowed),
        )


def get_body_director(bridge: Any) -> BodyDirector:
    """Return (and lazily attach) the per-bridge BodyDirector instance."""
    director = getattr(bridge, "_body_director", None)
    if not isinstance(director, BodyDirector):
        director = BodyDirector()
        setattr(bridge, "_body_director", director)
    return director
