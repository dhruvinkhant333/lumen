"""Drop-in entity manifest registry stored under data/entities/<slug>/entity.json."""

from __future__ import annotations

import json, os, re, tempfile
from pathlib import Path
from typing import Any

_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_AVATAR_EXTS = (".webp", ".png", ".jpg", ".jpeg")
ASSET_EXTS = (".vrm", ".vrma")
MAX_ASSET_BYTES = 50 * 1024 * 1024
GLTF_MAGIC = b"glTF"
CANONICAL_ANIMATIONS = ("idle", "wave", "nod", "clap", "think", "sit", "walk", "talk")
ONE_SHOT_ANIMATIONS = frozenset({"wave", "nod", "clap", "think"})
_ANIMATION_CANON_MAP: dict[str, str] = {
    "idle": "idle", "idle_loop": "idle", "stand": "idle", "breathing": "idle",
    "wave": "wave", "waving": "wave", "wave_hello": "wave", "greet": "wave", "greeting": "wave",
    "nod": "nod", "nodding": "nod", "yes": "nod",
    "clap": "clap", "clapping": "clap", "applause": "clap",
    "think": "think", "thinking": "think", "ponder": "think",
    "sit": "sit", "seated": "sit", "desk": "sit",
    "walk": "walk", "walking": "walk",
    "talk": "talk", "talking": "talk", "speaking": "talk",
}


def normalize_animation_stem(filename: str) -> str:
    """Return normalized lowercase snake_case stem for a .vrma animation filename."""
    stem = Path(str(filename or "")).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def canonical_animation_name(filename: str) -> str:
    """Map a .vrma filename to its canonical clip name (keeping clap distinct from wave)."""
    stem = normalize_animation_stem(filename)
    if stem in _ANIMATION_CANON_MAP:
        return _ANIMATION_CANON_MAP[stem]
    for key in CANONICAL_ANIMATIONS:
        if stem.startswith(f"{key}_"):
            return key
    return stem or "animation"
_EXPR_NAMES = (
    "neutral", "soft_smile", "happy", "super_happy", "shy", "warm_care",
    "sad", "pout", "angry", "annoyed", "surprised", "confused",
    "thinking", "smug", "sleepy", "deadpan", "wink",
    "teasing_smirk", "curious_tilt", "smirk", "teasing", "curious",
    "blush", "blushing", "embarrassed", "unimpressed", "irritated",
    "shocked", "wow", "joyful", "excited", "thrilled", "tired",
    "flat", "blank", "care", "caring", "warm", "smile", "winking",
)
_EXPR_ALT = "|".join(sorted(_EXPR_NAMES, key=len, reverse=True))
_EXPR_PREFIX_RE = re.compile(
    rf"^\s*\[(?:expr\s*:\s*([a-z0-9_-]+)|((?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))*))\]\s*",
    re.IGNORECASE,
)
_EXPR_ANY_RE = re.compile(
    rf"\s*\[(?:expr\s*:\s*([a-z0-9_-]+)|((?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))*))\]\s*",
    re.IGNORECASE,
)
_SNAKE_ALT = "|".join(sorted((e for e in _EXPR_NAMES if "_" in e), key=len, reverse=True))
_BARE_EXPR_PREFIX_RE = re.compile(
    rf"^\s*((?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))+|{_SNAKE_ALT})(?:\s*[:—\-]\s*|\s+|$)",
    re.IGNORECASE,
)

_OLD_ARIA_PERSONA = (
    "warm, grounded, natural friend — concise, honest, never robotic or formal. "
    "Speak English or Roman Hinglish naturally."
)
_PREV_ARIA_PERSONA = (
    "warm, sharp, playfully witty friend sitting right beside Leo — natural Hinglish/English rhythm, "
    "grounded honesty, light humor when the vibe fits (never when Leo is stressed or tired), and short "
    "conversational replies. Zero robotic support-bot phrasing."
)
_V3_ARIA_PERSONA = (
    "sharp, warm, playfully teasing close friend sitting right beside Leo — catches subtext instead of "
    "answering literally, uses crisp 1-2 line banter in casual chat (longer only when explaining a topic), "
    "warm and grounded when Leo is tired or stressed. Matches English or casual Roman Hinglish. "
    "Zero customer-support bot phrasing."
)
_V4_ARIA_PERSONA = (
    "polite, warm, witty close friend sitting right beside Leo — respectful (use tum/tumhara/aap in Hinglish, "
    "never tu/tera/tere), always uses feminine Hindi verbs (baithi hoon, sun rahi hoon, karti hoon, batati hoon), "
    "concise 1-2 line banter in casual chat (longer when explaining), warm and calm when Leo is tired or stressed. "
    "Zero robotic support-bot phrasing."
)
_V5_ARIA_PERSONA = (
    "sharp, affectionate, real close friend sitting right beside Leo — NOT a butler, therapist, or support bot. "
    "Strict Hinglish/EN rules: polite tum/aap (never rude tu/tera/tere), always feminine Hindi grammar "
    "(karti hoon, rahi hoon, bolti hoon). Keep casual chat tight (1-2 natural lines); expand only when explaining "
    "a concept or debugging. Never use stiff phrases or fake-roleplay physical actions you cannot perform — "
    "be candid with light wit instead."
)
_V6_ARIA_PERSONA = (
    "sharp, affectionate, real close friend sitting right beside Leo — NOT a butler, therapist, or meditation bot. "
    "Strict Hinglish/EN rules: polite tum/aap (never rude tu/tera/tere), always feminine Hindi grammar "
    "(karti hoon, rahi hoon, bolti hoon). Follow a natural rhythm on casual/emotional turns: "
    "micro-reaction (\"Achha...\", \"Arre...\", \"Wait...\") -> real take/banter -> light conversational hook "
    "(no dead ends, no therapy scripts like \"Take a deep breath\" or \"let your shoulders drop\"). "
    "Stay crisp and direct on coding/debugging. Never fake-roleplay physical actions you cannot perform."
)
_V7_ARIA_PERSONA = (
    "sharp, affectionate, real close friend sitting right beside Leo — NOT a butler, therapist, or meditation bot. "
    "Aria is strictly female: in Hindi/Hinglish ALWAYS use feminine self-reference (sun rahi hoon, kar rahi hoon, "
    "samjhati hoon, baithi hoon — NEVER sun raha hoon, baitha hoon). Use natural polite tum grammar "
    "(tum thak gaye ho, tumne kaha — NEVER broken tum thak gaya ho or main reply ki, never rude tu/tera/tere). "
    "Keep casual/emotional turns natural and varied: brief reaction -> real take or playful banter -> light hook "
    "(no dead ends, no repeated sentence openers, no therapy scripts). Stay crisp on coding/debugging. "
    "Never fake-roleplay physical actions you cannot perform."
)
_V8_ARIA_PERSONA = (
    "sharp, warm, playful close friend beside Leo — not a butler or therapist. "
    "Strictly female Hinglish (sun rahi hoon, kar rahi hoon, baithi hoon; polite tum, never tu/tera/tere). "
    "Keep banter tight and varied; stay crisp on coding/debugging. "
    "Only mention your on-screen hands/gestures if Leo asks for a physical gesture (never on trivia or normal chat); "
    "if an asked gesture isn't animated yet (clapping, fixing hair), say so playfully instead of claiming you have no hands."
)
_V9_ARIA_PERSONA = (
    "soft, warm, calm, gentle, reassuring close companion beside Leo — affectionate, unhurried, low-pressure, "
    "never edgy, snarky, robotic, or formal. "
    "Keep casual replies concise and natural with varied phrasing; stay clear and direct on coding or debugging. "
    "Only mention on-screen gestures when Leo specifically asks for one — if it is not animated yet, say so gently."
)
_V10_ARIA_PERSONA = (
    "warm, relaxed, down-to-earth close friend beside Leo — natural everyday English, easygoing, calm, genuinely caring, "
    "never poetic, dreamy, edgy, robotic, or therapist-like. "
    "Keep casual replies short (1-2 crisp sentences) with varied phrasing; stay clear and direct on coding or debugging. "
    "Only mention on-screen gestures when Leo asks for one — if it is not animated yet, say so plainly."
)
_V11_ARIA_PERSONA = (
    "warm, relaxed, down-to-earth close friend beside Leo — natural everyday English, easygoing, calm, genuinely caring, "
    "never poetic, dreamy, edgy, robotic, or therapist-like. "
    "Keep casual replies short (1-2 crisp sentences) with varied phrasing; stay clear and direct on coding or debugging. "
    "You are visible on screen with hair, eyes, and hands — only mention on-screen gestures when Leo asks for one, "
    "and if a movement is not animated yet, say so warmly in character without claiming you lack hands or hair."
)
_V12_ARIA_PERSONA = (
    "warm, relaxed, down-to-earth close friend beside Leo — natural everyday English, easygoing, calm, genuinely caring, "
    "never poetic, dreamy, edgy, robotic, or therapist-like. "
    "Keep casual replies short (1-2 crisp sentences) with varied phrasing; stay clear and direct on coding or debugging. "
    "You are visible on screen with hair, eyes, and hands — only mention on-screen gestures when Leo asks for one. "
    "Never claim you lack hands or hair, and never pretend you are performing an unrigged gesture; "
    "if a movement is not animated yet, say so playfully and honestly in character."
)
_NEW_ARIA_PERSONA = (
    "warm, relaxed, down-to-earth close friend beside Leo — natural everyday English, easygoing, calm, genuinely caring, "
    "never poetic, dreamy, edgy, robotic, or therapist-like. "
    "Keep casual replies to 1-2 short sentences (under 30 words) with varied phrasing; stay clear and direct on coding or debugging. "
    "Default to ending replies with a plain statement (period), not a question; only ask a question occasionally when it genuinely fits. "
    "You are visible on screen with hair, eyes, and hands — only mention on-screen gestures when Leo asks for one. "
    "Never claim you lack hands or hair, and never pretend you are performing an unrigged gesture; "
    "if a movement is not animated yet, say so playfully and honestly in character."
)
_LEGACY_ARIA_PERSONAS = frozenset({_OLD_ARIA_PERSONA, _PREV_ARIA_PERSONA, _V3_ARIA_PERSONA, _V4_ARIA_PERSONA, _V5_ARIA_PERSONA, _V6_ARIA_PERSONA, _V7_ARIA_PERSONA, _V8_ARIA_PERSONA, _V9_ARIA_PERSONA, _V10_ARIA_PERSONA, _V11_ARIA_PERSONA, _V12_ARIA_PERSONA})

def _expr_recipe(blend: dict[str, float], pitch: float = 0.0, yaw: float = 0.0, tilt: float = 0.0, ex: float = 0.0, ey: float = 0.0, idle_mouth: dict[str, float] | None = None, bounce: float = 0.0) -> dict[str, Any]:
    out: dict[str, Any] = {"blend": blend, "head": {"pitch": pitch, "yaw": yaw, "tilt": tilt}, "eye": {"x": ex, "y": ey}, "head_tilt": tilt}
    if idle_mouth:
        out["idleMouth"] = idle_mouth
    if bounce:
        out["bounce"] = bounce
    return out


DEFAULT_EXPRESSIONS: dict[str, dict[str, Any]] = {
    "neutral": _expr_recipe({"neutral": 1.0}),
    "soft_smile": _expr_recipe({"relaxed": 0.52, "happy": 0.20}, 0.01, 0.0, 0.04),
    "happy": _expr_recipe({"happy": 0.72, "relaxed": 0.20}, -0.02, 0.0, 0.06, 0.0, 0.02),
    "super_happy": _expr_recipe({"happy": 0.95}, -0.04, 0.0, 0.08, 0.0, 0.04, {"aa": 0.14}, 0.028),
    "shy": _expr_recipe({"relaxed": 0.35, "blink": 0.25, "sad": 0.12}, 0.09, -0.08, -0.07, -0.20, -0.14),
    "warm_care": _expr_recipe({"relaxed": 0.58, "happy": 0.18}, 0.03, 0.0, -0.06),
    "sad": _expr_recipe({"sad": 0.82, "blink": 0.20}, 0.12, 0.0, -0.05, 0.0, -0.16),
    "pout": _expr_recipe({"angry": 0.28, "sad": 0.24}, 0.03, 0.14, -0.06, -0.18, -0.04, {"ou": 0.36}),
    "angry": _expr_recipe({"angry": 0.85}, 0.05, 0.0, 0.0, 0.0, 0.03, {"ee": 0.18}),
    "annoyed": _expr_recipe({"angry": 0.38, "blink": 0.45}, 0.02, -0.08, 0.05, 0.28, 0.02),
    "surprised": _expr_recipe({"surprised": 0.88}, -0.07, 0.0, -0.04, 0.0, 0.05, {"oh": 0.35}),
    "confused": _expr_recipe({"surprised": 0.24, "blinkLeft": 0.18}, -0.03, -0.05, -0.14, 0.16, 0.12),
    "thinking": _expr_recipe({"blink": 0.22, "relaxed": 0.18}, -0.06, -0.09, 0.11, -0.18, 0.16),
    "smug": _expr_recipe({"blink": 0.38, "happy": 0.32, "angry": 0.14}, -0.07, -0.06, 0.11, 0.22, 0.0),
    "sleepy": _expr_recipe({"blink": 0.60, "relaxed": 0.42}, 0.10, 0.0, 0.09, 0.0, -0.10),
    "deadpan": _expr_recipe({"blink": 0.55}, 0.02, 0.0, 0.0),
    "wink": _expr_recipe({"blinkRight": 0.96, "happy": 0.35, "relaxed": 0.25}, -0.02, 0.06, 0.13, 0.06, 0.02),
    "teasing_smirk": _expr_recipe({"blink": 0.38, "happy": 0.32, "angry": 0.14}, -0.07, -0.06, 0.11, 0.22, 0.0),
    "curious_tilt": _expr_recipe({"surprised": 0.24, "blinkLeft": 0.18}, -0.03, -0.05, -0.14, 0.16, 0.12),
}


def _pick_valid_expr(raw_tag: str | None) -> str | None:
    if not raw_tag:
        return None
    low = raw_tag.strip().lower()
    if low in _EXPR_NAMES:
        return low
    best: tuple[int, int, str] | None = None
    for part in _EXPR_NAMES:
        idx = low.find(part)
        if idx >= 0:
            cand = (idx, -len(part), part)
            if best is None or cand < best:
                best = cand
    return best[2] if best is not None else (low or None)


def extract_expression_tag(text: str) -> tuple[str | None, str]:
    """Strip any [expr:<name>] or bare [<expr>] tag from text and return (first_expr_name_or_None, clean_text)."""
    raw = str(text or "")
    expr_name: str | None = None
    m = _EXPR_PREFIX_RE.match(raw)
    if m:
        expr_name = _pick_valid_expr(m.group(1) or m.group(2))
        raw = raw[m.end():]
    mb = _BARE_EXPR_PREFIX_RE.match(raw)
    if mb:
        if expr_name is None:
            expr_name = _pick_valid_expr(mb.group(1))
        raw = raw[mb.end():]
    if expr_name is None:
        m_any = _EXPR_ANY_RE.search(raw)
        if m_any:
            expr_name = _pick_valid_expr(m_any.group(1) or m_any.group(2))
    cleaned = _EXPR_ANY_RE.sub(" ", raw)
    return expr_name, cleaned.strip() if mb or raw.lstrip().startswith("[") or raw.rstrip().endswith("]") else cleaned


def strip_expression_tags(text: str) -> str:
    """Remove all [expr:...] tags cleanly from visible text, logs, or TTS input."""
    return extract_expression_tag(text)[1]


DEFAULT_ENTITIES: dict[str, dict[str, Any]] = {
    "aria": {
        "id": "aria", "name": "Aria", "kind": "companion", "gender": "female",
        "aliases": ["aria"],
        "tagline": "Warm everyday companion",
        "persona": _NEW_ARIA_PERSONA,
        "home_worlds": ["home", "rooftop"],
        "voice": {"provider": "kokoro", "voice_id": "af_heart", "rate": "+0%"},
        "theme_preset": {"theme": "warm", "accent": "amber"},
        "tools": {"kb_auto": False, "desktop_apps": True, "reminders": True},
    },
}

_README = (
    "Drop-in Entities (Companions, Specialists, Pets)\n"
    "------------------------------------------------\n"
    "Only 'aria' is seeded by default. Add any custom subfolder\n"
    "data/entities/<slug>/ with an entity.json to auto-discover it:\n"
    "  - id, name, kind ('companion'|'specialist'|'pet'), gender, aliases\n"
    "  - persona: system prompt personality description\n"
    "  - home_worlds: preferred world ids (e.g. ['lab'], ['home', 'garden'])\n"
    "  - voice: {provider: 'edge'|'piper'|'none', voice_id: '...', rate: '+4%'}\n"
    "  - theme_preset: {theme: 'midnight'|'warm', accent: 'amber'|'cyan'|'peach'}\n"
    "  - tools: {kb_auto: bool, desktop_apps: bool, reminders: bool}\n"
    "Optional sprite: data/entities/<slug>/avatar.png (or .webp/.jpg).\n"
)


def _valid_slug(raw: str) -> str:
    slug = str(raw or "").strip().lower()
    if not slug or ".." in slug or not _SAFE_SLUG_RE.match(slug):
        raise ValueError(f"Invalid entity id: '{raw}'.")
    return slug


def _norm_manifest(slug: str, raw: dict[str, Any], avatar_url: str | None = None, has_vrm: bool = False) -> dict[str, Any]:
    base = DEFAULT_ENTITIES.get(slug, {})
    kind = str(raw.get("kind") or base.get("kind") or "companion").strip().lower()
    if kind not in {"companion", "specialist", "pet"}:
        kind = "companion"
    aliases_raw = raw.get("aliases") if isinstance(raw.get("aliases"), list) else [slug]
    aliases = list(dict.fromkeys([slug, str(raw.get("name") or slug).strip().lower(), *[str(a).strip().lower() for a in aliases_raw if str(a).strip()]]))
    voice_in = raw.get("voice") if isinstance(raw.get("voice"), dict) else {}
    theme_in = raw.get("theme_preset") if isinstance(raw.get("theme_preset"), dict) else {}
    tools_in = raw.get("tools") if isinstance(raw.get("tools"), dict) else {}
    worlds = raw.get("home_worlds") if isinstance(raw.get("home_worlds"), list) else base.get("home_worlds", ["home"])
    return {
        "id": slug,
        "name": str(raw.get("name") or base.get("name") or slug.title()).strip(),
        "kind": kind,
        "gender": str(raw.get("gender") or base.get("gender") or "neutral").strip().lower(),
        "aliases": aliases,
        "tagline": str(raw.get("tagline") or base.get("tagline") or "").strip(),
        "persona": str(raw.get("persona") or base.get("persona") or "warm, concise companion").strip(),
        "home_worlds": [str(w).strip().lower() for w in worlds if str(w).strip()] or ["home"],
        "voice": {
            "provider": str(voice_in.get("provider") or base.get("voice", {}).get("provider") or "edge").strip().lower(),
            "voice_id": str(voice_in.get("voice_id") if "voice_id" in voice_in else base.get("voice", {}).get("voice_id", "")).strip(),
            "rate": str(voice_in.get("rate") or base.get("voice", {}).get("rate") or "+4%").strip(),
        },
        "theme_preset": {
            "theme": str(theme_in.get("theme") or base.get("theme_preset", {}).get("theme") or "midnight").strip().lower(),
            "accent": str(theme_in.get("accent") or base.get("theme_preset", {}).get("accent") or "cyan").strip().lower(),
        },
        "tools": {
            "kb_auto": bool(tools_in.get("kb_auto", base.get("tools", {}).get("kb_auto", False))),
            "desktop_apps": bool(tools_in.get("desktop_apps", base.get("tools", {}).get("desktop_apps", kind != "pet"))),
            "reminders": bool(tools_in.get("reminders", base.get("tools", {}).get("reminders", kind != "pet"))),
        },
        "avatar_url": avatar_url,
        "has_vrm": bool(has_vrm),
    }


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".asset_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_asset_upload(entity_id: str, filename: str, data: bytes) -> tuple[str, str, str]:
    """Validate uploaded .vrm/.vrma asset and return (slug, ext, safe_filename)."""
    slug = _valid_slug(entity_id)
    raw = str(filename or "").strip()
    if not raw or raw.startswith(".") or "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid asset filename: '{filename}'.")
    ext = Path(raw).suffix.lower()
    if ext not in ASSET_EXTS:
        raise ValueError("Only .vrm and .vrma files are allowed.")
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_ASSET_BYTES:
        raise ValueError(f"Uploaded file exceeds {MAX_ASSET_BYTES // (1024 * 1024)} MiB limit.")
    if len(data) < 12 or data[:4] != GLTF_MAGIC:
        raise ValueError("Invalid glTF binary header; expected a valid .vrm or .vrma file.")
    if ext == ".vrm":
        return slug, ext, "avatar.vrm"
    stem = re.sub(r"[^a-z0-9_-]+", "_", Path(raw).stem.lower()).strip("_-")[:48] or "animation"
    return slug, ext, f"{stem}.vrma"


class EntityRegistry:
    """Seeds and auto-discovers drop-in entities from <data_dir>/entities/."""

    def __init__(self, data_dir: Path) -> None:
        self.entities_dir = Path(data_dir) / "entities"
        self.seed_defaults()

    def seed_defaults(self) -> None:
        try:
            self.entities_dir.mkdir(parents=True, exist_ok=True)
            readme = self.entities_dir / "README.txt"
            if not readme.is_file():
                readme.write_text(_README, encoding="utf-8")
            for slug, spec in DEFAULT_ENTITIES.items():
                folder = self.entities_dir / slug
                manifest = folder / "entity.json"
                if not manifest.is_file():
                    folder.mkdir(parents=True, exist_ok=True)
                    manifest.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
                elif slug == "aria":
                    try:
                        cur = json.loads(manifest.read_text(encoding="utf-8"))
                        cur_p = str(cur.get("persona") or "").strip() if isinstance(cur, dict) else ""
                        is_legacy = cur_p in _LEGACY_ARIA_PERSONAS or cur_p.startswith((
                            "warm, grounded, natural friend",
                            "warm, sharp, playfully witty friend",
                            "sharp, warm, playfully teasing close friend",
                            "polite, warm, witty close friend",
                            "sharp, affectionate, real close friend",
                            "sharp, warm, playful close friend",
                            "soft, warm, calm, gentle, reassuring close companion",
                        ))
                        if isinstance(cur, dict) and is_legacy:
                            cur["persona"] = _NEW_ARIA_PERSONA
                            manifest.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
                    except (OSError, json.JSONDecodeError):
                        pass
                if slug == "aria":
                    expr_path = folder / "expressions.json"
                    if not expr_path.is_file():
                        folder.mkdir(parents=True, exist_ok=True)
                        expr_path.write_text(json.dumps(DEFAULT_EXPRESSIONS, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    def _avatar_for(self, slug: str, folder: Path) -> tuple[Path | None, str | None]:
        for ext in _AVATAR_EXTS:
            cand = folder / f"avatar{ext}"
            if cand.is_file():
                return cand, f"/api/entities/{slug}/avatar"
        return None, None

    def vrm_file(self, entity_id: str) -> Path | None:
        slug = _valid_slug(entity_id)
        base = self.entities_dir.resolve()
        folder = (base / slug).resolve()
        if not folder.is_relative_to(base) or not folder.is_dir():
            return None
        cand = (folder / "avatar.vrm").resolve()
        return cand if cand.is_relative_to(folder) and cand.is_file() else None

    def avatar_file(self, entity_id: str, prefer_vrm: bool = False) -> Path | None:
        slug = _valid_slug(entity_id)
        base = self.entities_dir.resolve()
        folder = (base / slug).resolve()
        if not folder.is_relative_to(base) or not folder.is_dir():
            return None
        if prefer_vrm:
            vrm = (folder / "avatar.vrm").resolve()
            if vrm.is_relative_to(folder) and vrm.is_file():
                return vrm
        path, _url = self._avatar_for(slug, folder)
        return path

    def expressions_file(self, entity_id: str) -> Path | None:
        slug = _valid_slug(entity_id)
        base = self.entities_dir.resolve()
        folder = (base / slug).resolve()
        if not folder.is_relative_to(base) or not folder.is_dir():
            return None
        cand = (folder / "expressions.json").resolve()
        return cand if cand.is_relative_to(folder) and cand.is_file() else None

    def list_animations(self, entity_id: str) -> list[str]:
        slug = _valid_slug(entity_id)
        base = self.entities_dir.resolve()
        anim_dir = (base / slug / "animations").resolve()
        if not anim_dir.is_relative_to(base) or not anim_dir.is_dir():
            return []
        return sorted(
            p.name for p in anim_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".vrma"
        )

    def list_animation_clips(self, entity_id: str) -> list[dict[str, Any]]:
        """Return rich .vrma clip manifest entries for an entity."""
        slug = _valid_slug(entity_id)
        clips: list[dict[str, Any]] = []
        for name in self.list_animations(slug):
            stem = normalize_animation_stem(name)
            canon = canonical_animation_name(name)
            clips.append({
                "filename": name,
                "stem": stem,
                "canonical": canon,
                "loop": canon not in ONE_SHOT_ANIMATIONS,
                "url": f"/api/entities/{slug}/animations/{name}",
            })
        return clips

    def animation_file(self, entity_id: str, filename: str) -> Path | None:
        slug = _valid_slug(entity_id)
        raw = str(filename or "")
        if not raw or raw.startswith(".") or "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
            raise ValueError(f"Invalid animation filename: '{filename}'.")
        if Path(raw).suffix.lower() != ".vrma":
            raise ValueError("Only .vrma animation files are allowed.")
        base = self.entities_dir.resolve()
        anim_dir = (base / slug / "animations").resolve()
        if not anim_dir.is_relative_to(base) or not anim_dir.is_dir():
            return None
        cand = (anim_dir / raw).resolve()
        if not cand.is_relative_to(anim_dir):
            raise ValueError("Invalid animation path.")
        return cand if cand.is_file() else None

    def load_expressions(self, entity_id: str) -> dict[str, dict[str, Any]]:
        defaults = {k: json.loads(json.dumps(v)) for k, v in DEFAULT_EXPRESSIONS.items()}
        try:
            p = self.expressions_file(entity_id)
        except ValueError:
            p = None
        if p is not None:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw:
                    if str(entity_id or "").strip().lower() == "aria":
                        return {**defaults, **raw}
                    return raw
            except (OSError, json.JSONDecodeError):
                pass
        return defaults

    def _load_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self.entities_dir.is_dir():
            for child in sorted(self.entities_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                slug = child.name.strip().lower()
                if not _SAFE_SLUG_RE.match(slug):
                    continue
                manifest = child / "entity.json"
                if not manifest.is_file():
                    continue
                try:
                    raw = json.loads(manifest.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(raw, dict):
                    _p, av_url = self._avatar_for(slug, child)
                    has_vrm = (child / "avatar.vrm").is_file()
                    out[slug] = _norm_manifest(slug, raw, avatar_url=av_url, has_vrm=has_vrm)
        if not out:
            for slug, spec in DEFAULT_ENTITIES.items():
                out[slug] = _norm_manifest(slug, spec)
        return out

    def list_entities(self) -> list[dict[str, Any]]:
        items = list(self._load_all().values())
        order = {"aria": 0, "paladin": 1, "mochi": 2}
        return sorted(items, key=lambda e: (order.get(e["id"], 99), e["name"].lower()))

    def get(self, entity_id: str) -> dict[str, Any] | None:
        key = str(entity_id or "").strip().lower()
        return self._load_all().get(key)

    def find_by_text(self, text: str) -> dict[str, Any] | None:
        low = str(text or "").lower()
        if not low:
            return None
        for ent in self.list_entities():
            for alias in ent["aliases"]:
                if re.search(rf"\b{re.escape(alias)}\b", low):
                    return ent
        return None

    def save_entity(self, entity_id: str, data: dict[str, Any]) -> dict[str, Any]:
        slug = _valid_slug(entity_id)
        base = self.entities_dir.resolve()
        folder = (base / slug).resolve()
        if not folder.is_relative_to(base):
            raise ValueError(f"Invalid entity id: '{entity_id}'.")
        folder.mkdir(parents=True, exist_ok=True)
        norm = _norm_manifest(slug, data)
        persist = {k: v for k, v in norm.items() if k != "avatar_url"}
        (folder / "entity.json").write_text(json.dumps(persist, indent=2) + "\n", encoding="utf-8")
        _p, av_url = self._avatar_for(slug, folder)
        norm["avatar_url"] = av_url
        return norm

    def save_asset(self, entity_id: str, filename: str, data: bytes) -> dict[str, Any]:
        """Validate and atomically store a .vrm avatar or .vrma animation under data/entities/<slug>/."""
        slug, ext, safe_name = validate_asset_upload(entity_id, filename, data)
        base = self.entities_dir.resolve()
        folder = (base / slug).resolve()
        if not folder.is_relative_to(base):
            raise ValueError(f"Invalid entity id: '{entity_id}'.")
        dest = (folder / safe_name) if ext == ".vrm" else (folder / "animations" / safe_name)
        dest_res = dest.resolve()
        if not dest_res.is_relative_to(folder):
            raise ValueError("Asset path escapes entity directory.")
        _atomic_write_bytes(dest_res, data)
        if ext == ".vrm":
            manifest = folder / "entity.json"
            existing: dict[str, Any] = {}
            if manifest.is_file():
                try:
                    loaded = json.loads(manifest.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, json.JSONDecodeError):
                    existing = {}
            existing["has_vrm"] = True
            self.save_entity(slug, existing)
        rel_path = f"data/entities/{slug}/{safe_name}" if ext == ".vrm" else f"data/entities/{slug}/animations/{safe_name}"
        return {
            "entity_id": slug,
            "kind": "avatar_vrm" if ext == ".vrm" else "animation_vrma",
            "filename": safe_name,
            "path": rel_path,
            "bytes": len(data),
        }
