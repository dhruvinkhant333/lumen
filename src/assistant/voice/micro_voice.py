"""Cached short Kokoro micro-voice WAV clips (0 MB VRAM, versioned cache, polished PCM, 204 fallback)."""

from __future__ import annotations

from array import array
import hashlib
import io
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Callable
import wave

from assistant.voice.providers import kokoro_provider

MICRO_VOICE_VERSION = "v3"
MICRO_VOICE_CUES: dict[str, str] = {
    "hey": "Hey.",
    "hmm": "Okay.",
    "hehe": "Hey now.",
    "ooh": "Oh.",
    "nice": "Nice.",
    "hmph": "Come on.",
    "yay": "Awesome.",
    "got_it": "Got it.",
}
_CUSTOM_EXT_MIME: tuple[tuple[str, str], ...] = (
    (".wav", "audio/wav"),
    (".ogg", "audio/ogg"),
    (".mp3", "audio/mpeg"),
)
_CUE_EXPRESSION: dict[str, str] = {
    "hey": "soft_smile",
    "hmm": "soft_smile",
    "hehe": "soft_smile",
    "ooh": "soft_smile",
    "nice": "happy",
    "hmph": "pout",
    "yay": "happy",
    "got_it": "soft_smile",
}

_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_CUE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _cue_lock(entity_id: str, cue: str) -> threading.Lock:
    key = (entity_id, cue)
    with _LOCKS_GUARD:
        lock = _CUE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CUE_LOCKS[key] = lock
        return lock


def validate_entity_id(entity_id: str) -> str:
    slug = str(entity_id or "").strip().lower()
    if not slug or ".." in slug or "/" in slug or "\\" in slug or "\x00" in slug or not _SAFE_SLUG_RE.match(slug):
        raise ValueError(f"Invalid entity id: '{entity_id}'.")
    return slug


def validate_cue(cue: str) -> str:
    raw = str(cue or "").strip().lower()
    if not raw or ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw or raw not in MICRO_VOICE_CUES:
        raise ValueError(f"Invalid micro-voice cue: '{cue}'.")
    return raw


def resolve_voice_settings(cfg: Any, entity: dict[str, Any] | None, cue: str) -> tuple[str, float, str]:
    """Return (voice_id, speed, expression) matching the entity/app Kokoro config."""
    valid_cue = validate_cue(cue)
    expr = _CUE_EXPRESSION.get(valid_cue, "soft_smile")
    ent_voice = (entity or {}).get("voice") or {}
    ent_vid = str(ent_voice.get("voice_id") or "").strip()
    cfg_vid = str(getattr(cfg, "voice_kokoro_voice", "af_heart") or "af_heart").strip()
    use_voice = ent_vid if ent_vid in kokoro_provider.KOKORO_VOICES else (cfg_vid or "af_heart")
    raw_speed = kokoro_provider.speed_for_expression(expr, default_speed=0.98)
    speed = max(0.95, min(1.01, float(raw_speed)))
    return use_voice, speed, expr


def cache_hash(cue: str, voice_id: str, speed: float) -> str:
    phrase = MICRO_VOICE_CUES[validate_cue(cue)]
    digest = hashlib.sha256(f"{MICRO_VOICE_VERSION}|{phrase}|{voice_id}|{speed:.2f}|en-us".encode("utf-8")).hexdigest()
    return digest[:8]


def polish_pcm_s16(
    pcm: bytes,
    sample_rate: int = kokoro_provider.KOKORO_SAMPLE_RATE,
    *,
    trim_margin_ms: int = 30,
    fade_in_ms: int = 25,
    fade_out_ms: int = 40,
    peak_db: float = -6.0,
    lowpass_hz: float = 6200.0,
    silence_thresh: int = 280,
) -> bytes:
    """Trim dead air, soften sibilance (~6.2 kHz LPF), normalize to ~-6 dB, and apply 25ms/40ms fades."""
    if len(pcm) < 4:
        return pcm
    sr = max(1, int(sample_rate or kokoro_provider.KOKORO_SAMPLE_RATE))
    usable = len(pcm) - (len(pcm) % 2)
    samples = array("h")
    samples.frombytes(pcm[:usable])
    if not samples:
        return pcm

    # 1) Safe silence trim preserving ~30ms breath margin at head and tail.
    first_idx = 0
    last_idx = len(samples) - 1
    while first_idx < last_idx and abs(samples[first_idx]) <= silence_thresh:
        first_idx += 1
    while last_idx > first_idx and abs(samples[last_idx]) <= silence_thresh:
        last_idx -= 1
    if first_idx < last_idx:
        margin = max(1, int(sr * trim_margin_ms / 1000))
        start = max(0, first_idx - margin)
        end = min(len(samples), last_idx + 1 + margin)
        samples = samples[start:end]

    n = len(samples)
    if n == 0:
        return pcm

    # 2) Gentle single-pole low-pass warmth filter (~6.2 kHz cutoff) to tame harsh TTS sibilance.
    if lowpass_hz > 0 and lowpass_hz < sr * 0.48:
        alpha = math.exp(-2.0 * math.pi * float(lowpass_hz) / float(sr))
        one_minus = 1.0 - alpha
        prev = float(samples[0])
        for i in range(n):
            prev = one_minus * float(samples[i]) + alpha * prev
            iv = int(round(prev))
            samples[i] = -32767 if iv < -32767 else (32767 if iv > 32767 else iv)

    # 3) Softer peak normalization (~-6.0 dB => ~0.501 full scale).
    peak = max((abs(s) for s in samples), default=0)
    target_peak = 32767.0 * (10.0 ** (float(peak_db) / 20.0))
    gain = (target_peak / peak) if peak > 128 else 1.0
    if gain != 1.0:
        for i in range(n):
            v = int(round(samples[i] * gain))
            samples[i] = -32767 if v < -32767 else (32767 if v > 32767 else v)

    # 4) Soft 25ms linear fade-in & 40ms fade-out (zero hard attack or tail click).
    fi_n = min(n // 2, max(1, int(sr * fade_in_ms / 1000)))
    fo_n = min(n // 2, max(1, int(sr * fade_out_ms / 1000)))
    for i in range(fi_n):
        samples[i] = int(round(samples[i] * ((i + 1) / float(fi_n))))
    for i in range(fo_n):
        samples[n - 1 - i] = int(round(samples[n - 1 - i] * ((i + 1) / float(fo_n))))

    return samples.tobytes()


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = kokoro_provider.KOKORO_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate or kokoro_provider.KOKORO_SAMPLE_RATE))
        wf.writeframes(pcm)
    return buf.getvalue()


def _atomic_write_and_cleanup(target: Path, data: bytes, cue: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sfx_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    # Remove stale unversioned or outdated hashed clips for this cue.
    stale_exact = target.parent / f"{cue}.wav"
    if stale_exact != target and stale_exact.is_file():
        try:
            stale_exact.unlink(missing_ok=True)
        except OSError:
            pass
    for old in target.parent.glob(f"{cue}_*.wav"):
        if old != target:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass


def micro_voice_path(
    data_dir: Path,
    entity_id: str,
    cue: str,
    *,
    version_hash: str | None = None,
) -> Path:
    slug = validate_entity_id(entity_id)
    valid_cue = validate_cue(cue)
    base = (Path(data_dir) / "entities").resolve()
    sfx_dir = (base / slug / "sfx").resolve()
    if not sfx_dir.is_relative_to(base):
        raise ValueError("Invalid micro-voice path.")
    fname = f"{valid_cue}_{version_hash}.wav" if version_hash else f"{valid_cue}.wav"
    target = (sfx_dir / fname).resolve()
    if not target.is_relative_to(sfx_dir):
        raise ValueError("Invalid micro-voice path.")
    return target


def find_custom_micro_voice(data_dir: Path, entity_id: str, cue: str) -> tuple[Path, str] | None:
    """Return (path, mime_type) if a user-provided custom clip exists in sfx/custom/."""
    slug = validate_entity_id(entity_id)
    valid_cue = validate_cue(cue)
    base = (Path(data_dir) / "entities").resolve()
    custom_dir = (base / slug / "sfx" / "custom").resolve()
    if not custom_dir.is_relative_to(base) or not custom_dir.is_dir():
        return None
    for ext, mime in _CUSTOM_EXT_MIME:
        cand = (custom_dir / f"{valid_cue}{ext}").resolve()
        if not cand.is_relative_to(custom_dir):
            raise ValueError("Invalid custom micro-voice path.")
        if cand.is_file():
            return cand, mime
    return None


def resolve_micro_voice_with_source(
    cfg: Any,
    entity_id: str,
    cue: str,
    *,
    entity: dict[str, Any] | None = None,
    synth_fn: Callable[[str, Any], bytes] | None = None,
    available_fn: Callable[[Any], bool] | None = None,
) -> tuple[int, bytes, str, str]:
    """Return (status_code, audio_bytes, content_type, source) where source is 'custom' | 'tts' | ''.

    Raises ValueError for invalid entity_id or cue (caller returns 400).
    Checks data/entities/<id>/sfx/custom/<cue>.{wav,ogg,mp3} before cache/Kokoro.
    Returns (204, b"", "", "") cleanly when Kokoro is unavailable or synthesis fails.
    """
    slug = validate_entity_id(entity_id)
    valid_cue = validate_cue(cue)
    data_dir = Path(getattr(cfg, "data_dir", Path("data")))
    custom = find_custom_micro_voice(data_dir, slug, valid_cue)
    if custom is not None:
        cpath, cmime = custom
        try:
            cdata = cpath.read_bytes()
            if cdata:
                return 200, cdata, cmime, "custom"
        except OSError:
            pass

    voice_id, speed, expr = resolve_voice_settings(cfg, entity, valid_cue)
    vhash = cache_hash(valid_cue, voice_id, speed)
    target = micro_voice_path(data_dir, slug, valid_cue, version_hash=vhash)
    if target.is_file():
        try:
            cached = target.read_bytes()
            if cached:
                return 200, cached, "audio/wav", "tts"
        except OSError:
            pass
    with _cue_lock(slug, valid_cue):
        if target.is_file():
            try:
                cached = target.read_bytes()
                if cached:
                    return 200, cached, "audio/wav", "tts"
            except OSError:
                pass
        phrase = MICRO_VOICE_CUES[valid_cue]
        try:
            if synth_fn is not None:
                wav_bytes = synth_fn(phrase, cfg)
            else:
                check_ok = available_fn or kokoro_provider.is_available
                if not check_ok(cfg):
                    return 204, b"", "", ""
                pcm, _dur_ms, _cues = kokoro_provider.synthesize_pcm(
                    phrase, cfg, voice=voice_id, expression=expr,
                )
                polished = polish_pcm_s16(pcm, kokoro_provider.KOKORO_SAMPLE_RATE)
                wav_bytes = _pcm_to_wav_bytes(polished, kokoro_provider.KOKORO_SAMPLE_RATE)
            if not wav_bytes:
                return 204, b"", "", ""
            _atomic_write_and_cleanup(target, wav_bytes, valid_cue)
            return 200, wav_bytes, "audio/wav", "tts"
        except Exception:
            return 204, b"", "", ""


def resolve_micro_voice(
    cfg: Any,
    entity_id: str,
    cue: str,
    *,
    entity: dict[str, Any] | None = None,
    synth_fn: Callable[[str, Any], bytes] | None = None,
    available_fn: Callable[[Any], bool] | None = None,
) -> tuple[int, bytes, str]:
    """Backward-compatible 3-tuple wrapper returning (status_code, audio_bytes, content_type)."""
    code, data, ctype, _source = resolve_micro_voice_with_source(
        cfg, entity_id, cue, entity=entity, synth_fn=synth_fn, available_fn=available_fn,
    )
    return code, data, ctype
