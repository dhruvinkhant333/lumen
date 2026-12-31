"""Offline speech-to-text wrapper backed by faster-whisper (lazy-loaded)."""

from __future__ import annotations

import importlib.util
import inspect
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_ALLOWED_LANGUAGES = {"en"}
ALLOWED_STT_MODELS = ("small.en", "base.en")
MAX_HOTWORDS_TOKENS = 223
DEFAULT_STT_PROMPT = (
    "Aria, Leo, STT, TTS, Kokoro, Ollama, Whisper, Python, VRM, Linux, "
    "wave, clap, bow, walk, backflip, salute, samba, hip-hop, catwalk, shrug, cross arms, smile, wink, tests."
)
DEFAULT_VAD_PARAMS: dict[str, int | float] = {
    "threshold": 0.35,
    "min_silence_duration_ms": 300,
    "speech_pad_ms": 250,
}
_MODEL_CACHE: dict[str, Any] = {}


class STTError(RuntimeError):
    """Raised when local speech-to-text fails or is unavailable."""


def is_stt_available() -> bool:
    """Return True if faster-whisper can be found without importing it."""
    return importlib.util.find_spec("faster_whisper") is not None


def clear_stt_cache() -> None:
    """Drop cached Whisper model instances."""
    _MODEL_CACHE.clear()


def _load_model(model_size: str) -> Any:
    """Lazy-import faster-whisper and return a cached CPU int8 model."""
    cached = _MODEL_CACHE.get(model_size)
    if cached is not None:
        return cached
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise STTError(
            "faster-whisper is not installed. Run with .venv Python."
        ) from exc
    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        cpu_threads=min(8, os.cpu_count() or 4),
    )
    _MODEL_CACHE[model_size] = model
    return model


def prewarm_async(model_size: str = "small.en") -> bool:
    """Pre-load the Whisper CPU int8 model once in a daemon thread (0ms Turn-1 load overhead)."""
    if not is_stt_available():
        return False
    target = str(model_size or "small.en").strip() or "small.en"

    def _warm() -> None:
        try:
            _load_model(target)
            print(f"[STT] whisper pre-warmed ({Path(target).name})", flush=True)
        except Exception as exc:
            print(f"[STT] whisper pre-warm skipped ({type(exc).__name__}: {exc})", flush=True)

    threading.Thread(target=_warm, name="whisper-prewarm", daemon=True).start()
    return True


def _estimate_tokens(text: str, tokenizer: Any = None) -> int:
    if tokenizer is not None:
        try:
            enc = tokenizer.encode(text)
            if hasattr(enc, "ids"):
                return len(enc.ids)
            if isinstance(enc, (list, tuple)):
                return len(enc)
        except Exception:
            pass
    # Conservative stdlib estimate when no HF tokenizer is attached (approx 1 token / 3 chars).
    return max(1, len(text.split()), (len(text) + 2) // 3)


def fit_stt_hotwords(
    terms: str | Sequence[str] | None,
    tokenizer: Any = None,
    max_tokens: int = MAX_HOTWORDS_TOKENS,
) -> str:
    """Deduplicate and pack whole hotword terms into a comma-separated string within max_tokens."""
    if not terms or max_tokens <= 0:
        return ""
    raw_items = [t.strip() for t in terms.split(",")] if isinstance(terms, str) else [str(t or "").strip() for t in terms]
    seen: set[str] = set()
    kept: list[str] = []
    for item in raw_items:
        clean = " ".join(item.split())
        if not clean:
            continue
        low = clean.lower()
        if low in seen:
            continue
        candidate = ", ".join((*kept, clean)) if kept else clean
        if _estimate_tokens(candidate, tokenizer) > max_tokens:
            continue
        seen.add(low)
        kept.append(clean)
    return ", ".join(kept)


def transcribe_wav(
    wav_path: str | Path,
    model_size: str = "small.en",
    language: str | None = "en",
    beam_size: int = 1,
    initial_prompt: str | None = DEFAULT_STT_PROMPT,
    condition_on_previous_text: bool = False,
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 2,
    hotwords: str | Sequence[str] | None = None,
    prefix: str | None = None,
) -> tuple[str, str]:
    """Transcribe a WAV file locally in English and return (transcript, 'en')."""
    eff_lang = "en" if language is None else str(language).strip().lower()
    if eff_lang not in _ALLOWED_LANGUAGES:
        raise STTError(
            f"Unsupported language {language!r}. English-only mode expects 'en'."
        )
    path = Path(wav_path)
    if not path.exists():
        raise STTError(f"Audio file not found: {path}")

    model = _load_model(model_size)
    core_kwargs: dict[str, Any] = {
        "language": "en",
        "vad_filter": True,
        "beam_size": beam_size,
    }
    opt_kwargs: dict[str, Any] = {
        "vad_parameters": dict(DEFAULT_VAD_PARAMS),
        "condition_on_previous_text": condition_on_previous_text,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
    }
    if initial_prompt:
        opt_kwargs["initial_prompt"] = initial_prompt
    if prefix:
        opt_kwargs["prefix"] = prefix
    elif hotwords:
        hw_str = fit_stt_hotwords(
            hotwords,
            tokenizer=getattr(model, "hf_tokenizer", None),
            max_tokens=MAX_HOTWORDS_TOKENS,
        )
        if hw_str:
            opt_kwargs["hotwords"] = hw_str
    try:
        params = inspect.signature(model.transcribe).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for k, v in opt_kwargs.items():
            if has_var_kw or k in params:
                core_kwargs[k] = v
    except (TypeError, ValueError):
        core_kwargs.update(opt_kwargs)
    segments, info = model.transcribe(str(path), **core_kwargs)
    parts = [text for seg in segments if (text := seg.text.strip())]
    transcript = " ".join(parts)
    detected = "en"
    return transcript, detected
