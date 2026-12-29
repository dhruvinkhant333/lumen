"""Local CPU Kokoro-ONNX TTS provider (lazy-loaded, 0 MB GPU VRAM, create_timed cues)."""
from __future__ import annotations
from array import array
from collections.abc import Callable
import importlib.util, os, queue, re, shutil, subprocess, threading, time
from pathlib import Path
from typing import Any

from assistant.config import Config
from assistant.entities.registry import _EXPR_NAMES
from assistant.ui.envelope import join_stream_chunk
from assistant.voice.tts import TTSError, compress_pauses, pcm_duration_ms, strip_markdown

KOKORO_SAMPLE_RATE = 24000
KOKORO_VOICES: tuple[str, ...] = ("af_heart", "af_bella", "af_sky", "af_nova")
KOKORO_SPEED_MAP: dict[str, float] = {
    "happy": 1.01, "super_happy": 1.01, "surprised": 1.01, "teasing_smirk": 1.01, "smug": 1.0,
    "curious_tilt": 0.99, "confused": 0.98, "shy": 0.95, "warm_care": 0.93, "sleepy": 0.93,
    "sad": 0.93, "pout": 0.97, "angry": 1.01, "annoyed": 0.98, "deadpan": 0.95, "wink": 1.0,
    "thinking": 0.97, "focused": 0.97, "neutral": 0.97, "soft_smile": 0.97,
}
_SENT_RE = re.compile(r"[^.!?\n]+[.!?]*")
_FIRST_SENT_END_RE = re.compile(r"[.!?\n]+(?:\s+|$)")
_CLAUSE_BREAK_RE = re.compile(r"(?:--|[—;,:])(?:\s+)")
_WORD_RE = re.compile(r"\S+")
_EXPR_ALT = "|".join(sorted(_EXPR_NAMES, key=len, reverse=True))
_SNAKE_EXPR_ALT = "|".join(sorted((e for e in _EXPR_NAMES if "_" in e), key=len, reverse=True))
_STAGE_TAG_RE = re.compile(rf"\s*\[(?:expr\s*:\s*[a-z0-9_-]+|(?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))*)\]\s*", re.IGNORECASE)
_STAGE_TAG_FIND_RE = re.compile(rf"\[(?:expr\s*:\s*([a-z0-9_-]+)|((?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))*))\]", re.IGNORECASE)
_BARE_STAGE_PREFIX_RE = re.compile(rf"^\s*(?:(?:{_EXPR_ALT})(?:_(?:{_EXPR_ALT}))+|{_SNAKE_EXPR_ALT})(?:\s*[:—\-]\s*|\s+|$)", re.IGNORECASE)
_PARTIAL_STAGE_TAG_RE = re.compile(r"\[[a-z0-9_:]{0,28}$", re.IGNORECASE)
_EXPR_ALIAS_LOCAL = {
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
_EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\U00002600-\U000027BF"
    "\U00002300-\U000023FF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3]+",
    flags=re.UNICODE,
)
_MD_STRIP_RE = re.compile(r"[*`#]+")
_INVISIBLE_FMT_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]+")
_WS_RE = re.compile(r"\s+")
_PHONEME_VISEME_MAP: dict[str, tuple[str, float]] = {
    "a": ("aa", 0.95), "ɑ": ("aa", 0.95), "æ": ("aa", 0.92), "ʌ": ("aa", 0.85),
    "ə": ("aa", 0.65), "ɐ": ("aa", 0.68), "ɚ": ("aa", 0.62), "ɜ": ("aa", 0.72), "ᵻ": ("aa", 0.58),
    "e": ("ee", 0.80), "ɛ": ("ee", 0.82), "ɪ": ("ee", 0.70),
    "i": ("ih", 0.86), "j": ("ih", 0.52), "s": ("ih", 0.36), "z": ("ih", 0.36), "ʃ": ("ih", 0.42), "ʒ": ("ih", 0.40),
    "o": ("oh", 0.90), "ɔ": ("oh", 0.88), "ɒ": ("oh", 0.86),
    "u": ("ou", 0.92), "ʊ": ("ou", 0.86), "w": ("ou", 0.74),
    "p": ("sil", 0.0), "b": ("sil", 0.0), "m": ("sil", 0.0),
    " ": ("sil", 0.0), ",": ("sil", 0.0), ".": ("sil", 0.0), "!": ("sil", 0.0), "?": ("sil", 0.0),
    ";": ("sil", 0.0), ":": ("sil", 0.0), "—": ("sil", 0.0), "-": ("sil", 0.0),
}
_SKIP_PHONEMES = frozenset({"ˈ", "ˌ", "ː", "ˑ"})
_LOCK = threading.Lock()
_CACHE_KEY: tuple[str, str] | None = None
_CACHE_OBJ: Any = None


def _resolve_expr_local(raw_tag: str | None) -> str | None:
    tok = str(raw_tag or "").strip().lower()
    if not tok:
        return None
    if tok in _EXPR_ALIAS_LOCAL:
        return _EXPR_ALIAS_LOCAL[tok]
    if tok in _EXPR_NAMES:
        return tok
    best: tuple[int, int, str] | None = None
    for part in _EXPR_NAMES:
        idx = tok.find(part)
        if idx >= 0:
            cand = (idx, -len(part), _EXPR_ALIAS_LOCAL.get(part, part))
            if best is None or cand < best:
                best = cand
    return best[2] if best is not None else None


def _strip_all_stage_tags(text: str) -> str:
    raw = str(text or "")
    prev = None
    while raw and raw != prev:
        prev = raw
        if "[" in raw:
            raw = _STAGE_TAG_RE.sub(" ", raw)
        m_bare = _BARE_STAGE_PREFIX_RE.match(raw)
        if m_bare:
            raw = raw[m_bare.end():]
    cleaned = _WS_RE.sub(" ", raw)
    return re.sub(r"\s+([,.;!?])", r"\1", cleaned).strip()


def strip_invisible_chars(text: str) -> str:
    """Strip zero-width and invisible Unicode format characters before splitting or Kokoro synthesis."""
    return _INVISIBLE_FMT_RE.sub("", str(text or ""))


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in str(text or ""))


def sanitize_tts_text(text: str) -> str:
    """Strip invisible format chars, expression tags, emojis, pictographs, and stray markdown before Kokoro."""
    cleaned = strip_invisible_chars(_strip_all_stage_tags(str(text or "")))
    cleaned = _EMOJI_RE.sub("", strip_markdown(cleaned))
    cleaned = _MD_STRIP_RE.sub("", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def timings_to_visemes(timings: list[Any] | None, time_offset_ms: int = 0) -> list[dict[str, Any]]:
    """Map kokoro_onnx IPA Timing list to compact 5-viseme keyframes: [{t, v, w}]."""
    if not timings:
        return []
    out: list[dict[str, Any]] = []
    for item in timings:
        ph = str((item.get("phoneme") if isinstance(item, dict) else getattr(item, "phoneme", "")) or "")
        s = item.get("start") if isinstance(item, dict) else getattr(item, "start", None)
        if not ph or s is None or ph in _SKIP_PHONEMES:
            continue
        ch = ph[0]
        vis, weight = _PHONEME_VISEME_MAP.get(ch, ("aa", 0.28) if ch.isalpha() else ("sil", 0.0))
        t_ms = max(0, int(time_offset_ms + round(float(s) * 1000.0)))
        if out and out[-1]["v"] == vis and abs(t_ms - out[-1]["t"]) < 38:
            if weight > out[-1]["w"]:
                out[-1]["w"] = round(weight, 2)
            continue
        out.append({"t": t_ms, "v": vis, "w": round(weight, 2)})
    return out


def speed_for_expression(expression: str | None = None, default_speed: float = 0.97) -> float:
    return float(KOKORO_SPEED_MAP.get(str(expression or "").strip().lower(), default_speed))


def resolve_kokoro_paths(cfg: Config | None = None) -> tuple[Path, Path]:
    root = cfg.workspace_root if cfg is not None else Path(__file__).resolve().parents[4]
    m = Path(getattr(cfg, "voice_kokoro_model_path", "data/models/kokoro/kokoro-v1.0.onnx"))
    v = Path(getattr(cfg, "voice_kokoro_voices_path", "data/models/kokoro/voices-v1.0.bin"))
    return (m if m.is_absolute() else root / m, v if v.is_absolute() else root / v)


def is_available(cfg: Config | None = None) -> bool:
    """Return True only if kokoro_onnx is importable and both model files exist."""
    if importlib.util.find_spec("kokoro_onnx") is None: return False
    m_path, v_path = resolve_kokoro_paths(cfg)
    return m_path.is_file() and v_path.is_file()


def prewarm_async(cfg: Config | None = None) -> bool:
    """Pre-load the Kokoro CPU ONNX session once in a daemon thread (0ms Turn-1 load overhead)."""
    if not is_available(cfg): return False
    m_path, v_path = resolve_kokoro_paths(cfg)
    def _warm() -> None:
        try: _get_kokoro(m_path, v_path); print(f"[TTS] kokoro pre-warmed ({m_path.name})", flush=True)
        except Exception as exc: print(f"[TTS] kokoro pre-warm skipped ({type(exc).__name__}: {exc})", flush=True)
    threading.Thread(target=_warm, name="kokoro-prewarm", daemon=True).start()
    return True


def _get_kokoro(model_path: Path, voices_path: Path) -> Any:
    global _CACHE_KEY, _CACHE_OBJ
    key = (str(model_path), str(voices_path))
    with _LOCK:
        if _CACHE_OBJ is not None and _CACHE_KEY == key: return _CACHE_OBJ
        os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")
        import kokoro_onnx
        inst = None
        if hasattr(kokoro_onnx.Kokoro, "from_session") and importlib.util.find_spec("onnxruntime") is not None:
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                inst = kokoro_onnx.Kokoro.from_session(sess, str(voices_path))
            except Exception:
                inst = None
        _CACHE_KEY, _CACHE_OBJ = key, (inst or kokoro_onnx.Kokoro(str(model_path), str(voices_path)))
        return _CACHE_OBJ


def float32_to_pcm_s16(audio: Any) -> bytes:
    """Convert float32 [-1, 1] samples (numpy array or sequence) to little-endian s16 PCM bytes."""
    if hasattr(audio, "astype") and hasattr(audio, "clip") and hasattr(audio, "tobytes"):
        return (audio.clip(-1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    out = array("h")
    for s in audio: out.append(int(max(-1.0, min(1.0, float(s))) * 32767.0))
    return out.tobytes()


def timings_to_cues(
    text: str, timings: list[Any] | None, duration_ms: int, char_offset: int = 0, time_offset_ms: int = 0
) -> list[dict[str, Any]]:
    """Map kokoro_onnx phoneme Timing list to display-text word cues (skipping emoji-only tokens)."""
    spans = [m for m in _WORD_RE.finditer(text or "") if sanitize_tts_text(m.group(0))]
    if not spans: return []
    dur = max(0, int(duration_ms))
    valid = [
        (float(s), float(e)) for item in (timings or [])
        if (s := (item.get("start") if isinstance(item, dict) else getattr(item, "start", None))) is not None
        and (e := (item.get("end") if isinstance(item, dict) else getattr(item, "end", None))) is not None
    ]
    t0_ms = max(0, int(round(valid[0][0] * 1000.0))) if valid else 0
    t1_ms = max(t0_ms, int(round(max(e for _, e in valid) * 1000.0))) if valid else dur
    span_dur = max(1, t1_ms - t0_ms) if valid else dur
    weights = [max(1, len(m.group(0))) for m in spans]
    total_w = float(sum(weights) or len(spans))
    acc = 0.0; cues: list[dict[str, Any]] = []
    for idx, (m, w) in enumerate(zip(spans, weights)):
        rel_s = t0_ms + (int(round(acc / total_w * span_dur)) if span_dur > 0 else 0)
        acc += w
        rel_e = t1_ms if idx == len(spans) - 1 else (t0_ms + (int(round(acc / total_w * span_dur)) if span_dur > 0 else 0))
        t_ms = time_offset_ms + rel_s
        cues.append({"text": m.group(0), "time_ms": t_ms, "start_ms": t_ms, "end_ms": time_offset_ms + max(rel_s, rel_e), "char_start": char_offset + m.start(), "char_end": char_offset + m.end()})
    return cues


def _synth_with_visemes(
    text: str, cfg: Config, *, voice: str | None = None, expression: str | None = None,
    char_offset: int = 0, time_offset_ms: int = 0,
) -> tuple[bytes, int, list[dict[str, Any]], list[dict[str, Any]]]:
    display = strip_invisible_chars(text).strip()
    clean = sanitize_tts_text(display)
    if not clean or not _has_speakable_text(clean): raise TTSError("Nothing to speak.")
    m_path, v_path = resolve_kokoro_paths(cfg)
    if not (m_path.is_file() and v_path.is_file()): raise TTSError("Kokoro model files not found.")
    inst = _get_kokoro(m_path, v_path)
    use_voice = str(voice or getattr(cfg, "voice_kokoro_voice", "af_heart") or "af_heart").strip()
    speed = speed_for_expression(expression)
    if hasattr(inst, "create_timed"):
        audio, sr, timings = inst.create_timed(clean, voice=use_voice, speed=speed, lang="en-us")
    else:
        audio, sr = inst.create(clean, voice=use_voice, speed=speed, lang="en-us"); timings = []
    pcm = float32_to_pcm_s16(audio)
    if cfg.voice_max_pause_ms > 0:
        pcm = compress_pauses(pcm, int(sr or KOKORO_SAMPLE_RATE), max_pause_ms=cfg.voice_max_pause_ms)
    dur_ms = pcm_duration_ms(pcm, int(sr or KOKORO_SAMPLE_RATE), 1, 2)
    cues = timings_to_cues(display, timings, dur_ms, char_offset=char_offset, time_offset_ms=time_offset_ms)
    visemes = timings_to_visemes(timings, time_offset_ms=time_offset_ms)
    return pcm, dur_ms, cues, visemes


def synthesize_pcm(
    text: str, cfg: Config, *, voice: str | None = None, expression: str | None = None,
    char_offset: int = 0, time_offset_ms: int = 0,
) -> tuple[bytes, int, list[dict[str, Any]]]:
    """Synthesize text on CPU via kokoro-onnx and return (pcm_s16, duration_ms, cues)."""
    pcm, dur_ms, cues, _visemes = _synth_with_visemes(
        text, cfg, voice=voice, expression=expression, char_offset=char_offset, time_offset_ms=time_offset_ms
    )
    return pcm, dur_ms, cues


_ORIG_SYNTH_PCM = synthesize_pcm


def split_kokoro_sentences(text: str) -> list[str]:
    display = strip_invisible_chars(text).strip()
    return [
        s for m in _SENT_RE.finditer(display)
        if (s := m.group(0).strip()) and _has_speakable_text(sanitize_tts_text(s))
    ]


class SentenceChunker:
    """Incrementally pop speakable chunks from streamed LLM tokens (Chunk 1 flushes at >=4 words breath pause)."""

    def __init__(self, first_clause_words: int = 4) -> None:
        self._buf = ""
        self._first_emitted = False
        self._first_clause_words = max(2, int(first_clause_words))
        self._pending_expr: str | None = None

    def set_pending_expression(self, expr: str | None) -> None:
        if expr and (resolved := _resolve_expr_local(expr)):
            self._pending_expr = resolved

    def _emit_seg(self, raw_seg: str, out: list[tuple[str | None, str]]) -> None:
        clean = _strip_all_stage_tags(strip_invisible_chars(raw_seg))
        if clean and _has_speakable_text(sanitize_tts_text(clean)):
            self._first_emitted = True
            out.append((self._pending_expr, clean))

    def _drain(self, out: list[tuple[str | None, str]], *, flush: bool = False) -> None:
        while self._buf:
            tag_m = _STAGE_TAG_FIND_RE.search(self._buf)
            if tag_m is not None:
                before = self._buf[: tag_m.start()]
                after = self._buf[tag_m.end() :]
                if before.strip():
                    self._emit_seg(before, out)
                resolved = _resolve_expr_local(tag_m.group(1) or tag_m.group(2))
                if resolved:
                    self._pending_expr = resolved
                self._buf = after.lstrip()
                continue
            if not flush and (pm := _PARTIAL_STAGE_TAG_RE.search(self._buf)) is not None and len(self._buf) - pm.start() < 28:
                before = self._buf[: pm.start()]
                if before.strip() and _FIRST_SENT_END_RE.search(before):
                    m_pre = _FIRST_SENT_END_RE.search(before)
                    if m_pre and m_pre.end() <= len(before):
                        self._emit_seg(before[: m_pre.end()], out)
                        self._buf = before[m_pre.end() :] + self._buf[pm.start() :]
                break
            if not self._first_emitted:
                matched_clause = None
                for cm in _CLAUSE_BREAK_RE.finditer(self._buf):
                    if len(self._buf[: cm.end()].split()) >= self._first_clause_words:
                        matched_clause = cm
                        break
                if matched_clause is not None:
                    seg = self._buf[: matched_clause.end()].strip()
                    self._buf = self._buf[matched_clause.end() :]
                    self._emit_seg(seg, out)
                    continue
            m = _FIRST_SENT_END_RE.search(self._buf)
            if m and m.end() <= len(self._buf) and (self._buf[m.end() - 1].isspace() or "\n" in m.group(0)):
                seg = self._buf[: m.end()].strip()
                self._buf = self._buf[m.end() :]
                self._emit_seg(seg, out)
                continue
            if flush:
                tail = self._buf.strip()
                self._buf = ""
                if tail:
                    self._emit_seg(tail, out)
            break

    def feed_segments(self, chunk: str) -> list[tuple[str | None, str]]:
        cleaned = strip_invisible_chars(chunk)
        if not cleaned:
            return []
        self._buf += cleaned
        out: list[tuple[str | None, str]] = []
        self._drain(out, flush=False)
        return out

    def flush_segments(self) -> list[tuple[str | None, str]]:
        out: list[tuple[str | None, str]] = []
        self._drain(out, flush=True)
        return out

    def feed(self, chunk: str) -> list[str]:
        return [txt for _expr, txt in self.feed_segments(chunk)]

    def flush(self) -> list[str]:
        return [txt for _expr, txt in self.flush_segments()]


class KokoroSentenceStreamer:
    """Pipelined LLM->TTS Kokoro streamer: synthesizes & plays Sentence 1 while LLM generates Sentence 2+."""

    def __init__(
        self,
        cfg: Config,
        *,
        voice: str | None = None,
        expression: str | None = None,
        stop_check: Callable[[], bool] | None = None,
        stop_event: threading.Event | None = None,
        on_audio_start: Callable[[dict[str, Any]], None] | None = None,
        on_segment: Callable[[dict[str, Any]], None] | None = None,
        on_mouth: Callable[[float], None] | None = None,
        on_amplitude: Callable[[float], None] | None = None,
        pre_wait: Callable[[], None] | None = None,
        t0: float | None = None,
        synth_fn: Callable[..., tuple[bytes, int, list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.cfg, self.voice, self.expression = cfg, voice, expression
        self.stop_check, self.stop_event = stop_check, stop_event
        self.on_audio_start, self.on_segment = on_audio_start, on_segment
        self._cb = on_amplitude or on_mouth
        self.pre_wait = pre_wait
        self._synth_fn = synth_fn
        self.t0 = time.monotonic() if t0 is None else t0
        self._chunker = SentenceChunker()
        self.cancel_event = threading.Event()
        self._sent_q: queue.Queue[tuple[str, str | None] | None] = queue.Queue()
        self._pcm_q: queue.Queue[tuple[int, str, str | None, bytes, int, list[dict[str, Any]], list[dict[str, Any]]] | BaseException | None] = queue.Queue()
        self._started = False
        self._synth_t: threading.Thread | None = None
        self._play_t: threading.Thread | None = None
        self._error: BaseException | None = None
        self.llm_s1_ms = -1.0
        self.tts_s1_ms = -1.0
        self.first_audio_ms = -1.0
        self.total_dur_ms = 0
        self.all_cues: list[dict[str, Any]] = []
        self.emitted_text = ""
        self.segments_emitted = 0

    def _stopped(self) -> bool:
        return bool(
            self.cancel_event.is_set()
            or (self.stop_event is not None and self.stop_event.is_set())
            or (self.stop_check is not None and self.stop_check())
        )

    def cancel(self) -> None:
        """Immediately abort synthesis/playback and drain pending sentence queues."""
        self.cancel_event.set()
        for q in (self._sent_q, self._pcm_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None)

    def _amp(self, v: float) -> None:
        if self._cb is not None:
            try: self._cb(round(max(0.0, min(1.0, float(v))), 3))
            except Exception: pass

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._started = True
        self._synth_t = threading.Thread(target=self._synth_loop, name="kokoro-pipe-synth", daemon=True)
        self._play_t = threading.Thread(target=self._play_loop, name="kokoro-pipe-play", daemon=True)
        self._synth_t.start()
        self._play_t.start()

    def set_pending_expression(self, expr: str | None) -> None:
        if expr and (resolved := _resolve_expr_local(expr)):
            self._chunker.set_pending_expression(resolved)

    def feed(self, token_chunk: str) -> None:
        for seg_expr, sent in self._chunker.feed_segments(token_chunk):
            self.feed_sentence(sent, expression=seg_expr)

    def feed_sentence(self, sent: str, *, expression: str | None = None) -> None:
        clean = _strip_all_stage_tags(strip_invisible_chars(sent))
        if not clean or not _has_speakable_text(sanitize_tts_text(clean)) or self._stopped():
            return
        if self.llm_s1_ms < 0:
            self.llm_s1_ms = (time.monotonic() - self.t0) * 1000.0
        self._ensure_started()
        seg_expr = _resolve_expr_local(expression) if expression else self._chunker._pending_expr
        self._sent_q.put((clean, seg_expr))

    def has_pending(self) -> bool:
        """Return True if streaming already started or tokens remain buffered in the chunker."""
        return bool(self._started or self._chunker._buf.strip())

    def finish(self) -> None:
        for seg_expr, sent in self._chunker.flush_segments():
            self.feed_sentence(sent, expression=seg_expr)
        if self._started:
            self._sent_q.put(None)

    def wait(self, timeout_s: float = 45.0) -> dict[str, Any]:
        if self._started:
            if self._synth_t is not None:
                self._synth_t.join(timeout=timeout_s)
            if self._play_t is not None:
                self._play_t.join(timeout=timeout_s)
        if self._error is not None:
            raise self._error
        return {
            "provider": "kokoro",
            "first_audio_ms": max(0.0, self.first_audio_ms),
            "llm_s1_ms": max(0.0, self.llm_s1_ms),
            "tts_s1_ms": max(0.0, self.tts_s1_ms),
            "total_ms": (time.monotonic() - self.t0) * 1000.0,
            "cues": self.all_cues,
            "duration_ms": self.total_dur_ms,
        }

    def _synth_loop(self) -> None:
        idx = 0
        try:
            while not self._stopped():
                item = self._sent_q.get()
                if item is None:
                    break
                sent, seg_expr = item
                if not _has_speakable_text(sanitize_tts_text(sent)):
                    continue
                use_expr = seg_expr or self.expression
                ts0 = time.monotonic()
                if self._synth_fn is not None:
                    pcm_s, dur_s, cues_s = self._synth_fn(sent, self.cfg, voice=self.voice, expression=use_expr)
                    vis_s: list[dict[str, Any]] = []
                elif synthesize_pcm is not _ORIG_SYNTH_PCM:
                    pcm_s, dur_s, cues_s = synthesize_pcm(sent, self.cfg, voice=self.voice, expression=use_expr)
                    vis_s = []
                else:
                    pcm_s, dur_s, cues_s, vis_s = _synth_with_visemes(sent, self.cfg, voice=self.voice, expression=use_expr)
                if idx == 0:
                    self.tts_s1_ms = (time.monotonic() - ts0) * 1000.0
                self._pcm_q.put((idx, sent, seg_expr, pcm_s, dur_s, cues_s, vis_s))
                idx += 1
        except BaseException as exc:
            self._error = exc
            self._pcm_q.put(exc)
        finally:
            self._pcm_q.put(None)

    def _play_loop(self) -> None:
        pwcat_bin = shutil.which("pw-cat")
        if not pwcat_bin:
            self._error = TTSError("pw-cat not found on PATH.")
            return
        from assistant.voice.audio import compute_pcm_rms, register_playback_proc, unregister_playback_proc
        pw_proc: subprocess.Popen[bytes] | None = None
        smooth = 0.0
        char_off = 0
        try:
            while True:
                item = self._pcm_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    self._error = item
                    break
                if self._stopped():
                    break
                idx, sent, seg_expr, pcm, dur_ms, raw_cues, raw_vis = item
                if self.emitted_text:
                    joined = join_stream_chunk(self.emitted_text, sent)
                    char_off = len(joined) - len(sent)
                    self.emitted_text = joined
                else:
                    char_off = 0
                    self.emitted_text = sent
                shifted = [
                    {**c, "time_ms": c["time_ms"] + self.total_dur_ms, "start_ms": c["start_ms"] + self.total_dur_ms,
                     "end_ms": c["end_ms"] + self.total_dur_ms, "char_start": c["char_start"] + char_off, "char_end": c["char_end"] + char_off}
                    for c in raw_cues
                ]
                self.all_cues.extend(shifted)
                if idx == 0:
                    if self.pre_wait is not None:
                        self.pre_wait()
                    if self._stopped():
                        break
                    pw_proc = subprocess.Popen(
                        [pwcat_bin, "--playback", "--raw", "--rate", str(KOKORO_SAMPLE_RATE), "--channels", "1", "--format", "s16", "-"],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, shell=False,
                    )
                    register_playback_proc(pw_proc)
                else:
                    if self.on_segment is not None:
                        try:
                            seg_payload: dict[str, Any] = {"text": sent, "duration_ms": dur_ms, "cues": raw_cues, "visemes": raw_vis, "index": idx, "provider": "kokoro"}
                            if seg_expr:
                                seg_payload["expression"] = seg_expr
                            self.on_segment(seg_payload)
                            self.segments_emitted += 1
                        except Exception:
                            pass
                assert pw_proc is not None and pw_proc.stdin is not None
                for pos in range(0, len(pcm), 1584):
                    if self._stopped():
                        break
                    sl = pcm[pos : pos + 1584]
                    try:
                        pw_proc.stdin.write(sl)
                        pw_proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        break
                    if self.first_audio_ms < 0:
                        self.first_audio_ms = (time.monotonic() - self.t0) * 1000.0
                        if self.on_audio_start is not None:
                            try:
                                start_payload: dict[str, Any] = {"text": sent, "duration_ms": dur_ms, "cues": raw_cues, "visemes": raw_vis, "provider": "kokoro", "stream": True}
                                if seg_expr:
                                    start_payload["expression"] = seg_expr
                                self.on_audio_start(start_payload)
                                self.segments_emitted += 1
                            except Exception:
                                pass
                    if self._cb is not None:
                        raw = compute_pcm_rms(sl)
                        alpha = 0.80 if raw > smooth else 0.55
                        smooth = smooth * (1.0 - alpha) + raw * alpha
                        self._amp(smooth)
                self.total_dur_ms += dur_ms
            if pw_proc is not None and pw_proc.stdin is not None:
                try: pw_proc.stdin.close()
                except (BrokenPipeError, OSError, ValueError): pass
            if pw_proc is not None and not self._stopped():
                pw_proc.wait(timeout=30)
        finally:
            self._amp(0.0)
            if pw_proc is not None:
                unregister_playback_proc(pw_proc)
                if pw_proc.poll() is None:
                    from assistant.voice.audio import _stop_playback_proc
                    _stop_playback_proc(pw_proc)
                if pw_proc.stderr is not None:
                    try: pw_proc.stderr.close()
                    except OSError: pass


def stream_kokoro_to_pwcat(
    text: str, cfg: Config, *, voice: str | None = None, expression: str | None = None,
    stop_check: Callable[[], bool] | None = None, stop_event: threading.Event | None = None,
    on_audio_start: Callable[[dict[str, Any]], None] | None = None,
    on_mouth: Callable[[float], None] | None = None, on_amplitude: Callable[[float], None] | None = None,
    pre_wait: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Synthesize Sentence 1 immediately, stream to pw-cat, and synthesize Sentence 2+ concurrently."""
    display = str(text or "").strip()
    clean = sanitize_tts_text(display)
    if not clean: raise TTSError("Nothing to speak.")
    pwcat_bin = shutil.which("pw-cat")
    if not pwcat_bin: raise TTSError("pw-cat not found on PATH.")
    from assistant.voice.audio import compute_pcm_rms, register_playback_proc, unregister_playback_proc
    sents = split_kokoro_sentences(display) or [clean]
    cb = on_amplitude or on_mouth
    _stopped = lambda: bool((stop_event is not None and stop_event.is_set()) or (stop_check is not None and stop_check()))  # noqa: E731
    def _amp(v: float) -> None:
        if cb is not None:
            try: cb(round(max(0.0, min(1.0, float(v))), 3))
            except Exception: pass
    t0 = time.monotonic(); first_audio_ms = -1.0; total_dur = 0; char_off = 0
    all_cues: list[dict[str, Any]] = []; pw_proc: subprocess.Popen[bytes] | None = None; smooth = 0.0
    out_q: queue.Queue[tuple[int, str, bytes, int, list[dict[str, Any]]] | BaseException | None] = queue.Queue()

    def _produce() -> None:
        try:
            for idx, s in enumerate(sents):
                if _stopped(): break
                pcm_s, dur_s, cues_s = synthesize_pcm(s, cfg, voice=voice, expression=expression)
                out_q.put((idx, s, pcm_s, dur_s, cues_s))
        except BaseException as exc:
            out_q.put(exc)
        finally:
            out_q.put(None)

    prod = threading.Thread(target=_produce, name="kokoro-producer", daemon=True)
    prod.start()
    try:
        while True:
            item = out_q.get()
            if item is None: break
            if isinstance(item, BaseException): raise item
            if _stopped(): break
            idx, s, pcm, dur_ms, raw_cues = item
            c_start = c_pos if (c_pos := display.find(s, char_off)) >= 0 else char_off
            shifted = [{**c, "time_ms": c["time_ms"] + total_dur, "start_ms": c["start_ms"] + total_dur, "end_ms": c["end_ms"] + total_dur, "char_start": c["char_start"] + c_start, "char_end": c["char_end"] + c_start} for c in raw_cues]
            all_cues.extend(shifted); char_off = c_start + len(s)
            if idx == 0:
                if pre_wait is not None: pre_wait()
                if _stopped(): break
                pw_proc = subprocess.Popen([pwcat_bin, "--playback", "--raw", "--rate", str(KOKORO_SAMPLE_RATE), "--channels", "1", "--format", "s16", "-"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, shell=False)
                register_playback_proc(pw_proc)
                # Append clean proportional estimates for remaining sentences so karaoke spans full reply.
                start_cues = list(shifted)
                if len(sents) > 1 and c_start + len(s) < len(display):
                    tail_txt = display[c_start + len(s):].lstrip()
                    tail_off = len(display) - len(tail_txt)
                    est_dur = max(400, int(round(dur_ms * (len(tail_txt) / max(1, len(s))))))
                    start_cues.extend(timings_to_cues(tail_txt, None, est_dur, char_offset=tail_off, time_offset_ms=dur_ms))
            assert pw_proc is not None and pw_proc.stdin is not None
            for pos in range(0, len(pcm), 1584):
                if _stopped(): break
                sl = pcm[pos : pos + 1584]
                try: pw_proc.stdin.write(sl); pw_proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError): break
                if first_audio_ms < 0:
                    first_audio_ms = (time.monotonic() - t0) * 1000.0
                    if on_audio_start is not None:
                        try: on_audio_start({"duration_ms": dur_ms if len(sents) == 1 else max(dur_ms, start_cues[-1]["end_ms"] if start_cues else dur_ms), "cues": start_cues, "provider": "kokoro"})
                        except Exception: pass
                if cb is not None:
                    raw = compute_pcm_rms(sl); alpha = 0.80 if raw > smooth else 0.55
                    smooth = smooth * (1.0 - alpha) + raw * alpha; _amp(smooth)
            total_dur += dur_ms
        if pw_proc is not None and pw_proc.stdin is not None:
            try: pw_proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError): pass
        if pw_proc is not None and not _stopped(): pw_proc.wait(timeout=30)
        return {"provider": "kokoro", "first_audio_ms": max(0.0, first_audio_ms), "total_ms": (time.monotonic() - t0) * 1000.0, "cues": all_cues, "duration_ms": total_dur}
    finally:
        _amp(0.0)
        if pw_proc is not None:
            unregister_playback_proc(pw_proc)
            if pw_proc.poll() is None:
                from assistant.voice.audio import _stop_playback_proc
                _stop_playback_proc(pw_proc)
            if pw_proc.stderr is not None:
                try: pw_proc.stderr.close()
                except OSError: pass
