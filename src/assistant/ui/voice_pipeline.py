"""TTS provider resolution, streaming synthesis, STT helpers, and voice turn pipeline."""

from __future__ import annotations

import copy, json, os, queue, re, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path
from typing import Any, Callable

from assistant.cli import _VOICE_REPLY_HINT, parse_tool_call, pick_num_predict, should_think_voice
from assistant.config import Config
from assistant.knowledge.index import should_query_knowledge
from assistant.life.vibe import analyze_turn_vibe, build_expression_timeline, format_vibe_note
from assistant.memory.learning import build_learning_context
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient
from assistant.ui.expression_policy import (
    _META_LEAK_RE,
    _REPLY_EMOJI_RE,
    _VOICE_STOP_RE,
    _clean_assistant_reply,
    _detect_expr_showcase,
    _detect_req_expr,
    _detect_unrigged_body,
    _extract_inline_expr,
    _find_last_substantive_reply,
    _intent_from_directives,
    _join_stream_chunk,
    _resolve_expr,
    _SHOWCASE_EXPRS,
    _strip_all_expr_tags,
    _strip_expr_global,
    _strip_expr_stream,
    infer_expression,
    parse_turn_directives,
)
from assistant.ui.intent_router import detect_typed_voice_mode, is_speech_negated, route_turn_intent

EmitFn = Callable[[str, dict[str, Any]], None]


def _cfg_with(cfg: Config, **overrides: Any) -> Config:
    """Clone a frozen Config with explicit overrides without re-running JSON __post_init__."""
    clone = copy.copy(cfg)
    for key, val in overrides.items():
        object.__setattr__(clone, key, val)
    return clone

def resolve_tts_provider(cfg: Config, active_lang: str = "en", *, kokoro_ok: bool | None = None) -> str:
    """Resolve effective TTS provider for English turns ('kokoro'/'auto' -> kokoro with edge fallback)."""
    raw = str(getattr(cfg, "voice_provider", "kokoro") or "kokoro").strip().lower()
    if raw in {"auto", "kokoro"}:
        if kokoro_ok is None:
            from assistant.voice.providers.kokoro_provider import is_available
            kokoro_ok = is_available(cfg)
        if not kokoro_ok:
            if raw == "kokoro":
                print("[TTS fallback] kokoro unavailable (package or model files missing); falling back to edge", file=sys.stderr, flush=True)
            return "edge"
        return "kokoro"
    return raw if raw in {"edge", "piper"} else "edge"


def _entity_voice_cfg(cfg: Config, entity: dict[str, Any]) -> tuple[Config, bool]:
    """Return (per-turn Config with entity voice overrides, skip_tts bool)."""
    vc = entity.get("voice") or {}
    cfg_prov = str(getattr(cfg, "voice_provider", "") or "").strip().lower()
    if entity.get("id") == "aria" and cfg_prov in {"auto", "kokoro", "edge", "piper"}:
        prov = cfg_prov
    else:
        prov = str(vc.get("provider") or cfg_prov or "edge").strip().lower()
    if prov == "none":
        return cfg, True
    if entity.get("id") == "aria":
        # Preserve configured Edge/Piper/Kokoro model & voice IDs on Aria (never clobber Edge voice with Kokoro ID).
        return cfg, False
    model = str(vc.get("voice_id") or "").strip() or cfg.voice_model
    rate = str(vc.get("rate") or "").strip() or cfg.voice_rate
    return _cfg_with(cfg, voice_provider=prov, voice_model=model, voice_rate=rate), False

_SENT_BOUNDARY_RE = re.compile(r"(.*?[.?!])(?:\s+|$)", re.DOTALL)


class _LiveSpeaker:
    """Overlaps first-sentence TTS synthesis/playback with live Ollama streaming."""

    def __init__(
        self,
        bridge: UIBridge,
        use_prep: bool,
        lang: str = "en",
        voice_cfg: Config | None = None,
        on_audio_start: Callable[..., None] | None = None,
        display_text: str = "",
        on_mouth: Callable[[float], None] | None = None,
        pre_wait: Callable[[], None] | None = None,
    ) -> None:
        self.bridge, self.use_prep, self.lang = bridge, use_prep, lang
        self.voice_cfg = voice_cfg or bridge.cfg
        self.on_audio_start = on_audio_start
        self.on_mouth = on_mouth
        self.pre_wait = pre_wait
        self._waited_pre = False
        self.display_text = display_text
        self._audio_notified = False
        self.gen = bridge.next_playback_gen()
        self.t0 = time.monotonic()
        self.first_audio_ms: float | None = None
        self.used_provider = (self.voice_cfg.voice_provider or "piper").strip().lower()
        self._buf, self.started, self._enqueued = "", False, False
        self._cancel_event = threading.Event()
        self._cancel_lock = threading.Lock()
        self._sent_q: queue.Queue[str | None] = queue.Queue()
        self._prod = threading.Thread(target=self._run_consumer, name="tts-consumer", daemon=True)
        self._prod.start()

    def _notify_audio(self, meta: dict[str, Any] | None = None) -> None:
        if not self._audio_notified:
            self._audio_notified = True
            if self.on_audio_start is not None:
                try:
                    self.on_audio_start(meta or {})
                except TypeError:
                    try: self.on_audio_start()
                    except Exception: pass
                except Exception:
                    pass

    def _cancelled(self) -> bool:
        return self._cancel_event.is_set() or self.bridge.is_playback_cancelled(self.gen)

    def cancel(self) -> None:
        """Idempotently cancel playback and drain pending queued sentences."""
        with self._cancel_lock:
            self._cancel_event.set()
            while True:
                try:
                    self._sent_q.get_nowait()
                except queue.Empty:
                    break
            self._sent_q.put(None)

    def _play_piper_fallback(self, sent: str) -> None:
        from assistant.voice.audio import play_pcm_stream, set_playback_stop_event
        from assistant.voice.tts import build_proportional_cues, pcm_duration_ms, synthesize_pcm
        cfg = self.voice_cfg
        fb_cfg = _cfg_with(
            cfg,
            voice_provider="piper",
            voice_single_voice=True,
            voice_model=cfg.voice_fallback_model or cfg.en_voice_model,
        )
        spoken = sent
        pcm, sr, sw, ch = synthesize_pcm(spoken, fb_cfg)
        if self._cancelled():
            return
        if self.first_audio_ms is None:
            self.first_audio_ms = (time.monotonic() - self.t0) * 1000.0
        dur_ms = pcm_duration_ms(pcm, sr, ch, sw)
        cue_text = self.display_text or sent
        meta = {"duration_ms": dur_ms, "cues": build_proportional_cues(cue_text, dur_ms)}
        set_playback_stop_event(self.bridge.stop_speaking_event)
        try:
            if not self._waited_pre and self.pre_wait is not None:
                self._waited_pre = True
                self.pre_wait()
            if self._cancelled():
                return
            play_pcm_stream(
                (pcm,), sample_rate=sr, channels=ch, lead_silence_ms=cfg.voice_lead_silence_ms,
                on_start=lambda: self._notify_audio(meta),
                on_mouth=self.on_mouth,
            )
        except TypeError:
            self._notify_audio(meta)
            play_pcm_stream((pcm,), sample_rate=sr, channels=ch, lead_silence_ms=cfg.voice_lead_silence_ms)
        finally:
            set_playback_stop_event(None)
        if not self._cancelled():
            self._notify_audio(meta)

    def _speak_one(self, sent: str) -> None:
        from assistant.voice.audio import play_pcm_stream, set_playback_stop_event
        from assistant.voice.tts import build_proportional_cues, pcm_duration_ms, synthesize_pcm
        prov = (self.voice_cfg.voice_provider or "piper").strip().lower()
        if prov == "edge" and not self.use_prep:
            from assistant.voice.providers.edge_provider import stream_edge_to_pwcat
            try:
                try:
                    fa = stream_edge_to_pwcat(sent, self.voice_cfg, stop_check=self._cancelled, on_first_audio=self._notify_audio)
                except TypeError:
                    fa = stream_edge_to_pwcat(sent, self.voice_cfg, stop_check=self._cancelled)
                if self.first_audio_ms is None and fa >= 0:
                    self.first_audio_ms = (time.monotonic() - self.t0) * 1000.0
                self._notify_audio()
                return
            except Exception as exc:
                print(f"[TTS error] edge-tts failed ({exc}); falling back to piper", file=sys.stderr, flush=True)
                self.used_provider = "piper"
                if not self._cancelled():
                    self._play_piper_fallback(sent)
                return
        spoken = sent
        pcm, sr, sw, ch = synthesize_pcm(spoken, self.voice_cfg)
        if self._cancelled():
            return
        if self.first_audio_ms is None:
            self.first_audio_ms = (time.monotonic() - self.t0) * 1000.0
        dur_ms = pcm_duration_ms(pcm, sr, ch, sw)
        cue_text = self.display_text or sent
        meta = {"duration_ms": dur_ms, "cues": build_proportional_cues(cue_text, dur_ms)}
        set_playback_stop_event(self.bridge.stop_speaking_event)
        try:
            if not self._waited_pre and self.pre_wait is not None:
                self._waited_pre = True
                self.pre_wait()
            if self._cancelled():
                return
            play_pcm_stream(
                (pcm,), sample_rate=sr, channels=ch, lead_silence_ms=self.voice_cfg.voice_lead_silence_ms,
                on_start=lambda: self._notify_audio(meta),
                on_mouth=self.on_mouth,
            )
        except TypeError:
            self._notify_audio(meta)
            play_pcm_stream((pcm,), sample_rate=sr, channels=ch, lead_silence_ms=self.voice_cfg.voice_lead_silence_ms)
        finally:
            set_playback_stop_event(None)
        if not self._cancelled():
            self._notify_audio(meta)

    def _run_consumer(self) -> None:
        while (sent := self._sent_q.get()) is not None:
            if self._cancelled():
                continue
            try:
                self._speak_one(sent)
            except Exception as exc:
                print(f"[TTS error] playback failed ({exc})", file=sys.stderr, flush=True)

    def _enqueue(self, sent: str) -> None:
        if not sent or self._cancelled():
            return
        if not self.started:
            self.started = True
            self.t0 = time.monotonic()
            self.bridge.set_state("SPEAKING")
        self._enqueued = True
        self._sent_q.put(sent)

    def feed(self, chunk: str) -> None:
        if not chunk or self._cancelled():
            return
        self._buf += chunk
        while (m := _SENT_BOUNDARY_RE.match(self._buf)) is not None:
            sent = m.group(1).strip()
            self._buf = self._buf[m.end():]
            if sent:
                self._enqueue(sent)
        if len(self._buf) >= 60 and (cut := max(self._buf.rfind(", "), self._buf.rfind("; "))) >= 30:
            clause = self._buf[:cut + 1].strip()
            self._buf = self._buf[cut + 2:]
            if clause:
                self._enqueue(clause)

    def finish(self) -> None:
        tail = self._buf.strip(); self._buf = ""
        if tail and not self._cancelled():
            self._enqueue(tail)
        self._sent_q.put(None)
        self._prod.join(timeout=35)
        if self._enqueued:
            total_ms = int((time.monotonic() - self.t0) * 1000.0)
            first_ms = int(self.first_audio_ms) if self.first_audio_ms is not None else total_ms
            print(f"[TTS] lang={self.lang} provider={self.used_provider} first_audio={first_ms}ms total={total_ms}ms", flush=True)

def start_barge_in_guard(
    bridge: Any,
    emit: EmitFn,
    *,
    emit_lock: threading.Lock | None = None,
    vad: Any = None,
    frame_iter: Any = None,
    on_barge_in: Callable[[Any], None] | None = None,
) -> Any | None:
    """Start CPU-only VAD barge-in monitor when enabled and permitted by feature flags."""
    from assistant.voice.vad import (
        BargeInHysteresis,
        BargeInMonitor,
        DEFAULT_VAD_MODEL_REL,
        SileroOnnxVad,
        evaluate_barge_in_gate,
    )
    gate = evaluate_barge_in_gate(bridge.cfg)
    if not gate["enabled"]:
        if gate["warning"]:
            print(f"[VAD] {gate['warning']}", file=sys.stderr, flush=True)
        return None
    eff_vad = vad
    if eff_vad is None:
        model_path = Path(getattr(bridge.cfg, "workspace_root", Path("."))) / DEFAULT_VAD_MODEL_REL
        eff_vad = SileroOnnxVad(model_path)
    hyst = BargeInHysteresis(
        threshold=gate["threshold"],
        min_speech_ms=gate["min_speech_ms"],
    )
    lock = emit_lock or threading.Lock()
    fired = threading.Event()

    def _safe_emit(ev: str, payload: dict[str, Any]) -> None:
        with lock:
            emit(ev, payload)

    def _handle_barge_in(decision: Any) -> None:
        if fired.is_set():
            return
        fired.set()
        res = bridge.interrupt_speaking() if hasattr(bridge, "interrupt_speaking") else {}
        _safe_emit("mouth", {"level": 0.0})
        _safe_emit("state", {"state": "LISTENING"})
        _safe_emit("barge_in", {
            "reason": "vad_speech",
            "mode": gate["mode"],
            "probability": round(float(getattr(decision, "probability", 0.0)), 3),
            "speech_ms": round(float(getattr(decision, "speech_ms", 0.0)), 1),
            "interrupted": int(res.get("interrupted", 0)) if isinstance(res, dict) else 0,
        })
        if on_barge_in is not None:
            on_barge_in(decision)

    mon = BargeInMonitor(eff_vad, hyst, _handle_barge_in, frame_iter=frame_iter)
    return mon if mon.start() else None


def _speak_reply_sse(
    self,
    reply: str,
    active_ent: dict[str, Any],
    voice_cfg: Config,
    skip_tts: bool,
    active_lang: str,
    emit: EmitFn,
    *,
    use_prep: bool = False,
    expression: str | None = None,
    user_text: str = "",
    emit_token_before_audio: bool = False,
    defer_token_to_audio_start: bool = False,
    router_ms: float = 0.0,
    llm_ms: float = 0.0,
) -> None:
    """Speak reply via Edge/Piper TTS emitting audio_start (with text+beats), ~30Hz mouth, and audio_end SSE."""
    ent_id = active_ent["id"]
    audio_sent = False
    token_sent = False
    emit_lock = threading.Lock()
    barge_mon: Any = None
    def _emit_mouth(level: float) -> None:
        with emit_lock:
            emit("mouth", {"level": round(max(0.0, min(1.0, float(level))), 3)})
    def _emit_audio_start(meta: dict[str, Any] | None = None) -> None:
        nonlocal audio_sent, token_sent
        if audio_sent:
            return
        audio_sent = True
        self.set_state("SPEAKING")
        m = meta or {}
        cues = list(m.get("cues") or [])
        beats = build_expression_timeline(
            reply, user_text=user_text, cues=cues or None, base_expr=expression,
            expr_map=self.life.entities.load_expressions(ent_id),
        )
        if emit_token_before_audio and (not defer_token_to_audio_start) and reply and not token_sent:
            token_sent = True
            emit("token", {"text": reply})
        payload: dict[str, Any] = {
            "entity_id": ent_id,
            "duration_ms": int(m.get("duration_ms") or 0),
            "cues": cues,
            "visemes": list(m.get("visemes") or []),
            "expression_beats": beats,
        }
        if m.get("stream"):
            payload["stream"] = True
            payload["text"] = str(m.get("text") or reply)
        elif reply:
            payload["text"] = reply
        emit("audio_start", payload)
    try:
        if skip_tts:
            from assistant.voice.tts import build_proportional_cues
            dur = max(0, len(reply) * 35)
            _emit_audio_start({"duration_ms": dur, "cues": build_proportional_cues(reply, dur)})
            return
        barge_mon = start_barge_in_guard(self, emit, emit_lock=emit_lock)
        prov = resolve_tts_provider(voice_cfg, active_lang)
        if prov == "kokoro":
            if self.cancel_event.is_set():
                return
            from assistant.voice.providers import kokoro_provider as _kp
            gen = self.next_playback_gen()
            ks_holder: Any = None
            try:
                if _kp.stream_kokoro_to_pwcat.__module__.endswith("kokoro_provider"):
                    def _emit_seg_sse(meta: dict[str, Any]) -> None:
                        with emit_lock:
                            emit("audio_segment", {
                                "entity_id": ent_id, "duration_ms": int(meta.get("duration_ms") or 0),
                                "cues": list(meta.get("cues") or []), "visemes": list(meta.get("visemes") or []),
                                "text": str(meta.get("text") or ""), "index": int(meta.get("index") or 1),
                            })
                    ks = _kp.KokoroSentenceStreamer(
                        voice_cfg, expression=expression or "neutral",
                        stop_check=lambda: self.is_playback_cancelled(gen),
                        on_audio_start=_emit_audio_start, on_segment=_emit_seg_sse, on_amplitude=_emit_mouth,
                    )
                    ks_holder = ks
                    if hasattr(self, "set_active_streamer"):
                        self.set_active_streamer(ks)
                    ks.feed(reply)
                    ks.finish()
                    out_k = ks.wait()
                else:
                    out_k = _kp.stream_kokoro_to_pwcat(
                        reply, voice_cfg, expression=expression or "neutral",
                        stop_check=lambda: self.is_playback_cancelled(gen),
                        on_audio_start=_emit_audio_start, on_amplitude=_emit_mouth,
                    )
                fam_k = float(out_k.get("first_audio_ms") or 0.0) if isinstance(out_k, dict) else 0.0
                print(f"[TTS] lang={active_lang} provider=kokoro voice={voice_cfg.voice_kokoro_voice} first_audio={fam_k:.0f}ms reply_len={len(reply)}", flush=True)
                print(f"[TURN] provider=kokoro router={router_ms:.0f}ms llm={llm_ms:.0f}ms tts_first={fam_k:.0f}ms total_to_audio={router_ms + llm_ms + fam_k:.0f}ms", flush=True)
                if not audio_sent and not self.is_playback_cancelled(gen):
                    _emit_audio_start()
                return
            except Exception as exc:
                if self.is_playback_cancelled(gen):
                    return
                print(f"[TTS fallback] kokoro failed ({type(exc).__name__}: {exc}); falling back to edge", file=sys.stderr, flush=True)
                prov = "edge"
            finally:
                if ks_holder is not None and hasattr(self, "set_active_streamer"):
                    self.set_active_streamer(None)
        if prov == "edge" and not use_prep:
            import inspect
            from assistant.voice.providers.edge_provider import prosody_for_expression, stream_edge_chunks_to_pwcat
            rate, pitch = prosody_for_expression(expression or "neutral", fallback_rate=voice_cfg.voice_rate)
            gen = self.next_playback_gen()
            try:
                sig = inspect.signature(stream_edge_chunks_to_pwcat).parameters
                kw: dict[str, Any] = {"stop_check": lambda: self.is_playback_cancelled(gen), "on_audio_start": _emit_audio_start}
                if "on_mouth" in sig:
                    kw["on_mouth"] = _emit_mouth
                if "rate" in sig:
                    kw["rate"] = rate
                if "pitch" in sig:
                    kw["pitch"] = pitch
                out = stream_edge_chunks_to_pwcat(reply, voice_cfg, **kw)
                fam = float(out[0]) if isinstance(out, tuple) and out else -1.0
                print(f"[TTS] lang={active_lang} provider=edge rate={rate} pitch={pitch} first_audio={fam:.0f}ms reply_len={len(reply)}", flush=True)
                print(f"[TURN] provider=edge router={router_ms:.0f}ms llm={llm_ms:.0f}ms tts_first={max(0.0, fam):.0f}ms total_to_audio={router_ms + llm_ms + max(0.0, fam):.0f}ms", flush=True)
                if not audio_sent:
                    _emit_audio_start()
                return
            except Exception as exc:
                print(f"[TTS error] edge-tts chat speak failed ({exc}); falling back to piper", file=sys.stderr, flush=True)
                if not self.is_playback_cancelled(gen):
                    fb_cfg = _cfg_with(voice_cfg, voice_provider="piper", voice_single_voice=True, voice_model=voice_cfg.voice_fallback_model or voice_cfg.en_voice_model)
                    self._speak_sentences(reply, False, lang=active_lang, voice_cfg=fb_cfg, on_audio_start=_emit_audio_start, on_mouth=_emit_mouth)
                return
        print(f"[TTS] lang={active_lang} provider={prov} reply_len={len(reply)}", flush=True)
        self._speak_sentences(reply, use_prep, lang=active_lang, voice_cfg=voice_cfg, on_audio_start=_emit_audio_start, on_mouth=_emit_mouth)
    except Exception as exc:
        emit("audio_error", {"message": str(exc)})
    finally:
        if barge_mon is not None:
            barge_mon.stop()
        if (defer_token_to_audio_start or emit_token_before_audio) and reply and (not audio_sent) and (not token_sent):
            token_sent = True
            emit("token", {"text": reply})
        _emit_mouth(0.0)
        if audio_sent:
            emit("audio_end", {"entity_id": ent_id})

def voice_start(self, lang: str = "en") -> tuple[int, dict[str, Any]]:
    norm_l = "en"
    if not shutil.which("pw-record"): return 503, {"error": "pw-record not found on PATH."}
    with self.lock:
        if self.rec_proc is not None: return 409, {"error": "Already recording."}
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp: wav = Path(tmp.name)
    try: proc = subprocess.Popen(["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(wav)], shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except OSError as exc: wav.unlink(missing_ok=True); return 500, {"error": str(exc)}
    time.sleep(0.35)
    with self.lock: self.rec_proc, self.rec_wav, self.rec_lang, self.state = proc, wav, norm_l, "LISTENING"
    return 200, {"ok": True, "state": "LISTENING", "language": norm_l}

def take_recording(self) -> tuple[subprocess.Popen[bytes], Path, str] | None:
    with self.lock:
        proc, wav, lang = self.rec_proc, self.rec_wav, self.rec_lang
        self.rec_proc, self.rec_wav = None, None
    return (proc, wav, lang) if proc is not None and wav is not None else None

def _prep_sentence(self, sentence: str) -> str:
    """English-only runtime: pass sentence straight through without Devanagari prep."""
    return sentence

def _speak_sentences(
    self,
    reply: str,
    use_prep: bool,
    lang: str = "en",
    voice_cfg: Config | None = None,
    on_audio_start: Callable[..., None] | None = None,
    on_mouth: Callable[[float], None] | None = None,
    pre_wait: Callable[[], None] | None = None,
) -> None:
    speaker = _LiveSpeaker(
        self, use_prep, lang=lang, voice_cfg=voice_cfg,
        on_audio_start=on_audio_start, display_text=reply,
        on_mouth=on_mouth, pre_wait=pre_wait,
    )
    speaker.feed(reply)
    speaker.finish()

def _build_stt_vocab_prompt(self, active_lang: str = "en") -> str:
    core = [
        "Aria", "Leo", "STT", "TTS", "Kokoro", "Ollama", "Whisper",
        "Python", "VRM", "Linux", "Fedora", "SQLite", "PyTorch", "NumPy",
        "neural network", "backpropagation", "gradient descent", "VS Code", "Konsole", "Dolphin",
        "wave", "clap", "bow", "walk", "backflip", "salute",
        "samba", "hip-hop", "catwalk", "shrug", "cross arms", "smile", "wink", "tests",
    ]
    try:
        places = [str(p.get("label") or "").strip() for p in self.life.list_places() if p.get("label")]
    except Exception:
        places = []
    try:
        ents = [str(e.get("name") or "").strip() for e in self.life.entities.list_entities() if e.get("name")]
    except Exception:
        ents = []
    seen: set[str] = set()
    out: list[str] = []
    for term in (*core, *ents, *places):
        key = term.lower()
        if term and key not in seen:
            seen.add(key)
            out.append(term)
    return ", ".join(out)

def stream_voice_stop(self, proc: subprocess.Popen[bytes], wav_path: Path, lang: str, emit: EmitFn, *, route_fn: Callable[..., Any] | None = None) -> None:
    from assistant.ui.chat_pipeline import (
        HISTORY_FETCH_LIMIT,
        NO_STAGE_DIRECTION_RULE,
        _dedup_history_for_prompt, _detect_entity_intent, _detect_explicit_app_request,
        _detect_explicit_place_request, _emit_expression_event, _entity_system_prompt,
        _lang_rule, _vibe_temperature, assemble_chat_messages, build_anti_question_note,
        build_anti_repetition_note, build_prompt_parts,
        format_local_datetime_note, get_body_director,
        guard_explicit_gesture_refusal,
        match_gesture_stem, needs_datetime_grounding, resolve_gesture, resolve_reply_language,
        strip_stage_directions, strip_trailing_filler_question, strip_trailing_question_if_forbidden,
    )
    from assistant.voice.audio import _stop_process, play_pcm_stream, stop_active_playback
    from assistant.voice.fillers import (
        DEFAULT_BUCKET_LATENCY_MS, FILLER_CHANNELS, FILLER_SAMPLE_RATE,
        classify_filler_bucket, pick_adaptive_filler, pick_tuned_filler,
        read_cached_filler_pcm, record_filler_outcome, tier_for_wav_duration,
        wav_duration_seconds,
    )
    from assistant.voice.stt import transcribe_wav
    memory, sid = MemoryStore(self.cfg.memory_db_path), self._current_session_id()
    self.tl.emit = emit
    if hasattr(self, "begin_turn"):
        self.begin_turn()
    cleaned, reply = "", ""
    v_cancelled = False
    voice_vibe_name = ""
    voice_reply_lang = "en"
    turn_start_ms = time.monotonic() * 1000.0
    filler_end_ms = 0.0
    main_ready_ms = 0.0
    main_audio_start_ms = 0.0
    active_bucket = ""
    active_target_ms = 0.0
    filler_played = False
    filler_cancelled = False
    emit_lock = threading.Lock()
    def _emit_mouth(level: float) -> None:
        with emit_lock:
            emit("mouth", {"level": round(max(0.0, min(1.0, float(level))), 3)})
    ready_event = threading.Event()
    filler_thread: threading.Thread | None = None
    filler_gen: int | None = None
    def _wait_filler() -> None:
        if filler_thread is not None and filler_thread.is_alive():
            filler_thread.join(timeout=6.0)
    def _cancel_filler() -> None:
        nonlocal filler_thread, filler_cancelled
        if filler_thread is None:
            return
        filler_cancelled = True
        with self.lock:
            self.playback_gen += 1
            self.stop_speaking_event.set()
        stop_active_playback()
        filler_thread.join(timeout=1.5)
        filler_thread = None
        _emit_mouth(0.0)
    filler_cache_miss = False
    def _start_filler_pair(ent_id_f: str, vc_f: Config, active_lang_f: str, user_text_f: str, *, wav_dur_f: float = 0.0, use_think: bool = False, kb_hit: bool = False, tier_override: str | None = None) -> bool:
        nonlocal filler_thread, filler_gen, active_bucket, active_target_ms, filler_played, filler_cache_miss
        cache_dir = self.cfg.data_dir / "voice_cache" / "fillers"
        bucket = classify_filler_bucket(user_text_f, wav_duration_s=wav_dur_f, think=use_think, kb_triggered=kb_hit)
        # Even when user enables thinking_fillers, cap to 1 ultra-short natural line ONLY on complex turns.
        if bucket != "complex_query" and tier_override != "long":
            return False
        stage1 = pick_tuned_filler(
            memory, ent_id_f, bucket, active_lang_f, user_text_f, self._recent_filler_ids,
            voice_id=vc_f.voice_model, cache_dir=cache_dir, provider=vc_f.voice_provider,
            tier_override="short", max_words=3,
        )
        if stage1 is None:
            filler_cache_miss = True
            return False
        s1_pcm = read_cached_filler_pcm(vc_f.voice_model, str(stage1["text"]), cache_dir=cache_dir)
        if not s1_pcm:
            filler_cache_miss = True
            return False
        active_bucket = bucket
        active_target_ms = float(stage1.get("target_ms") or DEFAULT_BUCKET_LATENCY_MS.get(bucket, 2800.0) * 0.78)
        filler_played = True
        filler_gen = self.next_playback_gen()
        fid = int(stage1["id"])
        with self.lock:
            self._recent_filler_ids = [*self._recent_filler_ids[-2:], fid]
        memory.increment_filler_uses(fid)
        s1_text = str(stage1["text"])
        def _play_one(pcm1: bytes = s1_pcm, txt1: str = s1_text, fgen: int = filler_gen) -> None:
            nonlocal filler_end_ms
            try:
                if self.is_playback_cancelled(fgen):
                    return
                try:
                    print(f'[FILLER] tier=short text="{txt1}"', flush=True)
                    play_pcm_stream(
                        (pcm1,), sample_rate=FILLER_SAMPLE_RATE, channels=FILLER_CHANNELS,
                        lead_silence_ms=100, stop_event=self.stop_speaking_event, on_mouth=_emit_mouth,
                    )
                except Exception as exc:
                    print(f"[FILLER error] stage1 failed: {exc}", file=sys.stderr, flush=True)
            finally:
                filler_end_ms = time.monotonic() * 1000.0
        filler_thread = threading.Thread(target=_play_one, name="filler-play", daemon=True)
        filler_thread.start()
        return True

    try:
        _stop_process(proc)
        self.set_state("THINKING")
        req_lang = "en"
        active_lang = "en"
        pre_ent = self.active_entity()
        pre_vc, pre_skip = _entity_voice_cfg(self.cfg, pre_ent)
        wav_dur = wav_duration_seconds(wav_path)
        pre_tier = tier_for_wav_duration(wav_dur)
        if self.thinking_fillers and pre_tier and (not pre_skip) and pre_ent["kind"] != "pet":
            _start_filler_pair(pre_ent["id"], pre_vc, active_lang, "", wav_dur_f=wav_dur, tier_override=pre_tier)
        stt_lang = "en"
        init_p = self._build_stt_vocab_prompt("en")
        try:
            t_stt = time.monotonic()
            hw_terms = (pre_ent.get("name") or self.cfg.persona_name, "Lumen", self.cfg.persona_user_name, *self.cfg.stt_hotwords)
            tx_kw: dict[str, Any] = {
                "model_size": self.cfg.whisper_model,
                "language": stt_lang,
                "beam_size": self.cfg.whisper_beam_size,
                "initial_prompt": init_p,
                "condition_on_previous_text": self.cfg.whisper_condition_on_previous_text,
                "repetition_penalty": self.cfg.whisper_repetition_penalty,
                "no_repeat_ngram_size": self.cfg.whisper_no_repeat_ngram_size,
            }
            try:
                import inspect as _insp
                tx_params = _insp.signature(transcribe_wav).parameters
                if "hotwords" in tx_params or any(p.kind == _insp.Parameter.VAR_KEYWORD for p in tx_params.values()):
                    tx_kw["hotwords"] = hw_terms
            except (TypeError, ValueError):
                tx_kw["hotwords"] = hw_terms
            raw_tx, _det_stt_lang = transcribe_wav(wav_path, **tx_kw)
            cleaned = str(raw_tx or "").strip()
            stt_ms = int((time.monotonic() - t_stt) * 1000)
            print(f'[STT] {stt_ms}ms text="{cleaned}"', flush=True)
        finally:
            wav_path.unlink(missing_ok=True)
        if not cleaned:
            _cancel_filler()
            emit("error", {"message": "No speech detected."}); return
        if _VOICE_STOP_RE.match(cleaned):
            _cancel_filler()
            self.interrupt_speaking()
            emit("transcript", {"text": cleaned, "language": active_lang})
            ack = "Okay, stopping."
            self._emit_expression_event(emit, self.life.active_speaker, "soft_smile")
            emit("token", {"text": ack})
            self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": ack, "error": None}
            return
        emit("transcript", {"text": cleaned, "language": active_lang})
        use_prep = False
        reg, client = self._runtime(memory)
        ent_intent = _detect_entity_intent(cleaned, self.life)
        if ent_intent is not None:
            act, target_eid, switch_w = ent_intent
            if act == "portal_dismiss":
                from assistant.voice.tts import build_proportional_cues
                _cancel_filler()
                emit("world", self.life.portal_dismiss(target_eid))
                reply = f"Sent {target_eid.title()} back."
                dur = max(0, len(reply) * 35)
                emit("token", {"text": reply})
                emit("audio_start", {"entity_id": self.life.active_speaker, "duration_ms": dur, "cues": build_proportional_cues(reply, dur)})
                emit("audio_end", {"entity_id": self.life.active_speaker})
                memory.add_chat_message(sid, "user", cleaned, entity_id=self.life.active_speaker)
                memory.add_chat_message(sid, "assistant", reply, entity_id=self.life.active_speaker)
                self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": None}
                return
            if act == "portal_bring":
                emit("world", self.life.portal_bring(target_eid))
            else:
                emit("world", self.life.summon_entity(target_eid, switch_world=switch_w))
        active_ent = self.active_entity()
        ent_id = active_ent["id"]
        voice_cfg, skip_tts = _entity_voice_cfg(self.cfg, active_ent)
        ent_names = {e["id"]: e["name"] for e in self.life.entities.list_entities()}
        eff_prov_v = resolve_tts_provider(voice_cfg, active_lang)
        use_prep = False
        is_edge_batch = (not skip_tts) and eff_prov_v in {"edge", "kokoro"}
        live_speaker: _LiveSpeaker | None = None
        audio_sent = False
        def _emit_audio_start(meta: dict[str, Any] | None = None) -> None:
            nonlocal audio_sent, main_audio_start_ms
            if audio_sent:
                return
            audio_sent = True
            main_audio_start_ms = time.monotonic() * 1000.0
            self.set_state("SPEAKING")
            m = meta or {}
            cues = list(m.get("cues") or [])
            beats = build_expression_timeline(
                reply, user_text=cleaned, cues=cues or None, base_expr=voice_turn_expr,
                expr_map=self.life.entities.load_expressions(ent_id),
            )
            payload: dict[str, Any] = {
                "entity_id": ent_id,
                "duration_ms": int(m.get("duration_ms") or 0),
                "cues": cues,
                "expression_beats": beats,
            }
            if reply:
                payload["text"] = reply
            emit("audio_start", payload)
        on_audio = _emit_audio_start
        self.life.note_interaction(cleaned)
        places_v = self.life.list_places()
        cur_pid_v = str(self.life.snapshot().get("place_id") or "")
        cur_anchors_v = next((p.get("anchors") or [] for p in places_v if p.get("id") == cur_pid_v), [])
        v_router_ms = 0.0
        v_llm_ms = 0.0
        t_rv = time.monotonic()
        intent_v = (route_fn or route_turn_intent)(
            client, cleaned, places_v, cur_anchors_v, is_voice_turn=True,
            fallback_fn=lambda t: _intent_from_directives(t, is_voice_turn=True),
            worlds_3d=bool(self.cfg.feature_worlds_3d),
        )
        v_router_ms = (time.monotonic() - t_rv) * 1000.0
        self._apply_envelope_meta(
            {"move_place": intent_v["move_place"], "move_anchor": intent_v["move_anchor"], "camera": intent_v["camera"], "expression": "neutral"},
            emit, ent_id,
        )
        if intent_v["speak_mode"] == "repeat_last":
            _cancel_filler()
            hist = memory.recent_chat_messages(session_id=sid, limit=24)
            last_asst = _find_last_substantive_reply(hist)
            if last_asst:
                reply = _strip_expr_global(last_asst).strip()
                vrep_expr = infer_expression(reply, cleaned)
                self._emit_expression_event(emit, ent_id, vrep_expr)
                emit("token", {"text": reply, "replay": True})
                self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=vrep_expr)
                self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": None}
                return
        if intent_v["speak_mode"] == "say_exact" and intent_v["say_text"]:
            _cancel_filler()
            reply = intent_v["say_text"]
            uname = (self.cfg.persona_user_name or "").strip()
            if uname:
                reply = re.sub(rf"\b{re.escape(uname)}\b", uname, reply, flags=re.IGNORECASE)
            vsay_expr = infer_expression(reply, cleaned)
            self._emit_expression_event(emit, ent_id, vsay_expr)
            emit("token", {"text": reply})
            self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=vsay_expr)
            self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": None}
            return
        if not intent_v["clean_prompt"] and (intent_v["camera"] != "keep" or intent_v["move_place"] or intent_v["move_anchor"]):
            _cancel_filler()
            reply = (
                "Right here — what's up?"
                if intent_v["camera"] == "closeup"
                else ("Heading back to my spot." if intent_v["camera"] == "room" else "Moved over.")
            )
            vcam_expr = "soft_smile" if intent_v["camera"] == "closeup" else "neutral"
            self._emit_expression_event(emit, ent_id, vcam_expr)
            emit("token", {"text": reply})
            memory.add_chat_message(sid, "user", cleaned, entity_id=ent_id)
            memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            self._speak_reply_sse(reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=vcam_expr)
            self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": None}
            return
        voice_turn_expr = "neutral"
        effective_v = intent_v["clean_prompt"] or cleaned
        explicit_place_v = None if (active_ent["kind"] == "pet" or not self.cfg.feature_worlds_3d) else _detect_explicit_place_request(effective_v, self.life)
        explicit = None if active_ent["kind"] == "pet" else (_detect_explicit_app_request(effective_v, self.cfg.desktop_apps) or explicit_place_v)
        if explicit is not None:
            _cancel_filler()
            reply = _strip_expr_global(self._run_tool_and_reply(reg, client, explicit, effective_v, active_lang, emit, voice=True)).strip()
            voice_turn_expr = infer_expression(reply, effective_v)
        else:
            def _safe_emit(ev: str, payload: dict[str, Any]) -> None:
                with emit_lock:
                    emit(ev, payload)
            gesture_stem_v = match_gesture_stem(effective_v) or match_gesture_stem(cleaned)
            kb_blk, kb_hits = self._kb_hits(effective_v, reg) if active_ent["kind"] != "pet" else ("", [])
            if kb_hits: emit("kb", {"hits": kb_hits})
            is_showcase_v = _detect_expr_showcase(effective_v) or _detect_expr_showcase(cleaned)
            req_expr_v = None if is_showcase_v else (_detect_req_expr(effective_v) or _detect_req_expr(cleaned))
            is_unrigged_v = _detect_unrigged_body(effective_v) or _detect_unrigged_body(cleaned)
            installed_clips_v = self.life.entities.list_animation_clips(ent_id) if (gesture_stem_v or is_unrigged_v or req_expr_v) else []
            enabled_clips_v = [c for c in installed_clips_v if not c.get("disabled")]
            available_gestures_v = (
                {str(c.get("stem") or "").lower() for c in enabled_clips_v}
                | {str(c.get("canonical") or "").lower() for c in enabled_clips_v}
            )
            resolved_gesture_v: str | None = None
            if gesture_stem_v:
                cand_v = resolve_gesture(gesture_stem_v, available=available_gestures_v)
                if cand_v in available_gestures_v:
                    resolved_gesture_v = cand_v
            body_dir_v = get_body_director(self)
            if filler_thread is None and self.thinking_fillers and not skip_tts and active_ent["kind"] != "pet" and not resolved_gesture_v:
                use_think = False if intent_v["speak_mode"] in {"say_exact", "repeat_last"} else should_think_voice(effective_v, self.think_mode)
                started = _start_filler_pair(ent_id, voice_cfg, active_lang, effective_v, wav_dur_f=wav_dur, use_think=use_think, kb_hit=bool(kb_hits))
                if not started and filler_cache_miss and self._client_override is None:
                    print("[FILLERS] no cached filler available for this turn (warming priority set)", flush=True)
                    self.warm_fillers()
            learn_blk = (
                build_learning_context(memory, effective_v, entity_id=ent_id, entity_names=ent_names)
                if self.cfg.feature_auto_lessons else ""
            )
            learn_part = f"\n\n{learn_blk}" if learn_blk else ""
            snap_v = self.life.snapshot("voice")
            dt_note_v = format_local_datetime_note() if needs_datetime_grounding(effective_v) else ""
            if self.cfg.feature_life_routines and self.cfg.feature_worlds_3d and self.cfg.ui_stage_mode != "portrait":
                wn_v = self.life.prompt_note("voice", entity=active_ent)
                life_note = f"{dt_note_v}\n{wn_v}".strip() if dt_note_v else wn_v
            else:
                life_note = dt_note_v
            life_part = f"\n\n{life_note}" if life_note else ""
            if self.cfg.feature_worlds_3d and (intent_v["camera"] != "keep" or intent_v["move_place"] or intent_v["move_anchor"]):
                life_part += "\n\n[Action already done: moved/camera updated. Answer only the user's question directly without repeating move confirmations or refusing.]"
            full_history_v = [
                {"role": m["role"], "content": m["content"]}
                for m in memory.recent_chat_messages(session_id=sid, limit=HISTORY_FETCH_LIMIT)
            ]
            history = full_history_v[-12:]
            vibe_v = analyze_turn_vibe(effective_v, history, time_slot=str(snap_v.get("time_slot") or "night"))
            voice_vibe_name = vibe_v["vibe"]
            voice_reply_lang = active_lang
            vibe_part_v = f"\n\n{format_vibe_note(vibe_v)}"
            style_part_v = self._format_style_exemplars(memory, effective_v, ent_id, active_lang)
            anti_rep_v = build_anti_repetition_note(history)
            anti_q_v = build_anti_question_note(history, effective_v)
            anti_rep_part_v = f"\n\n{anti_rep_v}" if anti_rep_v else ""
            req_expr_note_v = (
                " Your avatar IS currently cycling through its facial expressions on screen right now. React playfully in 1 short sentence."
                if is_showcase_v else (
                    f' Your avatar IS currently displaying the "{req_expr_v}" facial expression on screen. '
                    "React naturally in 1 fresh short sentence without reusing wording from your previous reply — never say your face is not animated."
                    if req_expr_v else ""
                )
            )
            unrigged_note_v = ""
            if resolved_gesture_v:
                exp_dec_v = body_dir_v.select(
                    entity_id=ent_id, user_text=effective_v, expression=(req_expr_v or vibe_v["expression_hint"]),
                    entities=self.life.entities, explicit_gesture=resolved_gesture_v,
                    installed_clips=installed_clips_v,
                )
                _safe_emit("gesture", {"entity_id": ent_id, "gesture": resolved_gesture_v, "explicit": True, "reason": exp_dec_v.reason})
                label_v = resolved_gesture_v.replace("_", " ")
                unrigged_note_v = (
                    f' You just performed "{label_v}" playfully right in front of the user — react happily in first person (1 short sentence). '
                    "NEVER say you can't physically do it, don't have a body, or can't perform it; "
                    "never mention '3D body', 'avatar', or 'on screen', and never add bracketed [stage directions]."
                )
            elif is_unrigged_v:
                clip_label_v = (gesture_stem_v or "that gesture").replace("_", " ")
                unrigged_note_v = (
                    f' Do NOT pretend to do this arm/hand action; the "{clip_label_v}" gesture clip is NOT loaded on disk yet. '
                    "Warmly decline in 1 short sentence without repeating earlier closers."
                )
            short_words_v = len(str(effective_v or cleaned or "").strip().split())
            if (resolved_gesture_v or req_expr_v) and 0 < short_words_v <= 3:
                unrigged_note_v += " Reply in 1 playful short sentence ending with a period (no tacked-on question)."
            voice_turn_expr = req_expr_v or vibe_v["expression_hint"]
            voice_think = False if intent_v["speak_mode"] in {"say_exact", "repeat_last"} else (should_think_voice(effective_v, self.think_mode) and active_ent["kind"] != "pet")
            voice_hint_txt = _VOICE_REPLY_HINT
            static_sys_v, dynamic_sys_v = build_prompt_parts(
                _entity_system_prompt(self.cfg, active_ent, lang="en"),
                learn_part=learn_part, life_part=life_part,
                vibe_part=vibe_part_v, style_part=style_part_v, anti_rep_part=anti_rep_part_v,
            )
            turn_rule_v = _lang_rule("en") + f" {voice_hint_txt} {NO_STAGE_DIRECTION_RULE}" + (f" {anti_q_v}" if anti_q_v else "") + req_expr_note_v + unrigged_note_v
            dyn_tail_v = dynamic_sys_v.strip()
            trailing_sys_v = f"{dyn_tail_v}\n\n{turn_rule_v}" if dyn_tail_v else turn_rule_v
            msgs = assemble_chat_messages(
                static_sys_v, full_history_v, trailing_sys_v,
                f"{kb_blk}{effective_v}",
            )
            v_pipe: Any = None
            v_pipe_audio_sent = False
            v_ttft_ms = -1.0
            v_gen = self.playback_gen if filler_thread is not None else self.next_playback_gen()
            t_lv = time.monotonic()
            if not skip_tts and eff_prov_v == "kokoro":
                from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer
                def _v_pipe_start(meta: dict[str, Any] | None = None) -> None:
                    nonlocal v_pipe_audio_sent, main_audio_start_ms
                    with emit_lock:
                        if v_pipe_audio_sent: return
                        v_pipe_audio_sent = True
                        main_audio_start_ms = time.monotonic() * 1000.0
                        self.set_state("SPEAKING")
                        m = meta or {}
                        cues = list(m.get("cues") or [])
                        seg_txt = str(m.get("text") or "")
                        seg_expr = str(m.get("expression") or "").strip().lower()
                        beats = build_expression_timeline(
                            seg_txt, user_text=cleaned, cues=cues or None, base_expr=seg_expr or voice_turn_expr,
                            expr_map=self.life.entities.load_expressions(ent_id),
                        )
                        payload: dict[str, Any] = {
                            "entity_id": ent_id, "duration_ms": int(m.get("duration_ms") or 0),
                            "cues": cues, "visemes": list(m.get("visemes") or []), "expression_beats": beats, "text": seg_txt, "stream": True,
                        }
                        if seg_expr: payload["expression"] = seg_expr
                        emit("audio_start", payload)
                def _v_pipe_seg(meta: dict[str, Any]) -> None:
                    with emit_lock:
                        cues = list(meta.get("cues") or [])
                        seg_txt = str(meta.get("text") or "")
                        seg_expr = str(meta.get("expression") or "").strip().lower()
                        beats = build_expression_timeline(
                            seg_txt, user_text=cleaned, cues=cues or None, base_expr=seg_expr or voice_turn_expr,
                            expr_map=self.life.entities.load_expressions(ent_id),
                        )
                        payload = {
                            "entity_id": ent_id, "duration_ms": int(meta.get("duration_ms") or 0),
                            "cues": cues, "visemes": list(meta.get("visemes") or []), "expression_beats": beats, "text": seg_txt, "index": int(meta.get("index") or 1),
                        }
                        if seg_expr: payload["expression"] = seg_expr
                        emit("audio_segment", payload)
                v_pipe = KokoroSentenceStreamer(
                    voice_cfg, expression=voice_turn_expr,
                    stop_check=lambda: self.is_playback_cancelled(v_gen),
                    on_audio_start=_v_pipe_start, on_segment=_v_pipe_seg,
                    on_amplitude=_emit_mouth, pre_wait=_wait_filler, t0=t_lv,
                )
                if hasattr(self, "set_active_streamer"):
                    self.set_active_streamer(v_pipe)
            elif not skip_tts and not is_edge_batch:
                live_speaker = _LiveSpeaker(
                    self, use_prep, lang="en", voice_cfg=voice_cfg,
                    on_audio_start=on_audio, on_mouth=_emit_mouth, pre_wait=_wait_filler,
                )
                if hasattr(self, "set_active_streamer"):
                    self.set_active_streamer(live_speaker)
            expr_emitted_v = False
            if is_showcase_v:
                expr_emitted_v = True
                _safe_emit("expression_showcase", {"expressions": list(_SHOWCASE_EXPRS), "step_ms": 1400})
            elif req_expr_v:
                expr_emitted_v = True
                _emit_expression_event(self, _safe_emit, ent_id, req_expr_v, explicit=True)
            def _on_expr_v(name: str) -> None:
                nonlocal expr_emitted_v, voice_turn_expr
                if req_expr_v or is_showcase_v:
                    return
                expr_emitted_v = True
                voice_turn_expr = str(name or voice_turn_expr).strip().lower()
                self._emit_expression_event(_safe_emit, ent_id, voice_turn_expr)
            def _on_v_tok(chunk: str) -> None:
                nonlocal v_ttft_ms
                if v_ttft_ms < 0: v_ttft_ms = (time.monotonic() - t_lv) * 1000.0
                if v_pipe is not None:
                    pipe_chunk = _META_LEAK_RE.sub("", _strip_expr_stream(chunk)) if ("\n" in chunk or "[" in chunk) else chunk
                    v_pipe.feed(_REPLY_EMOJI_RE.sub("", pipe_chunk))
                elif live_speaker is not None:
                    live_speaker.feed(chunk)
            def _on_v_inline_expr(expr: str) -> None:
                if v_pipe is not None:
                    v_pipe.set_pending_expression(expr)
            try:
                voice_num_predict = pick_num_predict(effective_v, default_predict=self.cfg.num_predict, think=voice_think)
                voice_temp = _vibe_temperature(voice_vibe_name, has_tools=bool(kb_hits))
                if req_expr_v:
                    voice_num_predict = min(voice_num_predict, 56)
                    voice_temp = 0.48
                res, state = self._stream_buffered(
                    client, msgs, voice_think, _safe_emit,
                    on_stream_tok=(_on_v_tok if (v_pipe is not None or live_speaker is not None) else None),
                    on_expr=_on_expr_v,
                    on_inline_expr=(_on_v_inline_expr if v_pipe is not None else None),
                    defer_emit=is_edge_batch and (live_speaker is None),
                    repeat_penalty=1.14, num_predict=voice_num_predict, temperature=voice_temp,
                )
            finally:
                v_llm_ms = (time.monotonic() - t_lv) * 1000.0
                main_ready_ms = time.monotonic() * 1000.0
                ready_event.set()
            if not res.ok:
                if v_pipe: v_pipe.finish()
                if live_speaker: live_speaker.finish()
                emit("error", {"message": res.error or "model request failed"}); return
            if state != "stream" and active_ent["kind"] != "pet" and (call := parse_tool_call(res.content)) is not None:
                if v_pipe: v_pipe.finish()
                v_pipe = None
                if live_speaker: live_speaker.finish()
                live_speaker = None
                reply = _clean_assistant_reply(self._run_tool_and_reply(reg, client, call, cleaned, "en", emit, voice=True))
                if not expr_emitted_v:
                    voice_turn_expr = infer_expression(reply, cleaned)
                    self._emit_expression_event(_safe_emit, ent_id, voice_turn_expr)
            else:
                raw_clean_v = strip_stage_directions(_clean_assistant_reply(res.content))
                reply = strip_trailing_filler_question(
                    strip_trailing_question_if_forbidden(raw_clean_v, cleaned),
                    cleaned,
                )
                reply = guard_explicit_gesture_refusal(reply, resolved_gesture_v)
                if (resolved_gesture_v or req_expr_v) and 0 < short_words_v <= 3 and "?" in reply:
                    _parts_v = [s.strip() for s in re.split(r"(?<=[.!])\s+", reply.strip()) if s.strip()]
                    if len(_parts_v) >= 2 and _parts_v[-1].endswith("?") and not _parts_v[0].endswith("?"):
                        reply = " ".join(s for s in _parts_v if not s.endswith("?")).strip() or reply
                if not expr_emitted_v:
                    inferred_v = infer_expression(reply, cleaned)
                    voice_turn_expr = inferred_v if inferred_v != "soft_smile" else vibe_v["expression_hint"]
                if not resolved_gesture_v and not is_unrigged_v and active_ent["kind"] != "pet":
                    dec_v = body_dir_v.select(
                        entity_id=ent_id, user_text=effective_v, reply_text=reply,
                        expression=voice_turn_expr, entities=self.life.entities,
                        explicit_gesture="",
                    )
                    voice_turn_expr = dec_v.expression
                    if dec_v.gesture:
                        _safe_emit("gesture", {
                            "entity_id": ent_id,
                            "gesture": dec_v.gesture,
                            "explicit": False,
                            "reason": dec_v.reason,
                        })
                if not expr_emitted_v:
                    _emit_expression_event(self, _safe_emit, ent_id, voice_turn_expr)
                if state != "stream" and reply and not (is_edge_batch and live_speaker is None):
                    emit("token", {"text": reply})
                    if live_speaker: live_speaker.feed(reply)
        if reply and not (hasattr(self, "cancel_event") and self.cancel_event.is_set()):
            memory.add_chat_message(sid, "user", cleaned, entity_id=ent_id); memory.add_chat_message(sid, "assistant", reply, entity_id=ent_id)
            self._maybe_emit_hint(memory, cleaned, emit)
            barge_mon_v: Any = None
            try:
                if not skip_tts:
                    barge_mon_v = start_barge_in_guard(self, emit, emit_lock=emit_lock)
                if skip_tts:
                    from assistant.voice.tts import build_proportional_cues
                    dur = max(0, len(reply) * 35)
                    _emit_audio_start({"duration_ms": dur, "cues": build_proportional_cues(reply, dur)})
                elif v_pipe is not None:
                    try:
                        if not v_pipe.has_pending():
                            v_pipe.feed_sentence(reply)
                        v_pipe.finish()
                        out_vp = v_pipe.wait()
                        if self.is_playback_cancelled(v_gen):
                            v_cancelled = True
                        elif not v_pipe_audio_sent:
                            raise RuntimeError("Kokoro streamer produced no audio")
                        else:
                            audio_sent = True
                            print(
                                f"[TURN] provider=kokoro router={v_router_ms:.0f}ms ttft={max(0.0, v_ttft_ms):.0f}ms "
                                f"llm_s1={out_vp['llm_s1_ms']:.0f}ms llm_total={v_llm_ms:.0f}ms "
                                f"tts_s1={out_vp['tts_s1_ms']:.0f}ms total_to_audio={v_router_ms + out_vp['first_audio_ms']:.0f}ms",
                                flush=True,
                            )
                    except Exception as exc:
                        if self.is_playback_cancelled(v_gen):
                            v_cancelled = True
                        else:
                            print(f"[TTS fallback] kokoro pipe failed ({type(exc).__name__}: {exc}); falling back to edge", file=sys.stderr, flush=True)
                            if v_pipe_audio_sent:
                                audio_sent = True
                            else:
                                from assistant.voice.providers.edge_provider import prosody_for_expression, stream_edge_chunks_to_pwcat
                                rate_v, pitch_v = prosody_for_expression(voice_turn_expr, fallback_rate=voice_cfg.voice_rate)
                                fb_vc = _cfg_with(voice_cfg, voice_provider="edge")
                                _wait_filler()
                                fa, _timings = stream_edge_chunks_to_pwcat(reply, fb_vc, stop_check=lambda: self.is_playback_cancelled(v_gen), on_audio_start=_emit_audio_start, on_mouth=_emit_mouth, rate=rate_v, pitch=pitch_v)
                                if not audio_sent and not self.is_playback_cancelled(v_gen): _emit_audio_start()
                                print(f"[TURN] provider=edge router={v_router_ms:.0f}ms llm={v_llm_ms:.0f}ms tts_first={max(0.0, fa):.0f}ms total_to_audio={v_router_ms + v_llm_ms + max(0.0, fa):.0f}ms", flush=True)
                elif is_edge_batch and live_speaker is None:
                    gen = self.playback_gen if filler_thread is not None else self.next_playback_gen()
                    t0 = time.monotonic()
                    if eff_prov_v == "kokoro":
                        try:
                            from assistant.voice.providers.kokoro_provider import stream_kokoro_to_pwcat
                            out_kv = stream_kokoro_to_pwcat(
                                reply, voice_cfg, expression=voice_turn_expr,
                                stop_check=lambda: self.is_playback_cancelled(gen),
                                on_audio_start=_emit_audio_start, on_amplitude=_emit_mouth,
                                pre_wait=_wait_filler,
                            )
                            fam_kv = float(out_kv.get("first_audio_ms") or 0.0) if isinstance(out_kv, dict) else 0.0
                            print(f"[TTS] lang={active_lang} provider=kokoro voice={voice_cfg.voice_kokoro_voice} first_audio={int(fam_kv)}ms total={int((time.monotonic() - t0) * 1000)}ms", flush=True)
                            print(f"[TURN] provider=kokoro router={v_router_ms:.0f}ms llm={v_llm_ms:.0f}ms tts_first={fam_kv:.0f}ms total_to_audio={v_router_ms + v_llm_ms + fam_kv:.0f}ms", flush=True)
                            if not audio_sent:
                                _emit_audio_start()
                            continue_edge = False
                        except Exception as exc:
                            print(f"[TTS fallback] kokoro failed ({type(exc).__name__}: {exc}); falling back to edge", file=sys.stderr, flush=True)
                            continue_edge = not self.is_playback_cancelled(gen)
                    else:
                        continue_edge = True
                    if continue_edge:
                        from assistant.voice.providers.edge_provider import prosody_for_expression, stream_edge_chunks_to_pwcat
                        rate_v, pitch_v = prosody_for_expression(voice_turn_expr, fallback_rate=voice_cfg.voice_rate)
                        try:
                            import inspect
                            sig = inspect.signature(stream_edge_chunks_to_pwcat).parameters
                            kw: dict[str, Any] = {
                                "stop_check": lambda: self.is_playback_cancelled(gen),
                                "on_audio_start": _emit_audio_start,
                            }
                            if "on_mouth" in sig:
                                kw["on_mouth"] = _emit_mouth
                            if "rate" in sig:
                                kw["rate"] = rate_v
                            if "pitch" in sig:
                                kw["pitch"] = pitch_v
                            if "pre_wait" in sig:
                                kw["pre_wait"] = _wait_filler
                            else:
                                _wait_filler()
                            fa, _timings = stream_edge_chunks_to_pwcat(reply, voice_cfg, **kw)
                            print(f"[TTS] lang={active_lang} provider=edge rate={rate_v} pitch={pitch_v} first_audio={int(max(0.0, fa))}ms total={int((time.monotonic() - t0) * 1000)}ms", flush=True)
                            print(f"[TURN] provider=edge router={v_router_ms:.0f}ms llm={v_llm_ms:.0f}ms tts_first={max(0.0, fa):.0f}ms total_to_audio={v_router_ms + v_llm_ms + max(0.0, fa):.0f}ms", flush=True)
                            if not audio_sent:
                                _emit_audio_start()
                        except Exception as exc:
                            print(f"[TTS error] edge-tts batch failed ({exc}); falling back to piper", file=sys.stderr, flush=True)
                            if not self.is_playback_cancelled(gen):
                                try:
                                    _wait_filler()
                                    fb_cfg = _cfg_with(voice_cfg, voice_provider="piper", voice_single_voice=True, voice_model=voice_cfg.voice_fallback_model or voice_cfg.en_voice_model)
                                    self._speak_sentences(reply, False, lang=active_lang, voice_cfg=fb_cfg, on_audio_start=on_audio, on_mouth=_emit_mouth)
                                except Exception as fb_exc:
                                    emit("audio_error", {"message": str(fb_exc)})
                elif live_speaker is not None:
                    live_speaker.finish()
                else:
                    _wait_filler()
                    self._speak_sentences(reply, use_prep, lang=active_lang, voice_cfg=voice_cfg, on_audio_start=on_audio, on_mouth=_emit_mouth)
            finally:
                if barge_mon_v is not None:
                    barge_mon_v.stop()
                _wait_filler()
                _emit_mouth(0.0)
                if audio_sent:
                    emit("audio_end", {"entity_id": ent_id})
                elif reply and is_edge_batch and live_speaker is None:
                    emit("token", {"text": reply})
                if filler_played and (not filler_cancelled) and active_bucket and main_audio_start_ms > 0:
                    f_end = filler_end_ms or main_audio_start_ms
                    m_ready = main_ready_ms or main_audio_start_ms
                    gap_ms = max(0.0, main_audio_start_ms - f_end)
                    overrun_ms = max(0.0, f_end - m_ready)
                    total_wait_ms = max(0.0, m_ready - turn_start_ms)
                    try:
                        record_filler_outcome(memory, active_bucket, total_wait_ms, gap_ms, overrun_ms)
                        print(f"[FILLER-TUNE] bucket={active_bucket} target={int(active_target_ms)}ms gap={int(gap_ms)}ms overrun={int(overrun_ms)}ms", flush=True)
                    except Exception:
                        pass
        else:
            _wait_filler()
            _emit_mouth(0.0)
        self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": None}
    except Exception as exc:
        if hasattr(self, "cancel_event") and self.cancel_event.is_set():
            v_cancelled = True
            _emit_mouth(0.0)
        else:
            self.last_voice = {"ts": time.time(), "transcript": cleaned, "reply": reply, "error": str(exc)}
            emit("error", {"message": str(exc)})
    finally:
        if hasattr(self, "set_active_streamer"):
            self.set_active_streamer(None)
        if hasattr(self, "end_turn"):
            self.end_turn()
        wav_path.unlink(missing_ok=True)
        memory.close()
        if not (self.stop_speaking_event.is_set() and self.state == "LISTENING"):
            self.set_state("IDLE")
        self.tl.emit = None
        done_v: dict[str, Any] = {"reply": reply, "transcript": cleaned, "lang": voice_reply_lang, "vibe": voice_vibe_name}
        if v_cancelled or (hasattr(self, "cancel_event") and self.cancel_event.is_set()):
            done_v["cancelled"] = True
        emit("done", done_v)
