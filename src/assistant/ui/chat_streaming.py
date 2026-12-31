"""SSE event helpers, token streaming buffer, envelope metadata, and Kokoro pipe dispatch helpers."""

from __future__ import annotations

import re, sys, threading
from typing import Any, Callable

from assistant.life.vibe import build_expression_timeline
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient
from assistant.ui.chat_routing import strip_stage_directions
from assistant.ui.expression_policy import (
    _EXPR_BUF_PREFIXES,
    _PARTIAL_INLINE_TAG_RE,
    _extract_inline_expr,
    _join_stream_chunk,
    _resolve_expr,
    _strip_expr_stream,
    strip_unregistered_bracket_tags,
)
from assistant.ui.envelope import StreamingEnvelopeParser, TURN_ENVELOPE_SCHEMA, build_envelope_instruction
from assistant.ui.voice_pipeline import _cfg_with

EmitFn = Callable[[str, dict[str, Any]], None]


class _TurnCancelled(Exception):
    """Internal control-flow signal raised when an active turn is cancelled."""


_LEADING_STAGE_START_RE = (
    "claps", "winks", "waves", "smiles", "grins", "nods", "shrugs", "laughs",
    "giggles", "chuckles", "bows", "salutes", "blushes", "sighs", "facepalms",
    "pouts", "smirks", "tilts", "dances", "cheers", "beams", "applauds",
)


_PARTIAL_BRACKET_PROSE_RE = re.compile(r"\[[^\]\n]{0,160}$")


def _emit_clean_text_chunk(raw: str, on_inline_expr: Callable[[str], None] | None, send_tok: Callable[[str], None], set_gap: Callable[[], None]) -> None:
    from assistant.ui.envelope import _EXPR_FIND_RE
    pos = 0
    for m in _EXPR_FIND_RE.finditer(raw):
        seg = strip_stage_directions(strip_unregistered_bracket_tags(_strip_expr_stream(raw[pos:m.start()])))
        if seg:
            send_tok(seg)
        tok = (m.group(1) or m.group(2) or "").strip().lower()
        if tok and on_inline_expr is not None:
            on_inline_expr(_resolve_expr(tok))
        set_gap()
        pos = m.end()
    tail = strip_stage_directions(strip_unregistered_bracket_tags(_strip_expr_stream(raw[pos:])))
    if tail:
        send_tok(tail)


def _needs_stage_buffer(s: str) -> bool:
    """Return True while leading streamed text might be an incomplete stage direction."""
    if len(s) >= 72:
        return False
    if s.startswith("*") and not s.startswith("**"):
        return "*" not in s[1:]
    if s.startswith("("):
        return ")" not in s[1:]
    low = s.lower()
    if any(v.startswith(low) for v in _LEADING_STAGE_START_RE) and " " not in low:
        return True
    first = low.split(None, 1)[0].rstrip(".,!?:;") if low else ""
    if first in _LEADING_STAGE_START_RE:
        return not any(ch in s for ch in ".!?\n")
    return False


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
        if not emitted_acc:
            out = out.lstrip(" \t")
            if not out:
                return
        elif emitted_acc[-1] in " \t" and out[0] in " \t":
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
        elif not flush and (pb := _PARTIAL_BRACKET_PROSE_RE.search(raw)) is not None and len(raw) - pb.start() < 160:
            # Hold unclosed prose bracket tags like "[hip hop animation playing..." so they never stream out.
            if not re.match(r"^\[\s*[\d\"'#]", raw[pb.start():]):
                tag_tail, raw = raw[pb.start():], raw[:pb.start()]
        if not raw:
            return
        if "[" in raw:
            def _set_gap() -> None:
                nonlocal tag_gap
                tag_gap = bool(emitted_acc)
            _emit_clean_text_chunk(raw, on_inline_expr, _send_tok, _set_gap)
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
        elif _needs_stage_buffer(s):
            return
        else:
            cleaned_lead = strip_stage_directions(c)
            if cleaned_lead != c.strip() and not cleaned_lead:
                state = "stream"
                buf.clear()
                return
            if cleaned_lead != c.strip():
                if c[-1].isspace() and cleaned_lead and not cleaned_lead[-1].isspace():
                    cleaned_lead += " "
                c = cleaned_lead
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
            clean_rest = strip_stage_directions(rest)
            if clean_rest:
                state = "stream"
                _emit_clean(clean_rest, flush=True)
        buf.clear()
    elif not expr_sent and res.ok and res.content:
        expr_name, _rest = extract_expression_tag(res.content)
        if expr_name and on_expr is not None:
            on_expr(expr_name)
    if tag_tail:
        _emit_clean("", flush=True)
    return res, state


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


def _emit_expression_event(self, emit: EmitFn, entity_id: str, expr_name: str, *, explicit: bool = False) -> None:
    expr_map = self.life.entities.load_expressions(entity_id)
    key = str(expr_name or "soft_smile").strip().lower()
    canon = _resolve_expr(key)
    spec = expr_map.get(key) or expr_map.get(canon) or expr_map.get("soft_smile") or expr_map.get("neutral") or {"blend": {"neutral": 1.0}, "head_tilt": 0.0}
    payload: dict[str, Any] = {"name": key, "recipe": canon, "blend": spec}
    if explicit:
        payload["explicit"] = True
    emit("expression", payload)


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


def _create_kokoro_pipe_streamer(
    self,
    *,
    voice_cfg: Any,
    ent_id: str,
    effective_msg: str,
    get_turn_expr: Callable[[], str],
    pipe_gen: int,
    pipe_emit_lock: threading.Lock,
    t_lc: float,
    emit: EmitFn,
) -> tuple[Any, Callable[[], bool]]:
    """Construct and register a KokoroSentenceStreamer wired to SSE mouth/audio callbacks."""
    from assistant.voice.providers.kokoro_provider import KokoroSentenceStreamer
    audio_sent = False

    def _pipe_mouth(level: float) -> None:
        with pipe_emit_lock:
            emit("mouth", {"level": round(max(0.0, min(1.0, float(level))), 3)})

    def _pipe_audio_start(meta: dict[str, Any] | None = None) -> None:
        nonlocal audio_sent
        with pipe_emit_lock:
            if audio_sent: return
            audio_sent = True
            self.set_state("SPEAKING")
            m = meta or {}
            cues = list(m.get("cues") or [])
            seg_txt = str(m.get("text") or "")
            seg_expr = str(m.get("expression") or "").strip().lower()
            beats = build_expression_timeline(
                seg_txt, user_text=effective_msg, cues=cues or None, base_expr=seg_expr or get_turn_expr(),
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
                seg_txt, user_text=effective_msg, cues=cues or None, base_expr=seg_expr or get_turn_expr(),
                expr_map=self.life.entities.load_expressions(ent_id),
            )
            payload = {
                "entity_id": ent_id, "duration_ms": int(meta.get("duration_ms") or 0),
                "cues": cues, "visemes": list(meta.get("visemes") or []), "expression_beats": beats, "text": seg_txt, "index": int(meta.get("index") or 1),
            }
            if seg_expr: payload["expression"] = seg_expr
            emit("audio_segment", payload)

    streamer = KokoroSentenceStreamer(
        voice_cfg, expression=get_turn_expr(),
        stop_check=lambda: self.is_playback_cancelled(pipe_gen),
        on_audio_start=_pipe_audio_start, on_segment=_pipe_segment,
        on_amplitude=_pipe_mouth, t0=t_lc,
    )
    self.set_active_streamer(streamer)
    return streamer, (lambda: audio_sent)


def _finalize_kokoro_pipe(
    self,
    *,
    pipe_streamer: Any,
    pipe_emit_lock: threading.Lock,
    audio_sent_fn: Callable[[], bool],
    reply: str,
    active_ent: dict[str, Any],
    ent_id: str,
    voice_cfg: Any,
    skip_tts: bool,
    active_lang: str,
    turn_expr: str,
    effective_msg: str,
    c_router_ms: float,
    c_ttft_ms: float,
    c_llm_ms: float,
    emit: EmitFn,
) -> None:
    """Flush and wait on an active Kokoro streamer, falling back cleanly to Edge TTS if silent."""
    try:
        if not pipe_streamer.has_pending():
            pipe_streamer.feed_sentence(reply)
        pipe_streamer.finish()
        out_p = pipe_streamer.wait()
        if not audio_sent_fn():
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
        if audio_sent_fn():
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
