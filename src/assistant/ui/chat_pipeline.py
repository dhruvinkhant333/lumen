"""Chat turn coordinator and compatibility re-exports for routing, guards, and streaming."""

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
from assistant.ui.body_director import get_body_director
from assistant.ui.chat_routing import (
    HISTORY_FETCH_LIMIT,
    NO_STAGE_DIRECTION_RULE,
    STUDY_MODES,
    _ANCHOR_ALIASES,
    _ANTI_QUESTION_DIRECTIVE,
    _APP_ALIASES,
    _CLARIFY_EXEMPT_RE,
    _DATE_TIME_QUERY_RE,
    _EXPLICIT_OPEN_EN_RE,
    _FILLER_LEAD_RE,
    _GREETING_EXEMPT_RE,
    _HIST_SENT_SPLIT_RE,
    _LANG_INLINE_TAGS,
    _LANG_RULES,
    _PLACE_GO_EN_RE,
    _SENT_BOUNDARY_Q_RE,
    _STOP_QUESTIONS_RE,
    _STUDY_MODE_NOTES,
    _dedup_history_for_prompt,
    _detect_entity_intent,
    _detect_explicit_app_request,
    _detect_explicit_place_request,
    _entity_system_prompt,
    _lang_inline_tag,
    _lang_rule,
    _match_anchor,
    _norm_hist_key,
    _norm_lang,
    _norm_req_lang,
    _short_voice_tool_reply,
    _vibe_temperature,
    _word_overlap,
    assemble_chat_messages,
    build_anti_question_note,
    build_anti_repetition_note,
    build_prompt_parts,
    build_study_mode_note,
    format_local_datetime_note,
    guard_explicit_gesture_refusal,
    needs_datetime_grounding,
    normalize_study_mode,
    resolve_reply_language,
    strip_stage_directions,
    strip_trailing_filler_question,
    strip_trailing_question_if_forbidden,
)
from assistant.ui.chat_streaming import (
    _TurnCancelled,
    _apply_envelope_meta,
    _create_kokoro_pipe_streamer,
    _emit_expression_event,
    _finalize_kokoro_pipe,
    _run_cloud_approved_chat,
    _stream_buffered,
    _stream_buffered_impl,
    _stream_envelope_turn,
)
from assistant.ui.chat_turn_guard import (
    _extract_native_tool_call,
    _get_pending_actions,
    _kb_hits,
    _run_tool_and_reply,
    _run_truth_guard_retry,
    _runtime,
)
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
    parse_turn_directives,
    resolve_gesture,
    strip_unregistered_bracket_tags,
)
from assistant.ui.intent_router import detect_typed_voice_mode, is_speech_negated, route_turn_intent
from assistant.ui.voice_pipeline import _cfg_with, _entity_voice_cfg, resolve_tts_provider

EmitFn = Callable[[str, dict[str, Any]], None]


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
        full_history = [
            {"role": m["role"], "content": m["content"]}
            for m in memory.recent_chat_messages(session_id=sid, limit=HISTORY_FETCH_LIMIT)
        ]
        history = full_history[-12:]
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
        body_dir = get_body_director(self)
        unrigged_note = ""
        if resolved_gesture:
            # Matching enabled .vrma clip exists on disk — trigger it directly and lift any refusal.
            exp_dec = body_dir.select(
                entity_id=ent_id, user_text=effective_msg, expression=(req_expr or vibe["expression_hint"]),
                entities=self.life.entities, explicit_gesture=resolved_gesture,
                installed_clips=installed_clips,
            )
            emit("gesture", {"entity_id": ent_id, "gesture": resolved_gesture, "explicit": True, "reason": exp_dec.reason})
            label = resolved_gesture.replace("_", " ")
            unrigged_note = (
                f' You just performed "{label}" playfully right in front of the user — react happily in first person (1 short sentence). '
                "NEVER say you can't physically do it, don't have a body, or can't perform it; "
                "never mention '3D body', 'avatar', or 'on screen', and never add bracketed [stage directions]."
            )
        elif is_unrigged:
            clip_label = (gesture_stem or "that gesture").replace("_", " ")
            unrigged_note = (
                f' Do NOT pretend to do this arm/hand action; the "{clip_label}" gesture clip is NOT loaded on disk yet. '
                "Warmly decline in 1 short sentence — do NOT claim or pretend you are waving, clapping, or doing it."
            )
        short_words = len(str(effective_msg or message or "").strip().split())
        if (resolved_gesture or req_expr) and 0 < short_words <= 3:
            unrigged_note += " Reply in 1 playful short sentence ending with a period (no tacked-on question)."
        turn_rule = _lang_rule(active_lang) + f" {NO_STAGE_DIRECTION_RULE}" + (f" {anti_q}" if anti_q else "") + (f" {study_note}" if study_note else "") + req_expr_note + unrigged_note
        if slot_note:
            turn_rule = f"{turn_rule} {slot_note}"
        dyn_tail = dynamic_sys.strip()
        trailing_sys = f"{dyn_tail}\n\n{turn_rule}" if dyn_tail else turn_rule
        attach_tools = active_ent["kind"] != "pet" and should_attach_tools(effective_msg, pending_active=pending_slot is not None)
        ollama_tools = build_ollama_tool_schemas(reg) if attach_tools else []
        msgs = assemble_chat_messages(
            static_sys, full_history, trailing_sys,
            f"{kb_blk}{effective_msg}{_lang_inline_tag(active_lang)}",
        )
        expr_emitted = False
        turn_expr = req_expr or vibe["expression_hint"]
        if is_showcase:
            expr_emitted = True
            emit("expression_showcase", {"expressions": list(_SHOWCASE_EXPRS), "step_ms": 1400})
        elif req_expr:
            expr_emitted = True
            _emit_expression_event(self, emit, ent_id, req_expr, explicit=True)
        def _on_expr(name: str) -> None:
            nonlocal expr_emitted, turn_expr
            if req_expr or is_showcase:
                return
            expr_emitted = True
            turn_expr = str(name or turn_expr).strip().lower()
            self._emit_expression_event(emit, ent_id, turn_expr)
        eff_prov_c = resolve_tts_provider(voice_cfg, active_lang)
        use_kokoro_pipe = want_speak and (not skip_tts) and (not attach_tools) and eff_prov_c == "kokoro"
        pipe_streamer = None
        pipe_audio_sent_fn: Callable[[], bool] = lambda: False
        pipe_emit_lock = threading.Lock()
        pipe_gen = self.next_playback_gen() if use_kokoro_pipe else 0
        c_ttft_ms = -1.0
        t_lc = time.monotonic()
        if use_kokoro_pipe:
            pipe_streamer, pipe_audio_sent_fn = _create_kokoro_pipe_streamer(
                self,
                voice_cfg=voice_cfg, ent_id=ent_id, effective_msg=effective_msg,
                get_turn_expr=lambda: turn_expr, pipe_gen=pipe_gen,
                pipe_emit_lock=pipe_emit_lock, t_lc=t_lc, emit=emit,
            )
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
            raw_clean = strip_stage_directions(_clean_assistant_reply(res.content))
            reply = strip_trailing_filler_question(
                strip_trailing_question_if_forbidden(raw_clean, message),
                message,
                pending_confirm=(pending_slot is not None),
            )
            reply = guard_explicit_gesture_refusal(reply, resolved_gesture)
            handled_early, reply, turn_expr = _run_truth_guard_retry(
                self,
                reply=reply, reg=reg, client=client, memory=memory,
                msgs=msgs, trailing_sys=trailing_sys, ollama_tools=ollama_tools,
                chat_num_predict=chat_num_predict, kb_hits=kb_hits,
                active_ent=active_ent, ent_id=ent_id, sid=sid,
                message=message, effective_msg=effective_msg, active_lang=active_lang,
                voice_cfg=voice_cfg, skip_tts=skip_tts, want_speak=want_speak,
                use_prep=use_prep, expr_emitted=expr_emitted, turn_expr=turn_expr,
                pipe_streamer=pipe_streamer, pending_actions=pending_actions,
                c_router_ms=c_router_ms, c_llm_ms=c_llm_ms, emit=emit,
            )
            if handled_early:
                return
            if (resolved_gesture or req_expr) and 0 < short_words <= 3 and "?" in reply:
                _parts = [s.strip() for s in re.split(r"(?<=[.!])\s+", reply.strip()) if s.strip()]
                if len(_parts) >= 2 and _parts[-1].endswith("?") and not _parts[0].endswith("?"):
                    reply = " ".join(s for s in _parts if not s.endswith("?")).strip() or reply
            if not expr_emitted:
                inferred = infer_expression(reply, message)
                turn_expr = inferred if inferred != "soft_smile" else vibe["expression_hint"]
            if not resolved_gesture and not is_unrigged and active_ent["kind"] != "pet":
                decision = body_dir.select(
                    entity_id=ent_id, user_text=effective_msg, reply_text=reply,
                    expression=turn_expr, entities=self.life.entities,
                    explicit_gesture="",
                )
                turn_expr = decision.expression
                if decision.gesture:
                    emit("gesture", {
                        "entity_id": ent_id,
                        "gesture": decision.gesture,
                        "explicit": False,
                        "reason": decision.reason,
                    })
            if not expr_emitted:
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
                    _finalize_kokoro_pipe(
                        self,
                        pipe_streamer=pipe_streamer, pipe_emit_lock=pipe_emit_lock,
                        audio_sent_fn=pipe_audio_sent_fn, reply=reply,
                        active_ent=active_ent, ent_id=ent_id,
                        voice_cfg=voice_cfg, skip_tts=skip_tts, active_lang=active_lang,
                        turn_expr=turn_expr, effective_msg=effective_msg,
                        c_router_ms=c_router_ms, c_ttft_ms=c_ttft_ms, c_llm_ms=c_llm_ms,
                        emit=emit,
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
