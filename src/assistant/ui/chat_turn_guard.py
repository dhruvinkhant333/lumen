"""TruthGuard verification/retry, reminder slot preservation, and tool-execution safety wrappers."""

from __future__ import annotations

from typing import Any, Callable

from assistant.actions.action_guard import (
    PendingActionState,
    TRUTH_GUARD_FALLBACK_REPLY,
    TRUTH_GUARD_RETRY_NOTE,
    TruthGuard,
    build_ollama_tool_schemas,
)
from assistant.cli import _VOICE_REPLY_HINT, build_runtime, build_system_prompt, parse_tool_call
from assistant.knowledge.index import should_query_knowledge
from assistant.life.vibe import build_expression_timeline
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient
from assistant.ui.chat_routing import (
    _lang_inline_tag,
    _lang_rule,
    _short_voice_tool_reply,
    strip_trailing_question_if_forbidden,
)
from assistant.ui.expression_policy import _clean_assistant_reply, infer_expression

EmitFn = Callable[[str, dict[str, Any]], None]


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


def _run_truth_guard_retry(
    self,
    *,
    reply: str,
    reg: Any,
    client: OllamaClient,
    memory: MemoryStore,
    msgs: list[dict[str, str]],
    trailing_sys: str,
    ollama_tools: list[dict[str, Any]],
    chat_num_predict: int | None,
    kb_hits: list[str],
    active_ent: dict[str, Any],
    ent_id: str,
    sid: str,
    message: str,
    effective_msg: str,
    active_lang: str,
    voice_cfg: Any,
    skip_tts: bool,
    want_speak: bool,
    use_prep: bool,
    expr_emitted: bool,
    turn_expr: str,
    pipe_streamer: Any,
    pending_actions: PendingActionState,
    c_router_ms: float,
    c_llm_ms: float,
    emit: EmitFn,
) -> tuple[bool, str, str]:
    """Check TruthGuard, retry once with tool schemas if blocked, and fall back safely if still blocked.

    Returns (handled_early, reply, turn_expr).
    """
    verdict = TruthGuard.check(reply, tool_called=False, has_kb_hits=bool(kb_hits))
    if not (verdict.blocked and active_ent["kind"] != "pet"):
        return False, reply, turn_expr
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
        return True, reply, turn_expr
    retry_reply = strip_trailing_question_if_forbidden(_clean_assistant_reply(retry_res.content), message) if retry_res.ok else ""
    if not retry_reply or TruthGuard.check(retry_reply, tool_called=False, has_kb_hits=bool(kb_hits)).blocked:
        reply = TRUTH_GUARD_FALLBACK_REPLY
    else:
        reply = retry_reply
    return False, reply, turn_expr
