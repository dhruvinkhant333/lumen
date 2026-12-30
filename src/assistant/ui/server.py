"""Loopback-only stdlib HTTP + SSE bridge for the local companion desktop UI."""

from __future__ import annotations

import json, os, secrets, subprocess, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from assistant.actions.desktop import ReminderScheduler
from assistant.actions.task_center import TaskCenter
from assistant.config import Config, load_config
from assistant.life.engine import LifeEngine
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient
from assistant.ui import chat_pipeline as _chat
from assistant.ui import data_routes as _data
from assistant.ui import expression_policy as _expr
from assistant.ui import routes as _routes
from assistant.ui import voice_pipeline as _voice
from assistant.ui.intent_router import route_turn_intent

# Re-exported symbols for backward compatibility with tests and scripts.
from assistant.ui.expression_policy import (  # noqa: F401
    _EXPR_BUF_PREFIXES,
    _PARTIAL_INLINE_TAG_RE,
    _clean_assistant_reply,
    _detect_camera_intent,
    _detect_repeat_speak_intent,
    _detect_speak_with_prompt,
    infer_expression,
    parse_turn_directives,
)
from assistant.ui.chat_pipeline import (  # noqa: F401
    _dedup_history_for_prompt,
    _detect_entity_intent,
    _detect_explicit_app_request,
    _detect_explicit_place_request,
    _entity_system_prompt,
    _norm_lang,
    _norm_req_lang,
    _short_voice_tool_reply,
    _stream_buffered_impl,
    _vibe_temperature,
    build_anti_question_note,
    build_anti_repetition_note,
    build_prompt_parts,
    format_local_datetime_note,
    needs_datetime_grounding,
    resolve_reply_language,
)
from assistant.ui.voice_pipeline import (  # noqa: F401
    _LiveSpeaker,
    _cfg_with,
    _entity_voice_cfg,
    resolve_tts_provider,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
EmitFn = Callable[[str, dict[str, Any]], None]


class UIBridge:
    """Thread-safe state, confirmation Event bridge, memories, chat, and voice controller."""

    def __init__(self, cfg: Config, client: OllamaClient | None = None, confirm_timeout_s: float = 60.0) -> None:
        self.cfg, self._client_override, self.confirm_timeout_s = cfg, client, confirm_timeout_s
        self.token, self.lock, self.tl = secrets.token_urlsafe(16), threading.Lock(), threading.local()
        self.state, self.think_mode, self.pending = "IDLE", "auto", None
        self.study_mode: str = "off"
        self.rec_proc: subprocess.Popen[bytes] | None = None
        self.rec_wav: Path | None = None
        self.rec_lang, self.last_voice = "auto", None
        self.typed_voice_mode: bool = False
        self.session_id = self._initial_session_id()
        self.playback_gen = 0
        self.stop_speaking_event = threading.Event()
        self.cancel_event = threading.Event()
        self._active_streamer: Any = None
        self._turn_active = False
        self._grant_lock = threading.Lock()
        self._session_allow: set[str] = set()
        self._always_allow: set[str] = _data._load_always_allow(self)
        self.thinking_fillers: bool = bool(getattr(cfg, "voice_thinking_fillers", False))
        self._recent_filler_ids: list[int] = []
        self.life = LifeEngine(cfg)
        self._scan_lock = threading.Lock()
        self._scan_attempted: set[str] = set()
        self._ensure_scenes_dir()
        self.scheduler = ReminderScheduler(cfg.memory_db_path, title="Aria Reminder")
        self.scheduler.start()
        self.task_center = TaskCenter(cfg.memory_db_path, max_workers=2)

    def begin_turn(self) -> int:
        with self.lock:
            self.playback_gen += 1
            self.cancel_event.clear()
            self.stop_speaking_event.clear()
            self._turn_active = True
            return self.playback_gen

    def end_turn(self) -> None:
        with self.lock:
            self._turn_active = False

    def set_active_streamer(self, streamer: Any) -> None:
        with self.lock:
            self._active_streamer = streamer
            cancelled = self.cancel_event.is_set()
        if cancelled and streamer is not None and hasattr(streamer, "cancel"):
            streamer.cancel()

    def next_playback_gen(self) -> int:
        with self.lock:
            self.playback_gen += 1
            self.stop_speaking_event.clear()
            return self.playback_gen

    def is_playback_cancelled(self, gen: int) -> bool:
        with self.lock:
            return self.cancel_event.is_set() or self.stop_speaking_event.is_set() or self.playback_gen != gen

    def cancel_active_turn(self) -> dict[str, Any]:
        from assistant.voice.audio import stop_active_playback
        with self.lock:
            was_active = bool(
                self._turn_active
                or self._active_streamer is not None
                or self.pending is not None
                or self.state in {"THINKING", "SPEAKING", "LISTENING", "EXECUTING", "WAITING_APPROVAL"}
            )
            self.cancel_event.set()
            self.stop_speaking_event.set()
            self.playback_gen += 1
            streamer = self._active_streamer
            self._active_streamer = None
            self._turn_active = False
            if self.pending is not None:
                self.pending["decision"] = "deny"
                self.pending["approved"] = False
                self.pending["event"].set()
            self.state = "IDLE"
        if streamer is not None and hasattr(streamer, "cancel"):
            streamer.cancel()
        killed = stop_active_playback()
        if (emit := getattr(self.tl, "emit", None)) is not None:
            emit("mouth", {"level": 0.0})
            emit("state", {"state": "IDLE"})
        return {"ok": True, "cancelled": bool(was_active or killed > 0)}

    def interrupt_speaking(self) -> dict[str, Any]:
        from assistant.voice.audio import cancel_playback
        with self.lock:
            self.playback_gen += 1
            self.stop_speaking_event.set()
            streamer = self._active_streamer
            self._active_streamer = None
            self.state = "LISTENING"
        killed = cancel_playback(self.stop_speaking_event, streamer=streamer)
        if (emit := getattr(self.tl, "emit", None)) is not None:
            emit("mouth", {"level": 0.0})
            emit("state", {"state": "LISTENING"})
        return {"ok": True, "state": "LISTENING", "interrupted": killed}

    def prewarm_tts(self) -> bool:
        """Pre-warm Kokoro CPU ONNX session in a daemon thread when auto/kokoro is configured."""
        prov = str(getattr(self.cfg, "voice_provider", "kokoro") or "kokoro").strip().lower()
        if prov not in {"auto", "kokoro"}:
            return False
        from assistant.voice.providers.kokoro_provider import prewarm_async
        return prewarm_async(self.cfg)

    def prewarm_stt(self) -> bool:
        """Pre-warm faster-whisper STT model in a daemon thread so first voice turn has 0ms load latency."""
        if self._client_override is not None:
            return False
        from assistant.voice.stt import prewarm_async
        return prewarm_async(self.cfg.whisper_model)

    def prewarm_ollama(self) -> bool:
        """Pre-warm local Ollama model in a daemon thread so Turn 1 avoids cold-load latency."""
        if self._client_override is not None:
            return False
        cli = OllamaClient(self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx, self.cfg.num_predict, self.cfg.timeout_s, temperature=self.cfg.temperature, keep_alive=self.cfg.ollama_keep_alive)
        return cli.warmup_async()

    def _initial_session_id(self) -> str:
        if self.cfg.memory_db_path.is_file():
            memory = MemoryStore(self.cfg.memory_db_path)
            try:
                if latest := memory.latest_session_id():
                    return latest
            finally:
                memory.close()
        return MemoryStore.new_session_id()

    def _current_session_id(self) -> str:
        with self.lock:
            return self.session_id

    def new_session(self) -> dict[str, Any]:
        sid = MemoryStore.new_session_id()
        with self.lock:
            old_sid = self.session_id
            self.session_id = sid
            self.typed_voice_mode = False
            self.study_mode = "off"
        self._consolidate_async(old_sid)
        return {"ok": True, "session_id": sid}

    def set_state(self, new_state: str) -> None:
        with self.lock: self.state = new_state
        if (emit := getattr(self.tl, "emit", None)) is not None: emit("state", {"state": new_state})

    def confirm(self, preview: str) -> bool | str:
        ev, req_id, tool = threading.Event(), secrets.token_urlsafe(8), str(getattr(self.tl, "tool", "confirm_write"))
        entry: dict[str, Any] = {"id": req_id, "tool": tool, "summary": preview, "preview": preview, "event": ev, "approved": False, "decision": "deny"}
        with self.lock:
            prev_state = self.state
            self.pending = entry
            self.state = "WAITING_APPROVAL"
        if (emit := getattr(self.tl, "emit", None)) is not None:
            emit("state", {"state": "WAITING_APPROVAL"})
            emit("confirm", {"id": req_id, "tool": tool, "summary": preview, "preview": preview})
        ev.wait(timeout=self.confirm_timeout_s)
        with self.lock:
            decision = str(entry.get("decision") or ("once" if entry.get("approved") else "deny"))
            if self.pending is entry: self.pending = None
            if self.state == "WAITING_APPROVAL": self.state = prev_state
        if (emit := getattr(self.tl, "emit", None)) is not None: emit("state", {"state": prev_state})
        return decision

    def resolve_confirm(self, req_id: str, approved_or_decision: bool | str) -> bool:
        from assistant.permissions.registry import normalize_decision
        dec = normalize_decision(approved_or_decision)
        with self.lock:
            if not self.pending or self.pending["id"] != req_id: return False
            self.pending["decision"] = dec
            self.pending["approved"] = dec != "deny"
            self.pending["event"].set()
            return True

    def _exec_tool(self, reg: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.tl.tool = name
        try: return reg.execute(name, args)
        finally: self.tl.tool = "confirm_write"

    # --- Data, world, apps, settings, memory, learning, feedback, fillers, status ---
    def _ensure_scenes_dir(self): return _data._ensure_scenes_dir(self)
    def warm_fillers(self): return _data.warm_fillers(self)
    def list_fillers(self, entity_id: str | None = None, lang: str | None = None): return _data.list_fillers(self, entity_id, lang)
    def delete_filler(self, filler_id: int): return _data.delete_filler(self, filler_id)
    def save_style_feedback(self, body: dict[str, Any]): return _data.save_style_feedback(self, body)
    def list_style_exemplars(self, entity_id: str | None = None, limit: int = 50): return _data.list_style_exemplars(self, entity_id, limit)
    def delete_style_exemplar(self, exemplar_id: int): return _data.delete_style_exemplar(self, exemplar_id)
    @staticmethod
    def _format_style_exemplars(memory: MemoryStore, query_text: str, entity_id: str, lang: str, limit: int = 3): return _data._format_style_exemplars(memory, query_text, entity_id, lang, limit)
    def _on_filler_learned(self, row: dict[str, Any]): return _data._on_filler_learned(self, row)
    def _consolidate_async(self, session_id: str): return _data._consolidate_async(self, session_id)
    def get_learning(self): return _data.get_learning(self)
    def reflect_current_session(self): return _data.reflect_current_session(self)
    def delete_lesson(self, lesson_id: int): return _data.delete_lesson(self, lesson_id)
    def life_snapshot(self): return _data.life_snapshot(self)
    def get_history(self, limit: int = 24): return _data.get_history(self, limit)
    def save_memory(self, category: str, content: str): return _data.save_memory(self, category, content)
    def delete_memory(self, memory_id: int): return _data.delete_memory(self, memory_id)
    @staticmethod
    def _maybe_emit_hint(memory: MemoryStore, user_text: str, emit: EmitFn): return _data._maybe_emit_hint(memory, user_text, emit)
    def kb_count(self): return _data.kb_count(self)
    def list_memories(self): return _data.list_memories(self)
    def list_reminders(self): return _data.list_reminders(self)
    def avatar_file(self): return _data.avatar_file(self)
    def list_scenes(self): return _data.list_scenes(self)
    def scene_file(self, filename: str): return _data.scene_file(self, filename)
    def scene_place_file(self, place: str, filename: str): return _data.scene_place_file(self, place, filename)
    def _maybe_auto_scan_new_places(self, payload: dict[str, Any]): return _data._maybe_auto_scan_new_places(self, payload)
    def _persist_life_override(self, updates: dict[str, Any]): return _data._persist_life_override(self, updates)
    def world_payload(self): return _data.world_payload(self)
    def hide_world_place(self, place: str): return _data.hide_world_place(self, place)
    def restore_world_places(self): return _data.restore_world_places(self)
    def scan_world_place(self, place: str, force: bool = True): return _data.scan_world_place(self, place, force)
    def set_world_place(self, place: str, anchor: str | None = None): return _data.set_world_place(self, place, anchor)
    def set_world_mode(self, place: str, mode: str): return _data.set_world_mode(self, place, mode)
    def set_world_view_3d(self, body: dict[str, Any]): return _data.set_world_view_3d(self, body)
    def interact_world(self, anchor: str): return _data.interact_world(self, anchor)
    def save_world_anchor(self, body: dict[str, Any]): return _data.save_world_anchor(self, body)
    def delete_world_anchor(self, place: str, anchor_id: str): return _data.delete_world_anchor(self, place, anchor_id)
    def list_apps(self): return _data.list_apps(self)
    def _persist_desktop_override(self, updates: dict[str, Any]): return _data._persist_desktop_override(self, updates)
    def set_app_permission(self, app_id: str, permission: str): return _data.set_app_permission(self, app_id, permission)
    def add_custom_app(self, body: dict[str, Any]): return _data.add_custom_app(self, body)
    def get_settings(self): return _data.get_settings(self)
    def update_settings(self, body: dict[str, Any]): return _data.update_settings(self, body)
    def active_entity(self): return _data.active_entity(self)
    def summon_world_entity(self, entity_id: str, mode: str = 'switch'): return _data.summon_world_entity(self, entity_id, mode)
    def dismiss_world_entity(self, entity_id: str): return _data.dismiss_world_entity(self, entity_id)
    def entities_payload(self): return _data.entities_payload(self)
    def status(self): return _data.status(self)
    def run_index(self, path_arg: str = ''): return _data.run_index(self, path_arg)
    def get_system_health(self): return _data.get_system_health(self)
    def unload_model(self, model: str | None = None): return _data.unload_model(self, model)
    def kb_roots_payload(self): return _data.kb_roots_payload(self)
    def update_kb_roots(self, body: dict[str, Any]): return _data.update_kb_roots(self, body)
    def kb_search(self, query: str, limit: int = 6): return _data.kb_search(self, query, limit)
    def get_capabilities(self): return _data.get_capabilities(self)
    def get_audit(self, limit: int = 20): return _data.get_audit(self, limit)
    def _on_grant(self, tool: str, tier: str): return _data._on_permission_grant(self, tool, tier)
    def get_permissions(self): return _data.get_permissions(self)
    def get_custom_tools(self): return _data.get_custom_tools(self)
    def revoke_permission(self, tool: str): return _data.revoke_permission(self, tool)
    def list_jobs(self, limit: int = 20): return _data.list_jobs(self, limit)
    def submit_job(self, kind: str): return _data.submit_job(self, kind)
    def cloud_ready(self): return _data.cloud_ready(self)
    def vision_ask(self, body: dict[str, Any]): return _data.vision_ask(self, body)
    def hybrid_preview(self, body: dict[str, Any]): return _data.hybrid_preview(self, body)
    def build_handoff_pack(self, body: dict[str, Any]): return _data.build_handoff_pack(self, body)

    # --- Chat pipeline ---
    def _kb_hits(self, text: str, reg: Any): return _chat._kb_hits(self, text, reg)
    def _runtime(self, memory: MemoryStore): return _chat._runtime(self, memory)
    def _stream_buffered(self, client: OllamaClient, msgs: list[dict[str, str]], think: bool, emit: EmitFn, on_stream_tok: Callable[[str], None] | None = None, on_expr: Callable[[str], None] | None = None, on_inline_expr: Callable[[str], None] | None = None, defer_emit: bool = False, repeat_penalty: float | None = 1.14, num_predict: int | None = None, temperature: float | None = None, tools: list[dict[str, Any]] | None = None): return _chat._stream_buffered(self, client, msgs, think, emit, on_stream_tok, on_expr, on_inline_expr, defer_emit, repeat_penalty, num_predict, temperature, tools)
    def _emit_expression_event(self, emit: EmitFn, entity_id: str, expr_name: str): return _chat._emit_expression_event(self, emit, entity_id, expr_name)
    def _apply_envelope_meta(self, meta: dict[str, Any], emit: EmitFn, ent_id: str): return _chat._apply_envelope_meta(self, meta, emit, ent_id)
    def _stream_envelope_turn(self, client: OllamaClient, msgs: list[dict[str, str]], think: bool, emit: EmitFn, ent_id: str, *, defer_tokens_if_speak: bool = False, on_stream_tok: Callable[[str], None] | None = None): return _chat._stream_envelope_turn(self, client, msgs, think, emit, ent_id, defer_tokens_if_speak=defer_tokens_if_speak, on_stream_tok=on_stream_tok)
    def _run_tool_and_reply(self, reg: Any, client: OllamaClient, call: tuple[str, dict[str, Any]], user_text: str, active_lang: str, emit: EmitFn, *, voice: bool = False): return _chat._run_tool_and_reply(self, reg, client, call, user_text, active_lang, emit, voice=voice)
    def run_chat(self, message: str, think_mode: str, emit: EmitFn, lang: str = "en", speak: bool = False, *, route_mode: str = "local", approved_preview: bool = False, study_mode: str | None = None) -> None:
        return _chat.run_chat(self, message, think_mode, emit, lang=lang, speak=speak, route_fn=route_turn_intent, route_mode=route_mode, approved_preview=approved_preview, study_mode=study_mode)

    # --- Voice pipeline ---
    def _speak_reply_sse(self, reply: str, active_ent: dict[str, Any], voice_cfg: Config, skip_tts: bool, active_lang: str, emit: EmitFn, *, use_prep: bool = False, expression: str | None = None, user_text: str = '', emit_token_before_audio: bool = False, defer_token_to_audio_start: bool = False, router_ms: float = 0.0, llm_ms: float = 0.0): return _voice._speak_reply_sse(self, reply, active_ent, voice_cfg, skip_tts, active_lang, emit, use_prep=use_prep, expression=expression, user_text=user_text, emit_token_before_audio=emit_token_before_audio, defer_token_to_audio_start=defer_token_to_audio_start, router_ms=router_ms, llm_ms=llm_ms)
    def voice_start(self, lang: str = 'en'): return _voice.voice_start(self, lang)
    def take_recording(self): return _voice.take_recording(self)
    def _prep_sentence(self, sentence: str): return _voice._prep_sentence(self, sentence)
    def _speak_sentences(self, reply: str, use_prep: bool, lang: str = 'en', voice_cfg: Config | None = None, on_audio_start: Callable[..., None] | None = None, on_mouth: Callable[[float], None] | None = None, pre_wait: Callable[[], None] | None = None): return _voice._speak_sentences(self, reply, use_prep, lang, voice_cfg, on_audio_start, on_mouth, pre_wait)
    def _build_stt_vocab_prompt(self, active_lang: str = 'en'): return _voice._build_stt_vocab_prompt(self, active_lang)
    def stream_voice_stop(self, proc: subprocess.Popen[bytes], wav_path: Path, lang: str, emit: EmitFn) -> None:
        return _voice.stream_voice_stop(self, proc, wav_path, lang, emit, route_fn=route_turn_intent)

class CompanionHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    def __init__(self, addr: tuple[str, int], bridge: UIBridge) -> None: self.bridge = bridge; super().__init__(addr, _Handler)
    def server_close(self) -> None:
        self.bridge.task_center.shutdown(wait=False)
        self.bridge.scheduler.stop()
        try:
            from assistant.voice.providers.edge_provider import close_edge_loop
            close_edge_loop()
        except Exception:
            pass
        super().server_close()

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _fmt: str, *_args: Any) -> None: pass
    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(body))); self.end_headers()
        if not getattr(self, "_is_head", False): self.wfile.write(body)
    def _json(self, code: int, data: dict[str, Any]) -> None: self._send(code, "application/json", json.dumps(data).encode("utf-8"))
    def _tok_ok(self) -> bool: got = self.headers.get("X-Companion-Token") or ""; return bool(got) and secrets.compare_digest(got, self.server.bridge.token)  # type: ignore[attr-defined]
    def _sse_headers(self) -> Callable[[str, dict[str, Any]], None]:
        self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8"); self.send_header("Cache-Control", "no-cache"); self.send_header("X-Accel-Buffering", "no"); self.end_headers()
        def _emit(event: str, data: dict[str, Any]) -> None:
            try: self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")); self.wfile.flush()
            except OSError: pass
        return _emit
    def do_HEAD(self) -> None:
        self._is_head = True
        try: self.do_GET()
        finally: self._is_head = False
    def do_GET(self) -> None:
        _routes.dispatch_get(self, urlparse(self.path), self.server.bridge, static_dir=STATIC_DIR)  # type: ignore[attr-defined]
    def do_POST(self) -> None:
        if not self._tok_ok(): self._json(403, {"error": "Invalid X-Companion-Token."}); return
        parsed, bridge = urlparse(self.path), self.server.bridge  # type: ignore[attr-defined]
        if parsed.path == "/api/entities/upload-asset": _routes.dispatch_upload_asset(self, parsed, bridge); return
        n = int(self.headers.get("Content-Length") or "0")
        try: body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        except (ValueError, UnicodeDecodeError): self._json(400, {"error": "Invalid JSON."}); return
        _routes.dispatch_post(self, parsed.path, body, bridge, _norm_req_lang, _chat.STUDY_MODES)
    def do_DELETE(self) -> None:
        if not self._tok_ok(): self._json(403, {"error": "Invalid X-Companion-Token."}); return
        _routes.dispatch_delete(self, urlparse(self.path), self.server.bridge)  # type: ignore[attr-defined]

def create_server(cfg: Config | None = None, host: str = "127.0.0.1", port: int | None = None, client: OllamaClient | None = None) -> CompanionHTTPServer:
    """Create loopback-only CompanionHTTPServer (default 127.0.0.1:8765)."""
    if host != "127.0.0.1": raise ValueError("UI server must bind strictly to 127.0.0.1.")
    resolved = int(os.environ.get("COMPANION_UI_PORT", "8765")) if port is None else port
    return CompanionHTTPServer((host, resolved), UIBridge(cfg if cfg is not None else load_config(), client=client))
