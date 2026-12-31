"""Data, world, apps, settings, memory, learning, feedback, filler, and status helpers."""

from __future__ import annotations

import copy, importlib.util, json, os, re, shutil, sqlite3, subprocess, sys, threading, time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from assistant.config import Config
from assistant.knowledge.index import should_query_knowledge
from assistant.life.engine import LifeEngine, resolve_anchor_alias
from assistant.memory.hints import detect_memory_candidate
from assistant.memory.learning import build_learning_context, consolidate_session
from assistant.memory.store import MemoryStore
from assistant.models.ollama_client import OllamaClient

_AVATAR_EXTS = (".png", ".jpg", ".webp")
_SCENE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
EmitFn = Callable[[str, dict[str, Any]], None]


def _cfg_with(cfg: Config, **overrides: Any) -> Config:
    clone = copy.copy(cfg)
    for key, val in overrides.items():
        object.__setattr__(clone, key, val)
    return clone


def _resolve_tts_provider(cfg: Config, active_lang: str = "en", *, kokoro_ok: bool | None = None) -> str:
    from assistant.ui.voice_pipeline import resolve_tts_provider
    return resolve_tts_provider(cfg, active_lang, kokoro_ok=kokoro_ok)


def _entity_voice_cfg(cfg: Config, entity: dict[str, Any]) -> tuple[Config, bool]:
    from assistant.ui.voice_pipeline import _entity_voice_cfg as _evc
    return _evc(cfg, entity)


def _resolve_reply_language(user_text: str, requested_lang: str = "en", detected_stt_lang: str | None = None) -> str:
    return "en"


def _ensure_scenes_dir(self) -> None:
    scenes_dir = self.cfg.data_dir / "scenes"
    try:
        scenes_dir.mkdir(parents=True, exist_ok=True)
        if not any(scenes_dir.iterdir()):
            (scenes_dir / "README.txt").write_text(
                "Drop custom local images here (no external URLs needed):\n"
                "- Multi-world folders (recommended):\n"
                "    data/scenes/home/bg.jpg      (optional fg.png rendered in front of Aria)\n"
                "    data/scenes/garden/bg.jpg    (optional fg.png, optional scene.json)\n"
                "    data/scenes/beach/bg.jpg     (optional fg.png, optional scene.json)\n"
                "    data/scenes/lab/bg.jpg       (optional fg.png, optional scene.json)\n"
                "    data/scenes/<custom>/bg.jpg  (auto-discovered custom place!)\n"
                "- Legacy flat files (still supported for Home):\n"
                "    room.jpg / room.png / room.webp, or time-slot/scene_id images\n"
                "- Optional companion sprite (per-place folder or root scenes/):\n"
                "    aria.png / aria.webp, or aria_<posture>.png / aria_<state>.png\n",
                encoding="utf-8",
            )
    except OSError:
        pass

def warm_fillers(self) -> None:
    """Warm pre-cached filler PCM files quietly in the background (edge provider only)."""
    if not self.thinking_fillers:
        return
    ent = self.active_entity()
    vc, skip_tts = _entity_voice_cfg(self.cfg, ent)
    if skip_tts or (vc.voice_provider or "").strip().lower() != "edge":
        return
    from assistant.voice.fillers import warm_filler_cache_async
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        rows = memory.list_fillers(entity_id=ent["id"], status="active", limit=100)
    finally:
        memory.close()
    warm_filler_cache_async(rows, vc.voice_model, rate=vc.voice_rate, cache_dir=self.cfg.data_dir / "voice_cache" / "fillers")

def list_fillers(self, entity_id: str | None = None, lang: str | None = None) -> list[dict[str, Any]]:
    if not self.cfg.memory_db_path.is_file():
        return []
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        return memory.list_fillers(entity_id=entity_id, lang=lang, status="active", limit=100)
    finally:
        memory.close()

def delete_filler(self, filler_id: int) -> dict[str, Any]:
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        reg, _cli = self._runtime(memory)
        self.set_state("EXECUTING")
        return self._exec_tool(reg, "delete_filler", {"id": filler_id})
    finally:
        memory.close()
        self.set_state("IDLE")

def save_style_feedback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    action = str(body.get("action") or "upvote").strip().lower()
    if action not in {"upvote", "downvote", "edit"}:
        return 400, {"ok": False, "error": "action must be 'upvote', 'downvote', or 'edit'."}
    user_text = str(body.get("user_text") or "").strip()
    original_reply = str(body.get("assistant_reply") or "").strip()
    edited_reply = str(body.get("edited_reply") or "").strip()
    if action == "edit":
        if not edited_reply:
            return 400, {"ok": False, "error": "edited_reply is required for edit action."}
        final_reply = edited_reply
        rejected_reply = original_reply if original_reply != edited_reply else ""
    elif action == "downvote":
        final_reply = original_reply
        rejected_reply = original_reply
    else:
        final_reply = original_reply
        rejected_reply = ""
    if not user_text or not final_reply:
        return 400, {"ok": False, "error": "user_text and reply are required."}
    ent_id = str(body.get("entity_id") or self.active_entity()["id"]).strip().lower() or "aria"
    raw_lang = str(body.get("lang") or "").strip().lower()
    lang = "en"
    vibe = str(body.get("vibe") or "").strip().lower()
    category = str(body.get("category") or "").strip().lower() or None
    split = str(body.get("split") or "train").strip().lower()
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        row = memory.add_style_exemplar(
            ent_id,
            user_text,
            final_reply,
            lang=lang,
            vibe=vibe,
            source=action,
            rejected_reply=rejected_reply,
            rating=action,
            category=category,
            split=split,
        )
        return 200, {"ok": True, "exemplar": row}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}
    finally:
        memory.close()

def list_style_exemplars(self, entity_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    if not self.cfg.memory_db_path.is_file():
        return []
    eid = (entity_id or self.active_entity()["id"]).strip().lower() or "aria"
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        return memory.list_style_exemplars(entity_id=eid, limit=limit)
    finally:
        memory.close()

def delete_style_exemplar(self, exemplar_id: int) -> dict[str, Any]:
    if not self.cfg.memory_db_path.is_file():
        return {"ok": False, "deleted": False}
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        ok = memory.delete_style_exemplar(exemplar_id)
        return {"ok": ok, "deleted": ok, "id": exemplar_id}
    finally:
        memory.close()

def _format_style_exemplars(memory: MemoryStore, query_text: str, entity_id: str, lang: str, limit: int = 3) -> str:
    try:
        rows = memory.search_style_exemplars(query_text, entity_id=entity_id, lang=lang, limit=limit)
    except Exception:
        return ""
    if not rows:
        return ""
    lines = ["\n\nStyle examples (Match this natural tone and cadence — never copy replies word-for-word.):"]
    for r in rows[:limit]:
        u = " ".join(str(r.get("user_text") or "").split())[:180]
        a = " ".join(str(r.get("assistant_reply") or "").split())[:260]
        if u and a:
            lines.append(f"User: {u}\nAria: {a}")
    return "\n".join(lines) if len(lines) > 1 else ""

def _on_filler_learned(self, row: dict[str, Any]) -> None:
    ent = self.active_entity()
    vc, skip_tts = _entity_voice_cfg(self.cfg, ent)
    if skip_tts or (vc.voice_provider or "").strip().lower() != "edge":
        return
    from assistant.voice.fillers import warm_filler_cache_async
    warm_filler_cache_async([row], vc.voice_model, rate=vc.voice_rate, cache_dir=self.cfg.data_dir / "voice_cache" / "fillers")

def _consolidate_async(self, session_id: str) -> None:
    if not session_id:
        return
    db_path = self.cfg.memory_db_path
    ent = self.active_entity()
    def _worker() -> None:
        if not db_path.is_file():
            return
        mem = MemoryStore(db_path)
        try:
            cli = self._client_override or OllamaClient(
                self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx,
                self.cfg.num_predict, self.cfg.timeout_s, temperature=0.0,
                keep_alive=self.cfg.ollama_keep_alive,
            )
            consolidate_session(mem, cli, session_id, entity_id=ent["id"], entity_kind=ent["kind"], on_filler_learned=self._on_filler_learned)
        except Exception as exc:
            print(f"[learning] consolidation skipped: {exc}", file=sys.stderr, flush=True)
        finally:
            mem.close()
    threading.Thread(target=_worker, name="session-reflect", daemon=True).start()

def get_learning(self) -> dict[str, Any]:
    if not self.cfg.memory_db_path.is_file():
        return {"episodes": [], "lessons": []}
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        return {
            "episodes": memory.recent_episodes(limit=10),
            "lessons": memory.list_lessons(status="active", limit=30),
        }
    finally:
        memory.close()

def reflect_current_session(self) -> dict[str, Any]:
    sid = self._current_session_id()
    if not self.cfg.memory_db_path.is_file():
        return {"status": "skipped", "reason": "no_history"}
    ent = self.active_entity()
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        cli = self._client_override or OllamaClient(
            self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx,
            self.cfg.num_predict, self.cfg.timeout_s, temperature=0.0,
            keep_alive=self.cfg.ollama_keep_alive,
        )
        return consolidate_session(memory, cli, sid, entity_id=ent["id"], entity_kind=ent["kind"], on_filler_learned=self._on_filler_learned)
    finally:
        memory.close()

def delete_lesson(self, lesson_id: int) -> dict[str, Any]:
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        reg, _cli = self._runtime(memory)
        self.set_state("EXECUTING")
        return self._exec_tool(reg, "delete_lesson", {"id": lesson_id})
    finally:
        memory.close()
        self.set_state("IDLE")

def life_snapshot(self) -> dict[str, Any]:
    with self.lock:
        st = self.state
    return self.life.snapshot(st.lower())

def get_history(self, limit: int = 24) -> dict[str, Any]:
    sid = self._current_session_id()
    if not self.cfg.memory_db_path.is_file():
        return {"session_id": sid, "messages": []}
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        return {"session_id": sid, "messages": memory.recent_chat_messages(session_id=sid, limit=limit)}
    finally:
        memory.close()

def save_memory(self, category: str, content: str) -> dict[str, Any]:
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        reg, _cli = self._runtime(memory)
        self.set_state("EXECUTING")
        return self._exec_tool(reg, "save_memory", {"category": category, "content": content})
    finally:
        memory.close()
        self.set_state("IDLE")

def delete_memory(self, memory_id: int) -> dict[str, Any]:
    memory = MemoryStore(self.cfg.memory_db_path)
    try:
        reg, _cli = self._runtime(memory)
        self.set_state("EXECUTING")
        return self._exec_tool(reg, "delete_memory", {"id": memory_id})
    finally:
        memory.close()
        self.set_state("IDLE")

def _maybe_emit_hint(memory: MemoryStore, user_text: str, emit: EmitFn) -> None:
    cand = detect_memory_candidate(user_text)
    if cand is not None and not memory.has_memory_verbatim(cand[1]):
        emit("memory_hint", {"category": cand[0], "content": cand[1]})


def maybe_emit_escalation_hint(
    cfg: Config,
    message: str,
    emit: EmitFn,
    *,
    kb_hits: int = 0,
    attached_files: int = 0,
    history_len: int = 0,
) -> Any:
    """Emit advisory escalation_hint SSE event on Local turns when opted in."""
    if not bool(getattr(cfg, "routing_suggest_cloud", False)):
        return None
    from assistant.models.complexity_router import score_turn_complexity
    decision = score_turn_complexity(
        message,
        kb_hits=kb_hits,
        attached_files=attached_files,
        history_len=history_len,
        threshold=getattr(cfg, "routing_complexity_threshold", 0.65),
    )
    if decision.tier == "cloud_suggested":
        emit("escalation_hint", {
            "tier": decision.tier,
            "score": decision.score,
            "threshold": decision.threshold,
            "reasons": list(decision.reasons),
            "prompt": message,
            "latency_ms": decision.latency_ms,
        })
    return decision

def kb_count(self) -> int:
    if not self.cfg.knowledge_db_path.is_file(): return 0
    try:
        with closing(sqlite3.connect(f"file:{self.cfg.knowledge_db_path}?mode=ro", uri=True)) as conn:
            return int((conn.execute("SELECT COUNT(*) FROM entries").fetchone() or (0,))[0])
    except sqlite3.Error: return 0

def list_memories(self) -> list[dict[str, Any]]:
    if not self.cfg.memory_db_path.is_file(): return []
    memory = MemoryStore(self.cfg.memory_db_path)
    try: return [{"id": m["id"], "category": m["category"], "content": m["content"]} for m in memory.list_memories()]
    finally: memory.close()

def list_reminders(self) -> list[dict[str, Any]]:
    if not self.cfg.memory_db_path.is_file(): return []
    memory = MemoryStore(self.cfg.memory_db_path)
    try: return memory.list_reminders(include_done=False)
    finally: memory.close()

def avatar_file(self) -> Path | None:
    base = self.cfg.data_dir.resolve()
    for ext in _AVATAR_EXTS:
        cand = (self.cfg.data_dir / f"avatar{ext}").resolve()
        if cand.is_relative_to(base) and cand.is_file(): return cand
    return None

def list_scenes(self) -> list[str]:
    scenes_dir = self.cfg.data_dir / "scenes"
    if not scenes_dir.is_dir():
        return []
    return sorted(
        p.name for p in scenes_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _SCENE_EXTS
    )

def scene_file(self, filename: str) -> tuple[int, Path | None]:
    raw = str(filename or "")
    if not raw or raw.startswith(".") or "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
        return 400, None
    if Path(raw).suffix.lower() not in _SCENE_EXTS:
        return 400, None
    scenes_dir = (self.cfg.data_dir / "scenes").resolve()
    target = (scenes_dir / raw).resolve()
    if not target.is_relative_to(scenes_dir):
        return 400, None
    if not target.is_file():
        return 404, None
    return 200, target

def scene_place_file(self, place: str, filename: str) -> tuple[int, Path | None]:
    for seg in (place, filename):
        raw = str(seg or "")
        if not raw or raw.startswith(".") or "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
            return 400, None
    if Path(filename).suffix.lower() not in _SCENE_EXTS:
        return 400, None
    scenes_dir = (self.cfg.data_dir / "scenes").resolve()
    target = (scenes_dir / place / filename).resolve()
    if not target.is_relative_to(scenes_dir):
        return 400, None
    if not target.is_file():
        return 404, None
    return 200, target

def _maybe_auto_scan_new_places(self, payload: dict[str, Any]) -> None:
    from assistant.life.vision import scan_scene_image
    for p in payload.get("places") or []:
        if not p.get("custom") or p.get("has_scene_json"):
            continue
        pid = str(p.get("id") or "")
        if not pid:
            continue
        with self._scan_lock:
            if pid in self._scan_attempted:
                continue
            self._scan_attempted.add(pid)
        bg = self.life.place_bg_file(pid)
        if bg is None:
            continue
        def _scan_worker(img_path: Path = bg, place_key: str = pid) -> None:
            cli = self._client_override or OllamaClient(
                self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx,
                self.cfg.num_predict, self.cfg.timeout_s, temperature=0.0,
                keep_alive=self.cfg.ollama_keep_alive,
            )
            try:
                scan_scene_image(img_path, place_key, cli, force=False)
            except Exception as exc:
                print(f"[vision] auto-scan skipped for {place_key}: {exc}", file=sys.stderr, flush=True)
        threading.Thread(target=_scan_worker, name=f"scan-{pid}", daemon=True).start()

def _persist_life_override(self, updates: dict[str, Any]) -> None:
    override_path = self.cfg.data_dir / "companion.json"
    existing: dict[str, Any] = {}
    if override_path.is_file():
        try:
            loaded = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict): existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.setdefault("life", {}).update(updates)
    try:
        override_path.parent.mkdir(parents=True, exist_ok=True)
        override_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass

def world_payload(self) -> dict[str, Any]:
    with self.lock: st = self.state.lower()
    payload = self.life.world_payload(interaction_state=st)
    payload["stage_mode"] = self.cfg.ui_stage_mode
    self._maybe_auto_scan_new_places(payload)
    return payload

def hide_world_place(self, place: str) -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.hide_place(place)
        self._persist_life_override({"hidden_places": payload["hidden_places"]})
        self.cfg = _cfg_with(self.cfg, life_hidden_places=tuple(payload["hidden_places"]))
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def restore_world_places(self) -> tuple[int, dict[str, Any]]:
    payload = self.life.restore_builtin_places()
    self._persist_life_override({"hidden_places": [], "folders_only": False})
    self.cfg = _cfg_with(self.cfg, life_hidden_places=(), life_folders_only=False)
    return 200, {"ok": True, **payload}

def scan_world_place(self, place: str, force: bool = True) -> tuple[int, dict[str, Any]]:
    from assistant.life.vision import scan_scene_image
    raw_p = str(place or "").strip() or str(self.life.snapshot().get("place_id") or "home")
    try:
        bg = self.life.place_bg_file(raw_p)
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}
    if bg is None:
        return 404, {"ok": False, "error": f"No background image found for '{raw_p}'."}
    cli = self._client_override or OllamaClient(
        self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx,
        self.cfg.num_predict, self.cfg.timeout_s, temperature=0.0,
        keep_alive=self.cfg.ollama_keep_alive,
    )
    scan_res = scan_scene_image(bg, raw_p.lower(), cli, force=bool(force))
    return 200, {"ok": scan_res.get("status") == "ok", "scan": scan_res, **self.world_payload()}

def set_world_place(self, place: str, anchor: str | None = None) -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.set_place(place, anchor)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def set_world_mode(self, place: str, mode: str) -> tuple[int, dict[str, Any]]:
    target = str(place or "").strip() or str(self.life.snapshot().get("place_id") or "home")
    try:
        payload = self.life.set_render_mode(target, mode)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def set_world_view_3d(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    target = str(body.get("place") or "").strip() or str(self.life.snapshot().get("place_id") or "home")
    reset = bool(body.get("reset", False))
    try:
        payload = self.life.set_view_3d(target, None if reset else body, reset=reset)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def interact_world(self, anchor: str) -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.interact(anchor)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def save_world_anchor(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    place = str(body.get("place") or "").strip() or str(self.life.snapshot().get("place_id") or "home")
    try:
        payload = self.life.save_custom_anchor(
            place_id=place,
            label=str(body.get("label") or ""),
            x=body.get("x"),  # type: ignore[arg-type]
            y=body.get("y"),  # type: ignore[arg-type]
            activity=str(body.get("activity") or ""),
            posture=str(body.get("posture") or "seated_relaxed"),
            pos_3d=body.get("pos") if isinstance(body.get("pos"), list) else None,
            yaw=float(body.get("yaw", 0.0) or 0.0),
        )
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def delete_world_anchor(self, place: str, anchor_id: str) -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.delete_custom_anchor(place, anchor_id)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def list_apps(self) -> list[dict[str, Any]]:
    perms = self.cfg.desktop_app_permissions or {}
    default_mode = "ask" if self.cfg.desktop_confirm_open_app else "auto"
    out: list[dict[str, Any]] = []
    for app_id in sorted(self.cfg.desktop_apps):
        cands = list(self.cfg.desktop_apps[app_id])
        resolved = next((r for c in cands if (r := shutil.which(c))), None)
        out.append({
            "id": app_id,
            "label": app_id.replace("_", " ").replace("-", " ").title(),
            "candidates": cands,
            "resolved_binary": resolved,
            "installed": bool(resolved),
            "permission": perms.get(app_id, default_mode),
        })
    return out

def _persist_desktop_override(self, updates: dict[str, Any]) -> None:
    override_path = self.cfg.data_dir / "companion.json"
    existing: dict[str, Any] = {}
    if override_path.is_file():
        try:
            loaded = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict): existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    desk = existing.setdefault("desktop", {})
    for k, v in updates.items():
        if isinstance(v, dict):
            desk.setdefault(k, {}).update(v)
        else:
            desk[k] = v
    override_path.parent.mkdir(parents=True, exist_ok=True)
    override_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

def set_app_permission(self, app_id: str, permission: str) -> tuple[int, dict[str, Any]]:
    aid = str(app_id or "").strip().lower()
    perm = str(permission or "").strip().lower()
    if not aid or aid not in self.cfg.desktop_apps:
        return 400, {"ok": False, "error": f"Unknown app '{app_id}'."}
    if perm not in {"auto", "ask", "off"}:
        return 400, {"ok": False, "error": "Permission must be auto, ask, or off."}
    new_perms = dict(self.cfg.desktop_app_permissions or {})
    new_perms[aid] = perm
    try:
        self._persist_desktop_override({"app_permissions": {aid: perm}})
    except OSError as exc:
        return 500, {"ok": False, "error": f"Could not save app permission: {exc}"}
    self.cfg = _cfg_with(self.cfg, desktop_app_permissions=new_perms)
    return 200, {"ok": True, "apps": self.list_apps()}

def add_custom_app(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    aid = str(body.get("app") or "").strip().lower()
    binary = str(body.get("binary") or "").strip()
    perm = str(body.get("permission") or "ask").strip().lower()
    if not re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$", aid):
        return 400, {"ok": False, "error": "App id must use lowercase letters, digits, _ or -."}
    if not re.match(r"^[A-Za-z0-9._-]+$", binary) or ".." in binary or binary.startswith("-"):
        return 400, {"ok": False, "error": "Binary must be a plain command name with no slashes, spaces, or flags."}
    if perm not in {"auto", "ask", "off"}:
        return 400, {"ok": False, "error": "Permission must be auto, ask, or off."}
    new_apps = {k: list(v) for k, v in self.cfg.desktop_apps.items()}
    new_apps[aid] = [binary]
    new_perms = dict(self.cfg.desktop_app_permissions or {})
    new_perms[aid] = perm
    try:
        self._persist_desktop_override({"apps": {aid: [binary]}, "app_permissions": {aid: perm}})
    except OSError as exc:
        return 500, {"ok": False, "error": f"Could not save app: {exc}"}
    self.cfg = _cfg_with(self.cfg, desktop_apps=new_apps, desktop_app_permissions=new_perms)
    return 200, {"ok": True, "apps": self.list_apps()}

def get_settings(self) -> dict[str, Any]:
    from assistant.voice.providers.kokoro_provider import KOKORO_VOICES, is_available as kokoro_available, speed_for_expression
    from assistant.voice.stt import ALLOWED_STT_MODELS
    snap = self.life.snapshot()
    eff_prov = _resolve_tts_provider(self.cfg, "en")
    if eff_prov == "kokoro":
        active_rate = f"{speed_for_expression('neutral'):.2f}x"
        active_model = self.cfg.voice_kokoro_voice
    elif eff_prov == "edge":
        active_rate = self.cfg.voice_rate
        active_model = self.cfg.voice_model
    else:
        active_rate = f"{self.cfg.voice_length_scale:.2f}x"
        active_model = self.cfg.voice_model
    disp_prov = f"{eff_prov} (auto)" if self.cfg.voice_provider == "auto" else eff_prov
    return {
        "ui": {"stage_mode": self.cfg.ui_stage_mode},
        "features": {"worlds_3d": bool(self.cfg.feature_worlds_3d)},
        "routing": {
            "suggest_cloud": bool(self.cfg.routing_suggest_cloud),
            "complexity_threshold": float(self.cfg.routing_complexity_threshold),
        },
        "desktop": {"confirm_open_app": bool(self.cfg.desktop_confirm_open_app)},
        "voice": {
            "provider": self.cfg.voice_provider,
            "resolved_provider": eff_prov,
            "kokoro_voice": self.cfg.voice_kokoro_voice,
            "kokoro_voices": list(KOKORO_VOICES),
            "kokoro_available": kokoro_available(self.cfg),
            "thinking_fillers": bool(self.thinking_fillers),
            "barge_in_enabled": bool(self.cfg.voice_barge_in_enabled),
            "barge_in_mode": self.cfg.voice_barge_in_mode,
            "speaker_aec_experimental": bool(self.cfg.voice_speaker_aec_experimental),
            "vad_threshold": float(self.cfg.voice_vad_threshold),
            "vad_min_speech_ms": int(self.cfg.voice_vad_min_speech_ms),
        },
        "stt": {
            "model": self.cfg.whisper_model,
            "models": list(ALLOWED_STT_MODELS),
        },
        "life": {
            "mode": snap["mode"],
            "place": snap["place_id"],
            "hidden_places": sorted(self.life.hidden_places),
            "folders_only": bool(self.life.folders_only),
        },
        "info": {
            "model": self.cfg.model,
            "voice_provider": disp_prov,
            "voice_model": active_model,
            "persona_name": self.cfg.persona_name,
            "kb_count": self.kb_count(),
            "voice_rate": active_rate,
            "stt_model": self.cfg.whisper_model,
        },
    }

def update_settings(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    override_path = self.cfg.data_dir / "companion.json"
    existing: dict[str, Any] = {}
    if override_path.is_file():
        try:
            loaded = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict): existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    new_stage_mode = self.cfg.ui_stage_mode
    new_confirm = self.cfg.desktop_confirm_open_app
    new_suggest_cloud = self.cfg.routing_suggest_cloud
    new_complexity_thresh = self.cfg.routing_complexity_threshold
    new_mode = self.life.mode
    new_place = self.life.place_id
    new_folders_only = self.life.folders_only
    new_fillers = self.thinking_fillers
    new_provider = self.cfg.voice_provider
    new_kokoro_voice = self.cfg.voice_kokoro_voice
    prev_stt_model = self.cfg.whisper_model
    new_stt_model = prev_stt_model
    if isinstance(body.get("ui"), dict) and "stage_mode" in body["ui"]:
        cand_stage = str(body["ui"].get("stage_mode") or "").strip().lower()
        if cand_stage not in {"portrait", "world"}:
            return 400, {"ok": False, "error": "ui.stage_mode must be 'portrait' or 'world'."}
        new_stage_mode = cand_stage
        existing.setdefault("ui", {})["stage_mode"] = new_stage_mode
    if isinstance(body.get("desktop"), dict) and isinstance(body["desktop"].get("confirm_open_app"), bool):
        new_confirm = body["desktop"]["confirm_open_app"]
        existing.setdefault("desktop", {})["confirm_open_app"] = new_confirm
    if isinstance(body.get("routing"), dict):
        from assistant.models.complexity_router import clamp_complexity_threshold
        r_body = body["routing"]
        if isinstance(r_body.get("suggest_cloud"), bool):
            new_suggest_cloud = r_body["suggest_cloud"]
            existing.setdefault("routing", {})["suggest_cloud"] = new_suggest_cloud
        if "complexity_threshold" in r_body:
            new_complexity_thresh = clamp_complexity_threshold(r_body.get("complexity_threshold"), default=new_complexity_thresh)
            existing.setdefault("routing", {})["complexity_threshold"] = new_complexity_thresh
    if isinstance(body.get("voice"), dict):
        v_body = body["voice"]
        if isinstance(v_body.get("thinking_fillers"), bool):
            new_fillers = v_body["thinking_fillers"]
            existing.setdefault("voice", {})["thinking_fillers"] = new_fillers
        if isinstance(v_body.get("provider"), str) and v_body["provider"].strip():
            cand_prov = v_body["provider"].strip().lower()
            if cand_prov not in {"auto", "kokoro", "edge", "piper"}:
                return 400, {"ok": False, "error": "voice.provider must be 'auto', 'kokoro', 'edge', or 'piper'."}
            new_provider = cand_prov
            existing.setdefault("voice", {})["provider"] = new_provider
        if isinstance(v_body.get("kokoro_voice"), str) and v_body["kokoro_voice"].strip():
            from assistant.voice.providers.kokoro_provider import KOKORO_VOICES
            cand_kv = v_body["kokoro_voice"].strip()
            if cand_kv not in KOKORO_VOICES:
                return 400, {"ok": False, "error": f"voice.kokoro_voice must be one of {list(KOKORO_VOICES)}."}
            new_kokoro_voice = cand_kv
            existing.setdefault("voice", {})["kokoro_voice"] = new_kokoro_voice
    if isinstance(body.get("stt"), dict) and isinstance(body["stt"].get("model"), str) and body["stt"]["model"].strip():
        from assistant.voice.stt import ALLOWED_STT_MODELS
        cand_stt = body["stt"]["model"].strip()
        if cand_stt not in ALLOWED_STT_MODELS:
            return 400, {"ok": False, "error": f"stt.model must be one of {list(ALLOWED_STT_MODELS)}."}
        new_stt_model = cand_stt
        existing.setdefault("stt", {})["model"] = new_stt_model
    if isinstance(body.get("life"), dict):
        lf = body["life"]
        if isinstance(lf.get("folders_only"), bool):
            new_folders_only = lf["folders_only"]
            existing.setdefault("life", {})["folders_only"] = new_folders_only
            self.life.set_folders_only(new_folders_only)
        if isinstance(lf.get("mode"), str) and lf["mode"].strip().lower() in {"auto", "manual"}:
            new_mode = lf["mode"].strip().lower()
            existing.setdefault("life", {})["mode"] = new_mode
        if isinstance(lf.get("place"), str) and lf["place"].strip():
            cand_place = lf["place"].strip().lower()
            if cand_place == "auto":
                new_mode = "auto"
                existing.setdefault("life", {})["mode"] = "auto"
            else:
                valid_ids = {p["id"] for p in self.life.list_places()}
                if cand_place not in valid_ids:
                    return 400, {"ok": False, "error": f"Unknown place '{cand_place}'."}
                new_place = cand_place
                existing.setdefault("life", {})["place"] = new_place
    try:
        override_path.parent.mkdir(parents=True, exist_ok=True)
        override_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        return 500, {"ok": False, "error": f"Could not save settings: {exc}"}
    prev_fillers = self.thinking_fillers
    self.thinking_fillers = new_fillers
    self.cfg = _cfg_with(self.cfg, ui_stage_mode=new_stage_mode, desktop_confirm_open_app=new_confirm, routing_suggest_cloud=new_suggest_cloud, routing_complexity_threshold=new_complexity_thresh, voice_thinking_fillers=new_fillers, voice_provider=new_provider, voice_kokoro_voice=new_kokoro_voice, whisper_model=new_stt_model, life_mode=new_mode, life_place=new_place, life_folders_only=new_folders_only)
    self.life.cfg = self.cfg
    if (not prev_fillers) and new_fillers:
        self.warm_fillers()
    if new_stt_model != prev_stt_model:
        self.prewarm_stt()
    if new_mode == "auto":
        self.life.set_place("auto")
    else:
        try: self.life.set_place(new_place)
        except ValueError: pass
    return 200, {"ok": True, "settings": self.get_settings(), "world": self.world_payload()}

def active_entity(self) -> dict[str, Any]:
    eid = self.life.active_speaker
    return self.life.entities.get(eid) or self.life.entities.get("aria") or self.life.entities.list_entities()[0]

def summon_world_entity(self, entity_id: str, mode: str = "switch") -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.summon_entity(entity_id, switch_world=(str(mode or "switch").lower() != "portal"))
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def dismiss_world_entity(self, entity_id: str) -> tuple[int, dict[str, Any]]:
    try:
        payload = self.life.portal_dismiss(entity_id)
        return 200, {"ok": True, **payload}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

def entities_payload(self) -> dict[str, Any]:
    wp = self.world_payload()
    return {
        "entities": wp["entities"],
        "active_speaker": wp["active_speaker"],
        "occupants": wp["occupants"],
        "place_id": wp["life"]["place_id"],
    }

def status(self) -> dict[str, Any]:
    with self.lock:
        p, st, tm, lv = self.pending, self.state, self.think_mode, self.last_voice
        pub_p = {"id": p["id"], "tool": p["tool"], "summary": p["summary"], "preview": p["preview"]} if p else None
    rec_ok, play_ok = bool(shutil.which("pw-record")), bool(shutil.which("pw-play"))
    stt_ok, tts_ok = importlib.util.find_spec("faster_whisper") is not None, importlib.util.find_spec("piper") is not None
    ent = self.active_entity()
    vc, _skip = _entity_voice_cfg(self.cfg, ent)
    eff_prov_s = _resolve_tts_provider(vc, "en")
    if eff_prov_s == "kokoro":
        from assistant.voice.providers.kokoro_provider import speed_for_expression
        rate_str = f"{speed_for_expression('neutral'):.2f}x"
        model_str = vc.voice_kokoro_voice
    elif eff_prov_s == "edge":
        rate_str = vc.voice_rate
        model_str = vc.voice_model
    else:
        rate_str = f"{vc.voice_length_scale:.2f}x"
        model_str = vc.voice_model
    wp = self.life.world_payload(st.lower())
    return {
        "model": self.cfg.model, "think_mode": tm, "state": st, "kb_count": self.kb_count(),
        "reminder_count": len(self.list_reminders()),
        "life": wp["life"],
        "active_speaker": wp["active_speaker"],
        "occupants": wp["occupants"],
        "entities": wp["entities"],
        "pending": pub_p, "pending_confirmation": pub_p, "has_avatar": self.avatar_file() is not None, "last_voice": lv,
        "persona": {"name": ent["name"], "user_name": self.cfg.persona_user_name, "gender": ent.get("gender", self.cfg.persona_gender), "id": ent["id"]},
        "voice": {
            "ready": rec_ok and play_ok and stt_ok and tts_ok,
            "pw_record": rec_ok,
            "pw_play": play_ok,
            "stt": stt_ok,
            "tts": tts_ok,
            "provider": eff_prov_s,
            "configured_provider": vc.voice_provider,
            "model": model_str,
            "single_voice": self.cfg.voice_single_voice,
            "length_scale": self.cfg.voice_length_scale,
            "rate": rate_str,
            "barge_in_enabled": bool(self.cfg.voice_barge_in_enabled),
            "barge_in_mode": self.cfg.voice_barge_in_mode,
            "speaker_aec_experimental": bool(self.cfg.voice_speaker_aec_experimental),
            "vad_threshold": float(self.cfg.voice_vad_threshold),
            "vad_min_speech_ms": int(self.cfg.voice_vad_min_speech_ms),
        },
        "features": {"worlds_3d": bool(self.cfg.feature_worlds_3d)},
        "ui": {"theme": self.cfg.ui_theme, "layout": self.cfg.ui_layout, "presence": self.cfg.ui_presence, "stage_mode": self.cfg.ui_stage_mode, "language": self.cfg.ui_language},
    }

def run_index(self, path_arg: str = "") -> dict[str, Any]:
    memory = MemoryStore(self.cfg.memory_db_path)
    try: reg, _cli = self._runtime(memory); self.set_state("EXECUTING"); return self._exec_tool(reg, "index_knowledge", {"path": path_arg} if path_arg else {})
    finally: memory.close(); self.set_state("IDLE")


_HEALTH_CACHE_TTL_S = 5.0


def _snapshot_from_health(data: dict[str, Any]) -> Any:
    from assistant.hardware import HardwareSnapshot, _read_meminfo
    gpu = data.get("gpu") or {}
    ram = data.get("ram") or {}
    mem_total, mem_avail = _read_meminfo()
    ram_total = ram.get("total_mb") if isinstance(ram.get("total_mb"), int) else mem_total
    ram_used = ram.get("used_mb") if isinstance(ram.get("used_mb"), int) else None
    if ram_total is not None and ram_used is not None and mem_avail is None:
        mem_avail = max(0, ram_total - ram_used)
    return HardwareSnapshot(
        cpu_cores=os.cpu_count() or 1,
        ram_total_mib=ram_total,
        ram_available_mib=mem_avail,
        gpu_detected=bool(gpu.get("available")),
        gpu_name=gpu.get("name"),
        vram_total_mib=gpu.get("vram_total_mib"),
        vram_used_mib=gpu.get("vram_used_mib"),
        vram_free_mib=gpu.get("vram_free_mb"),
        pstate=gpu.get("pstate"),
        mem_clock_mhz=gpu.get("mem_clk_mhz"),
        gpu_temp_c=gpu.get("temp_c"),
        throttle_reasons=tuple(gpu.get("throttle_reasons") or ()),
        ac_online=gpu.get("ac_online"),
        platform_profile=gpu.get("platform_profile"),
    )


def get_system_health(self) -> dict[str, Any]:
    """Return structured RAM/disk/GPU, Ollama status, and hysteresis-stabilized hardware profile (5s cache)."""
    from assistant.actions.tools import get_system_health as _collect_health
    from assistant.hardware import ProfileHysteresis, own_vram_mib_from_ps, resolve_hardware_profile
    now = time.monotonic()
    with self.lock:
        cached = getattr(self, "_health_cache", None)
        if cached is not None and (now - cached[0]) < _HEALTH_CACHE_TTL_S:
            return copy.deepcopy(cached[1])
    data = _collect_health(self.cfg)
    ov = getattr(self, "_client_override", None)
    cli = ov if (ov is not None and hasattr(ov, "ps")) else OllamaClient(
        self.cfg.endpoint, self.cfg.model, keep_alive=self.cfg.ollama_keep_alive,
    )
    ps_info = cli.ps(timeout_s=1.0)
    data["ollama"] = {
        "ollama_online": bool(ps_info.get("online")),
        "loaded": bool(ps_info.get("loaded")),
        "models": list(ps_info.get("models") or []),
        "keep_alive": self.cfg.ollama_keep_alive,
        "error": ps_info.get("error"),
    }
    own_vram = own_vram_mib_from_ps(ps_info)
    raw_prof = resolve_hardware_profile(
        _snapshot_from_health(data),
        override=self.cfg.hardware_profile_override,
        safe_mode=self.cfg.hardware_safe_mode,
        reserve_mib=self.cfg.hardware_vram_reserve_mib,
        own_vram_mib=own_vram,
    )
    with self.lock:
        hyst = getattr(self, "_hw_hysteresis", None)
        if hyst is None:
            hyst = ProfileHysteresis(cooldown_s=60.0)
            self._hw_hysteresis = hyst
        data["hardware_profile"] = hyst.update(raw_prof, now=now, own_vram_mib=own_vram)
        self._health_cache = (now, data)
    return copy.deepcopy(data)


def unload_model(self, model: str | None = None) -> tuple[int, dict[str, Any]]:
    """Unload the active (or specified) local Ollama model via keep_alive=0."""
    target = str(model or self.cfg.model).strip() or self.cfg.model
    ov = getattr(self, "_client_override", None)
    cli = ov if (ov is not None and hasattr(ov, "unload")) else OllamaClient(
        self.cfg.endpoint, self.cfg.model, keep_alive=self.cfg.ollama_keep_alive,
    )
    res = cli.unload(model=target)
    with self.lock:
        self._health_cache = None
    if not res.ok:
        return 503, {"ok": False, "model": target, "error": res.error or "Unload failed."}
    return 200, {"ok": True, "unloaded": target, "keep_alive": self.cfg.ollama_keep_alive}


def _persist_knowledge_roots(self, extra_roots: list[str]) -> None:
    override_path = self.cfg.data_dir / "companion.json"
    existing: dict[str, Any] = {}
    if override_path.is_file():
        try:
            loaded = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.setdefault("knowledge", {})["roots"] = extra_roots
    override_path.parent.mkdir(parents=True, exist_ok=True)
    override_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def _kb_db_stats_ro(db_path: Path) -> tuple[dict[str, int], int, int]:
    if not db_path.is_file():
        return {}, 0, 0
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            per_root = {
                str(r[0]): int(r[1])
                for r in conn.execute("SELECT root, COUNT(*) FROM files GROUP BY root")
            }
            total_entries = int((conn.execute("SELECT COUNT(*) FROM entries").fetchone() or (0,))[0])
            has_vec = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_vectors'").fetchone()
            vec_count = int((conn.execute("SELECT COUNT(*) FROM knowledge_vectors").fetchone() or (0,))[0]) if has_vec else 0
            return per_root, total_entries, vec_count
    except sqlite3.Error:
        return {}, 0, 0


def kb_roots_payload(self) -> dict[str, Any]:
    """Return configured knowledge roots with existence, per-root counts, PDF, and semantic status."""
    from assistant.knowledge.index import pdf_supported
    from assistant.knowledge.semantic import semantic_status
    ws = self.cfg.workspace_root.resolve(strict=False)
    per_root, total_entries, vec_count = _kb_db_stats_ro(self.cfg.knowledge_db_path)
    roots_out = [
        {
            "path": str(r),
            "label": r.name or str(r),
            "is_workspace": bool(i == 0 or r == ws),
            "exists": r.is_dir(),
            "file_count": int(per_root.get(str(r), 0)),
        }
        for i, r in enumerate(self.cfg.knowledge_roots)
    ]
    sem = semantic_status(enabled=self.cfg.knowledge_semantic_enabled, model_name=self.cfg.knowledge_semantic_model)
    sem["vector_count"] = vec_count
    return {
        "roots": roots_out,
        "total_entries": total_entries,
        "pdf_supported": pdf_supported(),
        "semantic": sem,
    }


def _sync_live_kb_roots(self, new_roots: tuple[Path, ...]) -> None:
    for attr in ("_kb", "knowledge"):
        kb_obj = getattr(self, attr, None)
        if kb_obj is not None and hasattr(kb_obj, "roots"):
            kb_obj.roots = new_roots


def update_kb_roots(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Add or remove an extra knowledge root in data/companion.json and live Config."""
    from assistant.config import validate_knowledge_root
    action = str(body.get("action") or "").strip().lower()
    raw_path = str(body.get("path") or "").strip()
    if action not in {"add", "remove"}:
        return 400, {"ok": False, "error": "action must be 'add' or 'remove'."}
    if not raw_path:
        return 400, {"ok": False, "error": "path is required."}
    ws = self.cfg.workspace_root.resolve(strict=False)
    cur_roots = [r.resolve(strict=False) for r in self.cfg.knowledge_roots]
    if ws not in cur_roots:
        cur_roots.insert(0, ws)
    if action == "add":
        try:
            validated = validate_knowledge_root(raw_path)
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        new_list = list(cur_roots)
        if validated not in new_list:
            new_list.append(validated)
    else:
        target = Path(raw_path).expanduser().resolve(strict=False)
        if target == ws:
            return 400, {"ok": False, "error": "Cannot remove workspace root."}
        if target not in cur_roots:
            return 404, {"ok": False, "error": f"Knowledge root not found: {raw_path}"}
        new_list = [r for r in cur_roots if r != target]
    extra_roots = [str(r) for r in new_list if r != ws]
    try:
        _persist_knowledge_roots(self, extra_roots)
    except OSError as exc:
        return 500, {"ok": False, "error": f"Could not save knowledge roots: {exc}"}
    new_tuple = tuple(new_list)
    self.cfg = _cfg_with(self.cfg, knowledge_roots=new_tuple)
    _sync_live_kb_roots(self, new_tuple)
    return 200, {"ok": True, **kb_roots_payload(self)}


def kb_search(self, query: str, limit: int = 6) -> dict[str, Any]:
    """Run FTS5 knowledge search read-only (no DB creation when missing)."""
    from assistant.knowledge.index import KnowledgeIndex
    q = str(query or "").strip()
    capped = max(1, min(int(limit), 50))
    if not q or not self.cfg.knowledge_db_path.is_file():
        return {"query": q, "hits": []}
    with KnowledgeIndex(
        self.cfg.knowledge_db_path, self.cfg.knowledge_roots,
        semantic_enabled=self.cfg.knowledge_semantic_enabled,
        semantic_model=self.cfg.knowledge_semantic_model,
    ) as kb:
        return {"query": q, "hits": kb.search(q, limit=capped)}


def get_capabilities(self) -> dict[str, Any]:
    """Return live runtime capabilities including installed .vrma animations."""
    ent = self.active_entity()
    vc, _skip = _entity_voice_cfg(self.cfg, ent)
    eff_prov = _resolve_tts_provider(vc, "en")
    anims = self.life.entities.list_animations(ent["id"])
    clips = self.life.entities.list_animation_clips(ent["id"]) if hasattr(self.life.entities, "list_animation_clips") else []
    avatars = self.life.entities.list_avatars(ent["id"]) if hasattr(self.life.entities, "list_avatars") else []
    active_av = self.life.entities.active_avatar_name(ent["id"]) if hasattr(self.life.entities, "active_avatar_name") else ""
    prefs = self.life.entities.media_prefs(ent["id"]) if hasattr(self.life.entities, "media_prefs") else {"disabled_animations": [], "disabled_expressions": []}
    return {
        "entity_id": ent["id"],
        "animations": anims,
        "animation_clips": clips,
        "avatars": avatars,
        "active_avatar": active_av,
        "disabled_animations": prefs["disabled_animations"],
        "disabled_expressions": prefs["disabled_expressions"],
        "tts_provider": eff_prov,
        "stt_model": self.cfg.whisper_model,
        "stage_mode": self.cfg.ui_stage_mode,
        "features": {
            "worlds_3d": bool(self.cfg.feature_worlds_3d),
            "life_routines": bool(self.cfg.feature_life_routines),
            "auto_lessons": bool(self.cfg.feature_auto_lessons),
        },
    }


def get_audit(self, limit: int = 20) -> dict[str, Any]:
    """Return recent secret-sanitized audit log entries (capped at 100)."""
    from assistant.permissions.registry import PermissionRegistry
    capped = max(1, min(int(limit), 100))
    reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
    return {"entries": reg.read_audit(limit=capped)}


def _load_always_allow(self) -> set[str]:
    cfg_path = self.cfg.data_dir / "companion.json"
    if not cfg_path.is_file():
        return set()
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    raw = (loaded.get("permissions") or {}).get("always_allow") if isinstance(loaded, dict) else None
    if not isinstance(raw, list):
        return set()
    return {str(t).strip() for t in raw if isinstance(t, str) and t.strip()}


def _persist_always_allow(self, tools: list[str]) -> None:
    cfg_path = self.cfg.data_dir / "companion.json"
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing.setdefault("permissions", {})["always_allow"] = sorted(set(tools))
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def _on_permission_grant(self, tool: str, tier: str) -> None:
    if tier != "always":
        return
    with self._grant_lock:
        tools = sorted(self._always_allow)
    try:
        _persist_always_allow(self, tools)
    except OSError:
        pass


def get_permissions(self) -> dict[str, Any]:
    """Return active session and persisted always-allow tool grants."""
    with self._grant_lock:
        return {"ok": True, "session": sorted(self._session_allow), "always": sorted(self._always_allow)}


def revoke_permission(self, tool: str) -> tuple[int, dict[str, Any]]:
    """Revoke a session or always-allow grant for a tool name."""
    name = str(tool or "").strip()
    if not name:
        return 400, {"ok": False, "error": "Tool name is required."}
    had_always = False
    revoked = False
    with self._grant_lock:
        if name in self._session_allow:
            self._session_allow.discard(name)
            revoked = True
        if name in self._always_allow:
            self._always_allow.discard(name)
            had_always = True
            revoked = True
        session_list = sorted(self._session_allow)
        always_list = sorted(self._always_allow)
    if had_always:
        try:
            _persist_always_allow(self, always_list)
        except OSError as exc:
            return 500, {"ok": False, "error": f"Could not persist permissions: {exc}"}
    return 200, {"ok": True, "revoked": revoked, "tool": name, "session": session_list, "always": always_list}


def list_jobs(self, limit: int = 20) -> dict[str, Any]:
    """Return recent/running background jobs from TaskCenter."""
    return {"jobs": self.task_center.list_jobs(limit=limit)}


def submit_job(self, kind: str) -> tuple[int, dict[str, Any]]:
    """Submit a supported background job ('kb_reindex' or 'session_reflect')."""
    from assistant.permissions.registry import DECISION_ALWAYS, DECISION_DENY, DECISION_SESSION, PermissionRegistry, normalize_decision
    clean = str(kind or "").strip().lower()
    if clean == "kb_reindex":
        reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log, confirm_cb=self.confirm)
        reg.attach_grants(self._session_allow, self._always_allow, on_grant=self._on_grant, lock=self._grant_lock)
        tier = reg.is_granted("index_knowledge")
        if tier is None:
            prev_tool = getattr(self.tl, "tool", "confirm_write")
            self.tl.tool = "index_knowledge"
            try:
                raw_dec = self.confirm("Re-index all approved knowledge roots in the background?")
            finally:
                self.tl.tool = prev_tool
            dec = normalize_decision(raw_dec)
            if dec == DECISION_DENY:
                reg.log_audit("index_knowledge", "confirm_write", {"async": True}, "denied", "cancelled", "kb_reindex")
                return 403, {"ok": False, "status": "denied", "error": "Confirmation denied."}
            if dec in {DECISION_SESSION, DECISION_ALWAYS}:
                reg.grant("index_knowledge", dec)
                audit_dec = f"allowed_{dec}"
            else:
                audit_dec = "allowed_once"
        else:
            audit_dec = f"allowed_{tier}"
        reg.log_audit("index_knowledge", "confirm_write", {"async": True}, audit_dec, "ok", "queued")
        job = self.task_center.submit_kb_reindex(
            self.cfg.knowledge_db_path, self.cfg.knowledge_roots,
            semantic_enabled=self.cfg.knowledge_semantic_enabled,
            semantic_model=self.cfg.knowledge_semantic_model,
        )
        return 202, {"ok": True, "id": job["id"], "job": job}
    if clean == "session_reflect":
        job = self.task_center.submit_session_reflect(self.reflect_current_session)
        return 202, {"ok": True, "id": job["id"], "job": job}
    return 400, {"ok": False, "error": f"Unsupported job kind: {kind!r}. Use 'kb_reindex' or 'session_reflect'."}


# --- Milestone 18: On-demand local screen vision, hybrid preview, handoff pack ---

def _recent_turns_ro(self, limit: int = 4) -> list[dict[str, str]]:
    if not self.cfg.memory_db_path.is_file():
        return []
    try:
        mem = MemoryStore(self.cfg.memory_db_path)
        try:
            rows = mem.recent_chat_messages(session_id=self._current_session_id(), limit=limit)
            return [{"role": str(r.get("role") or "user"), "content": str(r.get("content") or "")} for r in rows]
        finally:
            mem.close()
    except Exception:
        return []


def _git_summary_ro(root: Path, cap: int = 2000) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "(git not available)"
    parts: list[str] = []
    for label, args in (("status", [git_bin, "status", "--short"]), ("diff --stat", [git_bin, "diff", "--stat"])):
        try:
            proc = subprocess.run(args, cwd=str(root), shell=False, capture_output=True, text=True, timeout=5, check=False)
            out = (proc.stdout or "").strip() if proc.returncode == 0 else f"({label} unavailable)"
        except (OSError, subprocess.TimeoutExpired):
            out = f"({label} timed out)"
        if len(out) > cap:
            out = out[:cap] + "\n... (truncated)"
        parts.append(f"### git {label}\n\n```text\n{out or '(clean)'}\n```")
    return "\n\n".join(parts)


def _atomic_write_text(target: Path, text: str) -> int:
    import tempfile
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".pack_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(raw)


def cloud_ready(self) -> tuple[bool, str]:
    """Return (is_configured_and_valid, host_or_reason) without making network calls."""
    from assistant.models.router import validate_cloud_url
    if not (self.cfg.cloud_url and self.cfg.cloud_api_key and self.cfg.cloud_model):
        return False, "Cloud provider is not configured (set COMPANION_CLOUD_URL, COMPANION_CLOUD_API_KEY, COMPANION_CLOUD_MODEL)."
    try:
        return True, validate_cloud_url(self.cfg.cloud_url)
    except ValueError as exc:
        return False, str(exc)


def vision_ask(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """On-demand local screen capture + Ollama vision reply (zero disk persistence)."""
    from assistant.actions.vision import ask_screen_vision, _clamp_delay_ms
    from assistant.permissions.registry import PermissionRegistry
    prompt = str(body.get("prompt") or "").strip()
    delay_ms = _clamp_delay_ms(body.get("delay_ms", 0))
    client = self._client_override or OllamaClient(
        self.cfg.endpoint, self.cfg.model, self.cfg.num_ctx, self.cfg.num_predict,
        self.cfg.timeout_s, temperature=self.cfg.temperature,
        keep_alive=self.cfg.ollama_keep_alive,
    )
    self.set_state("EXECUTING")
    try:
        res = ask_screen_vision(prompt, client, delay_ms=delay_ms)
    finally:
        self.set_state("IDLE")
    reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
    reg.log_audit(
        "screen_vision", "read_only",
        {"prompt_chars": len(prompt), "delay_ms": delay_ms, "downscaled": bool(res.get("downscaled", False))},
        "allowed_user", "ok" if res.get("ok") else "error",
        str(res.get("model") or res.get("error") or ""),
    )
    if res.get("ok"):
        return 200, res
    code = str(res.get("code") or "")
    status = 503 if code in {"spectacle_missing", "ollama_error"} else 502
    return status, res


def hybrid_preview(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Build redacted outbound preview payload before any cloud or handoff action."""
    from assistant.models.router import redact_secrets
    msg = str(body.get("message") or "").strip()
    mode = str(body.get("mode") or "cloud").strip().lower()
    if mode not in {"cloud", "handoff"}:
        return 400, {"ok": False, "error": "mode must be 'cloud' or 'handoff'."}
    if not msg:
        return 400, {"ok": False, "error": "Message is required."}
    turns = _recent_turns_ro(self, limit=4)
    lines: list[str] = []
    if turns:
        lines.append("[Recent Context]")
        for t in turns:
            lines.append(f"{t['role']}: {t['content']}")
        lines.append("")
    lines.append("[User Message]")
    lines.append(msg)
    raw_payload = "\n".join(lines)
    redacted, count = redact_secrets(raw_payload)
    if self.cfg.cloud_api_key and self.cfg.cloud_api_key in redacted:
        redacted = redacted.replace(self.cfg.cloud_api_key, "[REDACTED]")
        count += 1
    payload_bytes = len(redacted.encode("utf-8"))
    approx_tokens = max(1, (len(redacted) + 3) // 4) if redacted else 0
    is_ready, host_or_msg = cloud_ready(self)
    destination = "data/context_pack.md" if mode == "handoff" else (host_or_msg if is_ready else "unconfigured")
    return 200, {
        "ok": True,
        "mode": mode,
        "destination": destination,
        "cloud_configured": bool(is_ready),
        "cloud_note": "" if (mode == "handoff" or is_ready) else host_or_msg,
        "model": self.cfg.cloud_model if (mode == "cloud" and is_ready) else "",
        "redacted_payload": redacted,
        "redaction_count": count,
        "approx_tokens": approx_tokens,
        "bytes": payload_bytes,
    }


def build_handoff_pack(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Atomically write a redacted Markdown Antigravity context pack to data/context_pack.md."""
    from datetime import datetime, timezone
    from assistant.models.router import redact_secrets
    from assistant.permissions.registry import PermissionRegistry
    query = str(body.get("query") or body.get("task") or "").strip() or "General handoff"
    reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
    try:
        target = reg.safe_path(self.cfg.context_pack)
    except PermissionError as exc:
        return 403, {"ok": False, "error": str(exc)}
    kb_res = kb_search(self, query, limit=6)
    kb_hits = kb_res.get("hits") or []
    kb_lines = [
        f"- `{h.get('path', '')}:{h.get('line_start', 1)}-{h.get('line_end', 1)}`"
        + (f" ({h.get('symbol')})" if h.get("symbol") else "")
        + f"\n  > {str(h.get('snippet') or '').replace(chr(10), ' ')[:240]}"
        for h in kb_hits
    ]
    kb_section = "\n".join(kb_lines) if kb_lines else "- (no matching knowledge.db entries)"
    turns = _recent_turns_ro(self, limit=4)
    turn_lines = [f"- **{t['role']}:** {t['content']}" for t in turns]
    turns_section = "\n".join(turn_lines) if turn_lines else "- (no recent conversation turns)"
    git_section = _git_summary_ro(self.cfg.workspace_root)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_doc = (
        f"# Antigravity Context Pack\n\n"
        f"- **Generated (UTC):** {ts}\n"
        f"- **Query:** {query}\n\n"
        f"## Relevant Knowledge Hits\n\n{kb_section}\n\n"
        f"## Git Snapshot\n\n{git_section}\n\n"
        f"## Recent Conversation (Last 4)\n\n{turns_section}\n"
    )
    cleaned, redactions = redact_secrets(raw_doc)
    if self.cfg.cloud_api_key and self.cfg.cloud_api_key in cleaned:
        cleaned = cleaned.replace(self.cfg.cloud_api_key, "[REDACTED]")
        redactions += 1
    try:
        n_bytes = _atomic_write_text(target, cleaned)
    except OSError as exc:
        reg.log_audit("build_handoff_pack", "confirm_write", {"query_chars": len(query)}, "allowed_user", "error", str(exc))
        return 500, {"ok": False, "error": f"Could not write context pack: {exc}"}
    reg.log_audit("build_handoff_pack", "confirm_write", {"bytes": n_bytes, "redactions": redactions}, "allowed_user", "ok", "data/context_pack.md")
    return 200, {
        "ok": True,
        "path": "data/context_pack.md",
        "bytes": n_bytes,
        "redaction_count": redactions,
        "preview": cleaned[:400],
        "content": cleaned,
    }


def get_custom_tools(self) -> dict[str, Any]:
    """Return validated drop-in custom tool metadata and skipped manifest warnings."""
    from assistant.actions.custom_tools import BUILTIN_TOOL_NAMES, load_custom_tools
    specs, warnings = load_custom_tools(self.cfg.data_dir, reserved_names=BUILTIN_TOOL_NAMES)
    tools = [
        {"name": s["name"], "description": s["description"], "level": s["level"]}
        for s in specs
    ]
    return {"ok": True, "tools": tools, "warnings": warnings}


def get_mcp_status(self) -> dict[str, Any]:
    """Return read-only MCP stdio status without exposing env vars or secrets."""
    from assistant.actions.tools import get_mcp_manager
    return get_mcp_manager(self.cfg).status_payload()


def get_memory_proposals(self) -> dict[str, Any]:
    """Return SleepAgent enabled status and reviewable pending memory proposals."""
    from assistant.memory.sleep_agent import SleepAgent, sleep_agent_status
    st = sleep_agent_status(self.cfg)
    proposals = SleepAgent(self.cfg).list_proposals(status="pending", limit=st["max_proposals"]) if self.cfg.memory_db_path.is_file() else []
    return {
        "ok": True,
        "enabled": st["enabled"],
        "config": st,
        "proposals": proposals,
    }


def run_memory_proposals(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run a manual SleepAgent dry-run/staging curation pass (never mutates live memories)."""
    from assistant.memory.sleep_agent import SleepAgent
    dry_run = bool(body.get("dry_run", True))
    res = SleepAgent(self.cfg).run_curation_pass(dry_run=dry_run, require_idle=False)
    return 200, res


def review_memory_proposal(self, proposal_id: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Approve or reject a single pending SleepAgent proposal (CSRF enforced by handler)."""
    from assistant.memory.sleep_agent import SleepAgent
    decision = str(body.get("decision") or "").strip().lower()
    return SleepAgent(self.cfg).review_proposal(int(proposal_id), decision)


def upload_entity_asset(self, entity_id: str, filename: str, data: bytes) -> tuple[int, dict[str, Any]]:
    """Validate, atomically store, and audit a .vrm/.vrma upload under data/entities/."""
    from assistant.entities.registry import MAX_ASSET_BYTES
    from assistant.permissions.registry import PermissionRegistry
    reg = PermissionRegistry(self.cfg.workspace_root, self.cfg.audit_log)
    safe_meta = {"entity_id": str(entity_id or "")[:40], "filename": str(filename or "")[:120], "bytes": len(data or b"")}
    if data and len(data) > MAX_ASSET_BYTES:
        reg.log_audit("upload_entity_asset", "confirm_write", safe_meta, "denied", "error", "size_limit")
        return 413, {"ok": False, "error": f"Uploaded file exceeds {MAX_ASSET_BYTES // (1024 * 1024)} MiB limit."}
    try:
        saved = self.life.entities.save_asset(entity_id, filename, data)
    except ValueError as exc:
        reg.log_audit("upload_entity_asset", "confirm_write", safe_meta, "denied", "error", str(exc))
        return 400, {"ok": False, "error": str(exc)}
    except OSError as exc:
        reg.log_audit("upload_entity_asset", "confirm_write", safe_meta, "allowed_user", "error", str(exc))
        return 500, {"ok": False, "error": f"Failed to store asset: {exc}"}
    reg.log_audit(
        "upload_entity_asset", "confirm_write",
        {"entity_id": saved["entity_id"], "filename": saved["filename"], "bytes": saved["bytes"]},
        "allowed_user", "ok", saved["path"],
    )
    return 200, {"ok": True, "asset": saved, **entities_payload(self)}


def select_entity_avatar(self, entity_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Select active saved .vrm avatar for an entity (CSRF enforced by HTTP handler)."""
    avatar = str(body.get("avatar") or body.get("filename") or "").strip()
    if not avatar:
        return 400, {"ok": False, "error": "avatar filename is required."}
    try:
        res = self.life.entities.select_avatar(entity_id, avatar)
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}
    except FileNotFoundError as exc:
        return 404, {"ok": False, "error": str(exc)}
    return 200, {"ok": True, **res, **entities_payload(self)}


def update_entity_media_prefs(self, entity_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Persist disabled_animations / disabled_expressions for an entity (CSRF enforced)."""
    raw_anims = body.get("disabled_animations")
    raw_exprs = body.get("disabled_expressions")
    if raw_anims is not None and not isinstance(raw_anims, list):
        return 400, {"ok": False, "error": "disabled_animations must be a list."}
    if raw_exprs is not None and not isinstance(raw_exprs, list):
        return 400, {"ok": False, "error": "disabled_expressions must be a list."}
    try:
        prefs = self.life.entities.set_media_prefs(
            entity_id,
            disabled_animations=[str(x) for x in raw_anims] if raw_anims is not None else None,
            disabled_expressions=[str(x) for x in raw_exprs] if raw_exprs is not None else None,
        )
        clips = self.life.entities.list_animation_clips(entity_id)
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}
    return 200, {"ok": True, "entity_id": entity_id.strip().lower(), **prefs, "clips": clips}
