"""Pure-stdlib HTTP route tables and dispatch helpers for the local companion UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from urllib.parse import ParseResult, parse_qs, unquote

STATIC_DIR = Path(__file__).resolve().parent / "static"
_TOKEN_TAG = "__COMPANION_TOKEN__"
_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".vrm": "model/gltf-binary",
    ".vrma": "model/gltf-binary",
    ".glb": "model/gltf-binary",
}


def bad_enc(raw: str) -> bool:
    low = raw.lower()
    return "%2f" in low or "%5c" in low or "%2e%2e" in low


def qs_int(query: str, key: str, default: int) -> int:
    try:
        return int((parse_qs(query).get(key) or [str(default)])[0])
    except ValueError:
        return default


def post_dict(body: Any) -> dict[str, Any]:
    return body if isinstance(body, dict) else {}


def post_confirm(b: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raw_dec = body["decision"] if isinstance(body.get("decision"), str) and body.get("decision").strip() else bool(body.get("approved"))
    ok = b.resolve_confirm(str(body.get("id") or ""), raw_dec)
    return (200 if ok else 404), {"ok": ok}


def post_memories(b: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    cat, content = str(body.get("category") or "").strip(), str(body.get("content") or "").strip()
    if not cat or not content:
        return 400, {"error": "Category and content are required."}
    return 200, b.save_memory(cat, content)


def _mcp_status(b: Any) -> dict[str, Any]:
    from assistant.ui.data_routes import get_mcp_status
    return get_mcp_status(b)


def _memory_proposals(b: Any) -> dict[str, Any]:
    from assistant.ui.data_routes import get_memory_proposals
    return get_memory_proposals(b)


def _run_memory_proposals(b: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    from assistant.ui.data_routes import run_memory_proposals
    return run_memory_proposals(b, body)


GET_EXACT: dict[str, Callable[[Any], dict[str, Any]]] = {
    "/api/capabilities": lambda b: b.get_capabilities(),
    "/api/status": lambda b: b.status(),
    "/api/system/health": lambda b: b.get_system_health(),
    "/api/kb/roots": lambda b: b.kb_roots_payload(),
    "/api/permissions": lambda b: b.get_permissions(),
    "/api/tools/custom": lambda b: b.get_custom_tools(),
    "/api/mcp/status": lambda b: _mcp_status(b),
    "/api/memory/proposals": lambda b: _memory_proposals(b),
    "/api/history": lambda b: b.get_history(),
    "/api/memories": lambda b: {"memories": b.list_memories()},
    "/api/reminders": lambda b: {"reminders": b.list_reminders()},
    "/api/life": lambda b: b.life_snapshot(),
    "/api/world": lambda b: b.world_payload(),
    "/api/worlds": lambda b: b.world_payload(),
    "/api/entities": lambda b: b.entities_payload(),
    "/api/fillers": lambda b: {"fillers": b.list_fillers()},
    "/api/feedback/exemplars": lambda b: {"exemplars": b.list_style_exemplars()},
    "/api/apps": lambda b: {"apps": b.list_apps()},
    "/api/settings": lambda b: b.get_settings(),
    "/api/learning": lambda b: b.get_learning(),
    "/api/scenes": lambda b: {"scenes": b.list_scenes()},
}

POST_EXACT: dict[str, Callable[[Any, dict[str, Any]], tuple[int, dict[str, Any]]]] = {
    "/api/confirm": post_confirm,
    "/api/permissions/revoke": lambda b, d: b.revoke_permission(str(d.get("tool") or "")),
    "/api/jobs": lambda b, d: b.submit_job(str(d.get("kind") or "")),
    "/api/world/place": lambda b, d: b.set_world_place(str(d.get("place") or ""), d.get("anchor")),
    "/api/worlds/mode": lambda b, d: b.set_world_mode(str(d.get("place") or ""), str(d.get("render_mode") or d.get("mode") or "")),
    "/api/worlds/view3d": lambda b, d: b.set_world_view_3d(post_dict(d)),
    "/api/world/interact": lambda b, d: b.interact_world(str(d.get("anchor") or "")),
    "/api/world/anchors": lambda b, d: b.save_world_anchor(post_dict(d)),
    "/api/world/hide": lambda b, d: b.hide_world_place(str(d.get("place") or "")),
    "/api/world/restore": lambda b, _d: b.restore_world_places(),
    "/api/world/scan": lambda b, d: b.scan_world_place(str(d.get("place") or ""), force=bool(d.get("force", True))),
    "/api/entities/summon": lambda b, d: b.summon_world_entity(str(d.get("entity_id") or d.get("entity") or ""), str(d.get("mode") or "switch")),
    "/api/entities/dismiss": lambda b, d: b.dismiss_world_entity(str(d.get("entity_id") or d.get("entity") or "")),
    "/api/apps/permission": lambda b, d: b.set_app_permission(str(d.get("app") or ""), str(d.get("permission") or "")),
    "/api/apps/add": lambda b, d: b.add_custom_app(post_dict(d)),
    "/api/settings": lambda b, d: b.update_settings(post_dict(d)),
    "/api/session/new": lambda b, _d: (200, b.new_session()),
    "/api/feedback": lambda b, d: b.save_style_feedback(post_dict(d)),
    "/api/learn/reflect": lambda b, _d: (200, b.reflect_current_session()),
    "/api/memories": post_memories,
    "/api/memory/proposals/run": lambda b, d: _run_memory_proposals(b, post_dict(d)),
    "/api/index": lambda b, d: (200, b.run_index(str(d.get("path") or "").strip())),
    "/api/model/unload": lambda b, d: b.unload_model(d.get("model")),
    "/api/kb/roots": lambda b, d: b.update_kb_roots(post_dict(d)),
    "/api/voice/start": lambda b, d: b.voice_start(str(d.get("lang") or d.get("language") or "auto").lower()),
    "/api/voice/interrupt": lambda b, _d: (200, b.interrupt_speaking()),
    "/api/voice/cancel": lambda b, _d: (200, b.cancel_active_turn()),
    "/api/vision/ask": lambda b, d: b.vision_ask(post_dict(d)),
    "/api/hybrid/preview": lambda b, d: b.hybrid_preview(post_dict(d)),
    "/api/handoff/pack": lambda b, d: b.build_handoff_pack(post_dict(d)),
}

DELETE_INT_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("/api/memories/", "Memory", "delete_memory"),
    ("/api/learning/lessons/", "Lesson", "delete_lesson"),
    ("/api/fillers/", "Filler", "delete_filler"),
    ("/api/feedback/exemplars/", "Exemplar", "delete_style_exemplar"),
)


def _serve_entity(h: Any, parsed: ParseResult, path: str, bridge: Any) -> None:
    if bad_enc(parsed.path): h._json(400, {"error": "Invalid entity path."}); return
    rest = path[len("/api/entities/"):]
    parts = [p for p in rest.split("/") if p]
    if len(parts) >= 2 and parts[1] == "micro-voice":
        if len(parts) != 3: h._json(400, {"error": "Invalid micro-voice path."}); return
        from assistant.ui.routes_entities import get_entity_micro_voice
        code, payload, ctype, source = get_entity_micro_voice(bridge, parts[0], parts[2])
        if code == 204:
            h.send_response(204); h.send_header("Cache-Control", "no-store"); h.send_header("Content-Length", "0"); h.end_headers(); return
        if code != 200:
            h._json(code, {"error": payload.decode("utf-8", errors="replace") or "Invalid micro-voice request."}); return
        h.send_response(200)
        h.send_header("Content-Type", ctype or "audio/wav")
        h.send_header("Cache-Control", "no-store")
        if source:
            h.send_header("X-Micro-Voice-Source", source)
        h.send_header("Content-Length", str(len(payload)))
        h.end_headers()
        if not getattr(h, "_is_head", False):
            h.wfile.write(payload)
        return
    if len(parts) >= 2 and parts[1] == "avatars":
        if len(parts) == 2:
            try:
                avatars = bridge.life.entities.list_avatars(parts[0])
                active = bridge.life.entities.active_avatar_name(parts[0])
            except ValueError: h._json(400, {"error": "Invalid entity id."}); return
            h._json(200, {"entity_id": parts[0].strip().lower(), "active_avatar": active, "avatars": avatars}); return
        if len(parts) == 3:
            try: vf = bridge.life.entities.avatar_vrm_file(parts[0], parts[2])
            except ValueError: h._json(400, {"error": "Invalid avatar path."}); return
            if vf is None: h._json(404, {"error": "Avatar not found."}); return
            h._send(200, "model/gltf-binary", vf.read_bytes()); return
        h._json(400, {"error": "Invalid avatar path."}); return
    if "/animations" in path:
        if len(parts) == 2 and parts[1] == "animations":
            try:
                anims = bridge.life.entities.list_animations(parts[0])
                clips = bridge.life.entities.list_animation_clips(parts[0]) if hasattr(bridge.life.entities, "list_animation_clips") else []
                prefs = bridge.life.entities.media_prefs(parts[0]) if hasattr(bridge.life.entities, "media_prefs") else {"disabled_animations": [], "disabled_expressions": []}
                exprs = sorted((bridge.life.entities.load_expressions(parts[0]) or {}).keys())
            except ValueError: h._json(400, {"error": "Invalid entity id."}); return
            h._json(200, {"entity_id": parts[0].strip().lower(), "animations": anims, "clips": clips, "disabled_animations": prefs["disabled_animations"], "disabled_expressions": prefs["disabled_expressions"], "expressions": exprs}); return
        if len(parts) == 3 and parts[1] == "animations":
            try: af = bridge.life.entities.animation_file(parts[0], parts[2])
            except ValueError: h._json(400, {"error": "Invalid animation path."}); return
            if af is None: h._json(404, {"error": "Animation not found."}); return
            h._send(200, "model/gltf-binary", af.read_bytes()); return
        h._json(400, {"error": "Invalid animation path."}); return
    for suffix, getter, ctype, miss in (
        ("/avatar", lambda s: bridge.life.entities.avatar_file(s, prefer_vrm=True), None, "No avatar."),
        ("/expressions", lambda s: bridge.life.entities.expressions_file(s), "application/json", "No expressions."),
    ):
        if path.endswith(suffix):
            slug = path[len("/api/entities/"):-len(suffix)].strip("/")
            if ".." in slug or "/" in slug or "\\" in slug: h._json(400, {"error": "Invalid entity id."}); return
            try: fpath = getter(slug)
            except ValueError: h._json(400, {"error": "Invalid entity id."}); return
            if fpath is None: h._json(404, {"error": miss}); return
            h._send(200, ctype or _MIME.get(fpath.suffix.lower(), "application/octet-stream"), fpath.read_bytes()); return
    h._json(404, {"error": "Not found."})


def dispatch_get(h: Any, parsed: ParseResult, bridge: Any, static_dir: Path = STATIC_DIR) -> None:
    path = unquote(parsed.path)
    if path == "/":
        html = (static_dir / "index.html").read_text(encoding="utf-8").replace(_TOKEN_TAG, bridge.token)
        h._send(200, _MIME[".html"], html.encode("utf-8")); return
    if (fn := GET_EXACT.get(path)) is not None: h._json(200, fn(bridge)); return
    if path == "/api/kb/search": h._json(200, bridge.kb_search((parse_qs(parsed.query).get("q") or [""])[0], limit=qs_int(parsed.query, "limit", 6))); return
    if path == "/api/audit": h._json(200, bridge.get_audit(limit=qs_int(parsed.query, "limit", 20))); return
    if path == "/api/jobs": h._json(200, bridge.list_jobs(limit=qs_int(parsed.query, "limit", 20))); return
    if path == "/api/avatar":
        av = bridge.avatar_file()
        if av is None: h._json(404, {"error": "No avatar found."}); return
        h._send(200, _MIME.get(av.suffix.lower(), "application/octet-stream"), av.read_bytes()); return
    if path.startswith("/api/entities/"): _serve_entity(h, parsed, path, bridge); return
    if path.startswith("/api/scenes/"):
        raw_rest = parsed.path[len("/api/scenes/"):]
        if bad_enc(raw_rest): h._json(400, {"error": "Invalid scene filename."}); return
        parts = unquote(raw_rest).split("/")
        if len(parts) == 2 and parts[1] == "model":
            try: glb = bridge.life.scene_glb_file(parts[0])
            except ValueError: h._json(400, {"error": "Invalid scene id."}); return
            if glb is None: h._json(404, {"error": "Scene model not found."}); return
            h._send(200, "model/gltf-binary", glb.read_bytes()); return
        code, sc = bridge.scene_file(parts[0]) if len(parts) == 1 else (bridge.scene_place_file(parts[0], parts[1]) if len(parts) == 2 else (400, None))
        if code != 200 or sc is None: h._json(code, {"error": "Invalid scene filename." if code == 400 else "Scene not found."}); return
        h._send(200, _MIME.get(sc.suffix.lower(), "application/octet-stream"), sc.read_bytes()); return
    if path.startswith("/static/"):
        rel = path[len("/static/"):]
        if "\x00" in rel or "\\" in rel or ".." in Path(rel).parts or rel.startswith("/"): h._json(403, {"error": "Forbidden."}); return
        target = (static_dir / rel).resolve()
        if not target.is_relative_to(static_dir.resolve()): h._json(403, {"error": "Forbidden."}); return
        if not target.is_file(): h._json(404, {"error": "Not found."}); return
        h._send(200, _MIME.get(target.suffix.lower(), "application/octet-stream"), target.read_bytes()); return
    h._json(404, {"error": "Not found."})


def dispatch_upload_asset(h: Any, parsed: ParseResult, bridge: Any) -> None:
    """Handle CSRF-protected binary or base64-JSON .vrm/.vrma upload with hard size caps."""
    import base64, json
    from assistant.entities.registry import MAX_ASSET_BYTES
    from assistant.ui.data_routes import upload_entity_asset
    raw_len = h.headers.get("Content-Length") or "0"
    try:
        n = int(raw_len)
    except ValueError:
        h._json(400, {"ok": False, "error": "Invalid Content-Length."}); return
    if n < 0:
        h._json(400, {"ok": False, "error": "Invalid Content-Length."}); return
    ctype = (h.headers.get("Content-Type") or "").lower().split(";", 1)[0].strip()
    if ctype == "application/json":
        max_json = int(MAX_ASSET_BYTES * 4 // 3) + 65536
        if n > max_json:
            h._json(413, {"ok": False, "error": "Upload payload exceeds 50 MiB limit."}); return
        try:
            body = json.loads(h.rfile.read(n).decode("utf-8")) if n > 0 else {}
        except (ValueError, UnicodeDecodeError):
            h._json(400, {"ok": False, "error": "Invalid JSON."}); return
        if not isinstance(body, dict):
            h._json(400, {"ok": False, "error": "Expected JSON object."}); return
        entity_id = str(body.get("entity_id") or body.get("entity") or "aria")
        filename = str(body.get("filename") or "")
        b64 = str(body.get("content_b64") or "")
        try:
            raw_bytes = base64.b64decode(b64, validate=True) if b64 else b""
        except (ValueError, TypeError):
            h._json(400, {"ok": False, "error": "Invalid base64 payload."}); return
    else:
        if n > MAX_ASSET_BYTES:
            h._json(413, {"ok": False, "error": "Uploaded file exceeds 50 MiB limit."}); return
        qs = parse_qs(parsed.query)
        entity_id = (qs.get("entity_id") or qs.get("entity") or [h.headers.get("X-Entity-Id") or "aria"])[0]
        filename = (qs.get("filename") or [h.headers.get("X-Filename") or ""])[0]
        raw_bytes = h.rfile.read(n) if n > 0 else b""
    code, resp = upload_entity_asset(bridge, entity_id, filename, raw_bytes)
    h._json(code, resp)


def dispatch_post(h: Any, path: str, body: Any, bridge: Any, norm_lang: Callable[..., str], study_modes: Any) -> None:
    if (fn := POST_EXACT.get(path)) is not None: c, d = fn(bridge, body); h._json(c, d); return
    if path.startswith("/api/entities/") and path.endswith("/avatars/select"):
        slug = path[len("/api/entities/"):-len("/avatars/select")].strip("/")
        if bad_enc(path) or ".." in slug or "/" in slug or "\\" in slug:
            h._json(400, {"ok": False, "error": "Invalid entity id."}); return
        from assistant.ui.data_routes import select_entity_avatar
        c, d = select_entity_avatar(bridge, slug, post_dict(body)); h._json(c, d); return
    if path.startswith("/api/entities/") and path.endswith("/media-prefs"):
        slug = path[len("/api/entities/"):-len("/media-prefs")].strip("/")
        if bad_enc(path) or ".." in slug or "/" in slug or "\\" in slug:
            h._json(400, {"ok": False, "error": "Invalid entity id."}); return
        from assistant.ui.data_routes import update_entity_media_prefs
        c, d = update_entity_media_prefs(bridge, slug, post_dict(body)); h._json(c, d); return
    if path.startswith("/api/memory/proposals/") and path.endswith("/review"):
        raw_id = path[len("/api/memory/proposals/"):-len("/review")].strip("/")
        try:
            prop_id = int(raw_id)
        except ValueError:
            h._json(400, {"ok": False, "error": "Proposal id must be an integer."}); return
        from assistant.ui.data_routes import review_memory_proposal
        c, d = review_memory_proposal(bridge, prop_id, post_dict(body)); h._json(c, d); return
    if path == "/api/voice/stop":
        rec = bridge.take_recording()
        if rec is None: h._json(409, {"error": "Not currently recording."}); return
        bridge.stream_voice_stop(rec[0], rec[1], norm_lang(body.get("lang") or body.get("language"), default=rec[2]), h._sse_headers()); return
    if path == "/api/chat":
        msg = str(body.get("message") or "").strip()
        if not msg: h._json(400, {"error": "Empty message."}); return
        rm, approved, raw_sm = str(body.get("route_mode") or "local").strip().lower(), body.get("approved_preview") is True, body.get("study_mode")
        sm_clean = str(raw_sm).strip().lower() if raw_sm is not None else None
        if sm_clean is not None and sm_clean not in study_modes: h._json(400, {"ok": False, "error": "Invalid study_mode. Use 'off', 'explore', 'quiz', or 'debug'."}); return
        if rm not in {"local", "cloud"}: h._json(400, {"ok": False, "error": "Invalid route_mode. Use 'local' or 'cloud'."}); return
        if rm == "cloud" and not approved: h._json(400, {"ok": False, "error": "Cloud route requires explicit approved_preview: true."}); return
        if rm == "cloud" and not bridge.cloud_ready()[0]: h._json(400, {"ok": False, "error": bridge.cloud_ready()[1]}); return
        bridge.run_chat(msg, str(body.get("think_mode") or "auto"), h._sse_headers(), lang=norm_lang(body.get("lang") or body.get("language"), default="auto"), speak=bool(body.get("speak", False)), route_mode=rm, approved_preview=approved, study_mode=sm_clean); return
    h._json(404, {"error": "Not found."})


def dispatch_delete(h: Any, parsed: ParseResult, bridge: Any) -> None:
    path = unquote(parsed.path)
    for prefix, label, method_name in DELETE_INT_ROUTES:
        if path.startswith(prefix):
            try: item_id = int(path[len(prefix):].strip())
            except ValueError: h._json(400, {"error": f"{label} id must be an integer."}); return
            h._json(200, getattr(bridge, method_name)(item_id)); return
    if path.startswith("/api/world/anchors/"):
        raw_rest = parsed.path[len("/api/world/anchors/"):]
        if bad_enc(raw_rest): h._json(400, {"ok": False, "error": "Invalid anchor path."}); return
        parts = unquote(raw_rest).split("/")
        if len(parts) != 2: h._json(400, {"ok": False, "error": "Expected /api/world/anchors/<place>/<anchor_id>."}); return
        c, d = bridge.delete_world_anchor(parts[0], parts[1]); h._json(c, d); return
    h._json(404, {"error": "Not found."})
