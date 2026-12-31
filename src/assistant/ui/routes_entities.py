"""Entity, avatar, media-preference, and asset upload route helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_AVATAR_EXTS = (".png", ".jpg", ".webp")


def avatar_file(self) -> Path | None:
    base = self.cfg.data_dir.resolve()
    for ext in _AVATAR_EXTS:
        cand = (self.cfg.data_dir / f"avatar{ext}").resolve()
        if cand.is_relative_to(base) and cand.is_file():
            return cand
    return None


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


def get_entity_micro_voice(self, entity_id: str, cue: str) -> tuple[int, bytes, str, str]:
    """Serve custom/cached micro-voice clip with X-Micro-Voice-Source ('custom' | 'tts')."""
    from assistant.voice.micro_voice import resolve_micro_voice_with_source
    try:
        ent = self.life.entities.get(entity_id) if hasattr(self, "life") and hasattr(self.life, "entities") else None
        return resolve_micro_voice_with_source(self.cfg, entity_id, cue, entity=ent)
    except ValueError as exc:
        return 400, str(exc).encode("utf-8"), "text/plain", ""
