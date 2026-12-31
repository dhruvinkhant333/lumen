"""World places, anchors, 3D view, scenes, and vision scan route helpers."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

from assistant.models.ollama_client import OllamaClient
from assistant.ui.routes_settings import _cfg_with

_SCENE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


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


def life_snapshot(self) -> dict[str, Any]:
    with self.lock:
        st = self.state
    return self.life.snapshot(st.lower())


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
