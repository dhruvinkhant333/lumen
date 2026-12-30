"""On-demand local desktop screen vision (Wayland spectacle + optional ffmpeg downscale)."""

from __future__ import annotations

import base64
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from assistant.actions.platform_adapters import (
    build_capture_cmd,
    capture_install_hint,
    detect_capture_adapter,
)
from assistant.models.ollama_client import OllamaClient

DEFAULT_VISION_PROMPT = "Describe what is on my screen and help me with it."
_DEFAULT_TIMEOUT_S = 10.0
_MAX_DELAY_MS = 5000
_MAX_IMAGE_BYTES = 12 * 1024 * 1024
_MAX_WIDTH_PX = 1024


def _clamp_delay_ms(delay_ms: Any) -> int:
    if isinstance(delay_ms, bool) or delay_ms is None:
        return 0
    try:
        val = int(delay_ms)
    except (TypeError, ValueError):
        return 0
    return max(0, min(_MAX_DELAY_MS, val))


def _clean_error(stderr: bytes | str | None, fallback: str) -> str:
    text = (stderr or b"").decode("utf-8", errors="replace") if isinstance(stderr, bytes) else str(stderr or "")
    flat = " ".join(text.split()).strip()
    return flat[:200] if flat else fallback


def _downscale_image(ffmpeg_bin: str, src_png: Path, dst_jpg: Path, timeout_s: float) -> bool:
    """Downscale src_png to max width 1024px preserving aspect ratio. Returns True on success."""
    cmd = [
        ffmpeg_bin,
        "-loglevel", "error",
        "-y",
        "-i", str(src_png),
        "-vf", f"scale='min({_MAX_WIDTH_PX},iw)':-2",
        "-frames:v", "1",
        "-q:v", "4",
        str(dst_jpg),
    ]
    try:
        proc = subprocess.run(cmd, shell=False, capture_output=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and dst_jpg.is_file() and 0 < dst_jpg.stat().st_size <= _MAX_IMAGE_BYTES


def capture_screen_base64(*, timeout_s: float = _DEFAULT_TIMEOUT_S, delay_ms: int = 0) -> dict[str, Any]:
    """Capture active screen on-demand into memory; zero screenshots are persisted to disk."""
    adapter = detect_capture_adapter(which_fn=shutil.which)
    if adapter is None:
        return {
            "ok": False,
            "error": capture_install_hint(),
            "code": "spectacle_missing",
        }
    d_ms = _clamp_delay_ms(delay_ms)
    cap_timeout_s = float(timeout_s) + (d_ms / 1000.0)
    tmp_dir = Path(tempfile.mkdtemp(prefix="aria_screen_vision_"))
    raw_png = tmp_dir / "capture.png"
    scaled_jpg = tmp_dir / "capture_1024.jpg"
    try:
        cmd, pre_sleep_s = build_capture_cmd(adapter, raw_png, delay_ms=d_ms)
        if pre_sleep_s > 0:
            time.sleep(pre_sleep_s)
        try:
            proc = subprocess.run(cmd, shell=False, capture_output=True, timeout=cap_timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Screen capture timed out after {int(cap_timeout_s)}s.", "code": "capture_timeout"}
        except OSError as exc:
            return {"ok": False, "error": f"Failed to run {adapter.name}: {exc}", "code": "capture_error"}

        if proc.returncode != 0:
            return {
                "ok": False,
                "error": _clean_error(proc.stderr, f"{adapter.name} exited with code {proc.returncode}."),
                "code": "capture_failed",
            }
        if not raw_png.is_file() or raw_png.stat().st_size <= 0:
            return {"ok": False, "error": "Screen capture produced an empty image.", "code": "empty_capture"}

        ffmpeg_bin = shutil.which("ffmpeg")
        chosen = raw_png
        mime = "image/png"
        downscaled = False
        if ffmpeg_bin and _downscale_image(ffmpeg_bin, raw_png, scaled_jpg, timeout_s):
            chosen = scaled_jpg
            mime = "image/jpeg"
            downscaled = True

        size = chosen.stat().st_size
        if size > _MAX_IMAGE_BYTES:
            return {"ok": False, "error": "Captured screen image is too large to analyze.", "code": "image_too_large"}

        img_bytes = chosen.read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")
        return {
            "ok": True,
            "image_b64": b64,
            "mime": mime,
            "bytes": len(img_bytes),
            "downscaled": downscaled,
            "adapter": adapter.name,
        }
    finally:
        for path in (scaled_jpg, raw_png):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


capture_screen_b64 = capture_screen_base64


def ask_screen_vision(
    prompt: str,
    client: OllamaClient,
    *,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    delay_ms: int = 0,
) -> dict[str, Any]:
    """Capture screen once on-demand and ask the local Ollama vision model with think=False."""
    t0 = time.monotonic()
    clean_prompt = " ".join(str(prompt or "").split()).strip() or DEFAULT_VISION_PROMPT
    cap = capture_screen_base64(timeout_s=timeout_s, delay_ms=delay_ms)
    if not cap.get("ok"):
        return {
            "ok": False,
            "error": str(cap.get("error") or "Screen capture failed."),
            "code": str(cap.get("code") or "capture_failed"),
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    messages: list[dict[str, Any]] = [{"role": "user", "content": clean_prompt}]
    res = client.chat(messages, think=False, images=[cap["image_b64"]])
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if not res.ok:
        return {
            "ok": False,
            "error": str(res.error or "Local vision model request failed."),
            "code": "ollama_error",
            "model": str(res.model or getattr(client, "model", "")),
            "elapsed_ms": elapsed_ms,
        }
    reply = str(res.content or "").strip()
    return {
        "ok": True,
        "reply": reply,
        "model": str(res.model or getattr(client, "model", "")),
        "elapsed_ms": elapsed_ms,
        "downscaled": bool(cap.get("downscaled")),
        "image_bytes": int(cap.get("bytes") or 0),
    }
