"""Pluggable Linux screen-capture and audio backend adapters (pure Python stdlib)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

WhichFn = Callable[[str], str | None]

CAPTURE_ADAPTER_ORDER: tuple[str, ...] = (
    "spectacle",
    "gnome-screenshot",
    "grim",
    "scrot",
)
AUDIO_BACKEND_ORDER: tuple[str, ...] = ("pipewire", "pulseaudio", "alsa")

_RECORD_PROBES: tuple[tuple[str, str], ...] = (
    ("pipewire", "pw-record"),
    ("pulseaudio", "parec"),
    ("alsa", "arecord"),
)
_PLAY_PROBES: tuple[tuple[str, str], ...] = (
    ("pipewire", "pw-play"),
    ("pulseaudio", "paplay"),
    ("alsa", "aplay"),
)


@dataclass(frozen=True)
class ToolAdapter:
    """Detected CLI adapter binary for a Linux desktop subsystem."""

    backend: str
    name: str
    binary: str


def capture_install_hint() -> str:
    """Return actionable install instructions for supported Linux screenshot tools."""
    return (
        "No supported Linux screen-capture tool found on PATH "
        "(tried: spectacle, gnome-screenshot, grim, scrot). "
        "Install one, e.g. 'sudo dnf install spectacle' (KDE/Fedora), "
        "'sudo dnf install gnome-screenshot' (GNOME), "
        "'sudo dnf install grim' (wlroots/Sway/Hyprland), or "
        "'sudo dnf install scrot' (X11)."
    )


def detect_capture_adapter(*, which_fn: WhichFn = shutil.which) -> ToolAdapter | None:
    """Probe Linux screenshot tools in order: spectacle -> gnome-screenshot -> grim -> scrot."""
    for name in CAPTURE_ADAPTER_ORDER:
        found = which_fn(name)
        if found:
            return ToolAdapter(backend=name, name=name, binary=found)
    return None


def build_capture_cmd(adapter: ToolAdapter, out_path: Path, *, delay_ms: int = 0) -> tuple[list[str], float]:
    """Build shell=False capture command and return (argv, pre_sleep_s)."""
    d_ms = max(0, int(delay_ms or 0))
    if adapter.name == "spectacle":
        cmd = [adapter.binary, "-b", "-n", "-f"]
        if d_ms > 0:
            cmd.extend(["-d", str(d_ms)])
        cmd.extend(["-o", str(out_path)])
        return cmd, 0.0
    if adapter.name == "gnome-screenshot":
        cmd = [adapter.binary]
        if d_ms > 0:
            cmd.extend(["-d", str(max(1, round(d_ms / 1000)))])
        cmd.extend(["-f", str(out_path)])
        return cmd, 0.0
    if adapter.name == "grim":
        return [adapter.binary, str(out_path)], (d_ms / 1000.0 if d_ms > 0 else 0.0)
    if adapter.name == "scrot":
        cmd = [adapter.binary]
        if d_ms > 0:
            cmd.extend(["-d", str(max(1, round(d_ms / 1000)))])
        cmd.append(str(out_path))
        return cmd, 0.0
    raise ValueError(f"Unsupported capture adapter: {adapter.name}")


def detect_audio_record_adapter(*, which_fn: WhichFn = shutil.which) -> ToolAdapter | None:
    """Probe Linux audio capture tools: PipeWire (pw-record) -> PulseAudio (parec) -> ALSA (arecord)."""
    for backend, name in _RECORD_PROBES:
        found = which_fn(name)
        if found:
            return ToolAdapter(backend=backend, name=name, binary=found)
    return None


def detect_audio_play_adapter(*, which_fn: WhichFn = shutil.which) -> ToolAdapter | None:
    """Probe Linux audio playback tools: PipeWire (pw-play) -> PulseAudio (paplay) -> ALSA (aplay)."""
    for backend, name in _PLAY_PROBES:
        found = which_fn(name)
        if found:
            return ToolAdapter(backend=backend, name=name, binary=found)
    return None


def detect_audio_backend(*, which_fn: WhichFn = shutil.which) -> dict[str, str | None]:
    """Return summary of detected Linux audio backend and CLI tools."""
    rec = detect_audio_record_adapter(which_fn=which_fn)
    play = detect_audio_play_adapter(which_fn=which_fn)
    stream_bin = which_fn("pw-cat")
    backend = "none"
    if rec and play and rec.backend == play.backend:
        backend = rec.backend
    elif rec:
        backend = rec.backend
    elif play:
        backend = play.backend
    return {
        "backend": backend,
        "record_tool": rec.name if rec else None,
        "play_tool": play.name if play else None,
        "stream_tool": "pw-cat" if stream_bin else None,
    }


def build_record_cmd(
    adapter: ToolAdapter,
    out_path: Path,
    *,
    rate: int = 16000,
    channels: int = 1,
) -> list[str]:
    """Build shell=False s16 WAV recording command for the selected audio adapter."""
    if adapter.name == "pw-record":
        return [adapter.binary, "--rate", str(rate), "--channels", str(channels), "--format", "s16", str(out_path)]
    if adapter.name == "parec":
        return [adapter.binary, "--format=s16le", f"--rate={rate}", f"--channels={channels}", "--file-format=wav", str(out_path)]
    if adapter.name == "arecord":
        return [adapter.binary, "-q", "-f", "S16_LE", "-r", str(rate), "-c", str(channels), "-t", "wav", str(out_path)]
    raise ValueError(f"Unsupported audio record adapter: {adapter.name}")


def build_play_cmd(adapter: ToolAdapter, wav_path: Path) -> list[str]:
    """Build shell=False WAV playback command for the selected audio adapter."""
    if adapter.name in {"pw-play", "paplay"}:
        return [adapter.binary, str(wav_path)]
    if adapter.name == "aplay":
        return [adapter.binary, "-q", str(wav_path)]
    raise ValueError(f"Unsupported audio play adapter: {adapter.name}")
