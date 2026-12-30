"""CPU-only ONNX Silero VAD wrapper, speech hysteresis, and read-only PipeWire AEC probe."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import importlib
import importlib.util
import math
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

from assistant.actions.platform_adapters import detect_audio_record_adapter
from assistant.config import clamp_vad_min_speech_ms, clamp_vad_threshold, normalize_barge_in_mode

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_SAMPLES = 512  # 32 ms at 16 kHz
DEFAULT_FRAME_MS = 32
DEFAULT_VAD_MODEL_REL = "models/voice/silero_vad.onnx"
DEFAULT_COOLDOWN_MS = 700
_PIPEWIRE_ECHO_CANCEL_PATHS = (
    "/usr/lib64/pipewire-0.3/libpipewire-module-echo-cancel.so",
    "/usr/lib/x86_64-linux-gnu/pipewire-0.3/libpipewire-module-echo-cancel.so",
    "/usr/lib/pipewire-0.3/libpipewire-module-echo-cancel.so",
)


def pcm16_to_float_samples(pcm_bytes: bytes) -> list[float]:
    """Decode signed 16-bit LE PCM bytes into normalized float samples in [-1.0, 1.0]."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return []
    samples = array("h")
    samples.frombytes(pcm_bytes[:usable])
    return [s / 32768.0 for s in samples]


def _clamp_prob(val: Any) -> float:
    """Extract a scalar float probability clamped to [0.0, 1.0]."""
    while isinstance(val, (list, tuple)) and len(val) > 0:
        val = val[0]
    if hasattr(val, "item") and callable(val.item):
        try:
            val = val.item()
        except Exception:
            pass
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return max(0.0, min(1.0, num))


class EnergyVadFallback:
    """Pure-stdlib RMS energy VAD fallback when onnxruntime or silero_vad.onnx is absent."""

    backend = "energy_fallback"

    def __init__(self, *, speech_rms_mid: float = 0.035, steepness: float = 90.0) -> None:
        self.speech_rms_mid = max(0.001, float(speech_rms_mid))
        self.steepness = max(1.0, float(steepness))

    def reset(self) -> None:
        """No recurrent state to reset."""

    def speech_probability(self, pcm_bytes: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> float:
        _ = sample_rate
        samples = pcm16_to_float_samples(pcm_bytes)
        if not samples:
            return 0.0
        rms = math.sqrt(sum(s * s for s in samples) / len(samples))
        if rms < 0.002:
            return 0.0
        z = max(-20.0, min(20.0, (rms - self.speech_rms_mid) * self.steepness))
        return max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-z))))


class SileroOnnxVad:
    """Lightweight CPU-only Silero VAD wrapper with clean pure-stdlib RMS fallback."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        session: Any = None,
        ort_module: Any = None,
    ) -> None:
        self.sample_rate = int(sample_rate) if int(sample_rate) in (8000, 16000) else DEFAULT_SAMPLE_RATE
        self.model_path = Path(model_path) if model_path is not None else None
        self._lock = threading.Lock()
        self._fallback = EnergyVadFallback()
        self._session: Any = None
        self._input_names: tuple[str, ...] = ()
        self._state: Any = None
        self._h: Any = None
        self._c: Any = None
        self.backend = "energy_fallback"
        self.fallback_reason: str | None = None

        if session is not None:
            self._attach_session(session)
            return
        if self.model_path is None or not self.model_path.is_file():
            self.fallback_reason = "model_missing"
            return
        try:
            ort = ort_module if ort_module is not None else importlib.import_module("onnxruntime")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            if hasattr(opts, "inter_op_num_threads"):
                opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._attach_session(sess)
        except Exception as exc:
            self._session = None
            self.backend = "energy_fallback"
            self.fallback_reason = f"onnx_unavailable:{type(exc).__name__}"

    def _attach_session(self, session: Any) -> None:
        self._session = session
        self.backend = "silero_onnx"
        self.fallback_reason = None
        try:
            self._input_names = tuple(inp.name for inp in session.get_inputs())
        except Exception:
            self._input_names = ("input", "sr")
        self.reset()

    def _zeros(self, shape: tuple[int, ...]) -> Any:
        try:
            np = importlib.import_module("numpy")
            return np.zeros(shape, dtype=np.float32)
        except Exception:
            if len(shape) == 3:
                return [[[0.0] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])]
            return [[0.0] * shape[1] for _ in range(shape[0])]

    def _to_f32_batch(self, floats: list[float]) -> Any:
        try:
            np = importlib.import_module("numpy")
            return np.asarray([floats], dtype=np.float32)
        except Exception:
            return [floats]

    def _to_sr_scalar(self, sr: int) -> Any:
        try:
            np = importlib.import_module("numpy")
            return np.asarray(sr, dtype=np.int64)
        except Exception:
            return sr

    def reset(self) -> None:
        """Reset recurrent Silero state tensors."""
        with self._lock:
            self._state = self._zeros((2, 1, 128))
            self._h = self._zeros((2, 1, 64))
            self._c = self._zeros((2, 1, 64))

    def speech_probability(self, pcm_bytes: bytes, sample_rate: int | None = None) -> float:
        sr = int(sample_rate or self.sample_rate)
        if self._session is None:
            return self._fallback.speech_probability(pcm_bytes, sample_rate=sr)
        floats = pcm16_to_float_samples(pcm_bytes)
        if not floats:
            return 0.0
        target = DEFAULT_FRAME_SAMPLES if sr == 16000 else 256
        if len(floats) < target:
            floats = floats + [0.0] * (target - len(floats))
        elif len(floats) > target:
            floats = floats[:target]
        with self._lock:
            feed: dict[str, Any] = {"input": self._to_f32_batch(floats)}
            if "sr" in self._input_names:
                feed["sr"] = self._to_sr_scalar(sr)
            if "state" in self._input_names:
                feed["state"] = self._state
            elif "h" in self._input_names and "c" in self._input_names:
                feed["h"] = self._h
                feed["c"] = self._c
            try:
                outputs = self._session.run(None, feed)
            except Exception as exc:
                self.fallback_reason = f"onnx_runtime_error:{type(exc).__name__}"
                return self._fallback.speech_probability(pcm_bytes, sample_rate=sr)
            if not outputs:
                return 0.0
            if "state" in self._input_names and len(outputs) >= 2:
                self._state = outputs[1]
            elif "h" in self._input_names and "c" in self._input_names and len(outputs) >= 3:
                self._h, self._c = outputs[1], outputs[2]
            return _clamp_prob(outputs[0])

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device": "cpu",
            "model_path": str(self.model_path) if self.model_path else None,
            "model_exists": bool(self.model_path and self.model_path.is_file()),
            "onnxruntime_available": importlib.util.find_spec("onnxruntime") is not None,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class BargeInDecision:
    """Result emitted by BargeInHysteresis for a single audio frame."""

    trigger_interrupt: bool
    is_speech: bool
    speech_ms: float
    probability: float
    in_cooldown: bool


class BargeInHysteresis:
    """Sustained-speech hysteresis filter preventing brief noise clicks from triggering barge-in."""

    def __init__(
        self,
        *,
        threshold: float = 0.55,
        min_speech_ms: int = 180,
        frame_ms: int = DEFAULT_FRAME_MS,
        cooldown_ms: int = DEFAULT_COOLDOWN_MS,
    ) -> None:
        self.threshold = clamp_vad_threshold(threshold)
        self.min_speech_ms = clamp_vad_min_speech_ms(min_speech_ms)
        self.frame_ms = max(1, int(frame_ms))
        self.cooldown_ms = max(0, int(cooldown_ms))
        self._speech_ms = 0.0
        self._elapsed_ms = 0.0
        self._cooldown_until_ms = 0.0

    def reset(self) -> None:
        """Clear accumulated speech duration and cooldown state."""
        self._speech_ms = 0.0
        self._elapsed_ms = 0.0
        self._cooldown_until_ms = 0.0

    def process(
        self,
        probability: float,
        *,
        frame_ms: float | None = None,
        now_ms: float | None = None,
    ) -> BargeInDecision:
        prob = _clamp_prob(probability)
        step = max(0.0, float(self.frame_ms if frame_ms is None else frame_ms))
        t_ms = float(now_ms) if now_ms is not None else (self._elapsed_ms + step)
        self._elapsed_ms = t_ms
        if t_ms < self._cooldown_until_ms:
            self._speech_ms = 0.0
            return BargeInDecision(False, prob >= self.threshold, 0.0, prob, True)
        if prob >= self.threshold:
            self._speech_ms += step
            if self._speech_ms >= self.min_speech_ms:
                held_ms = self._speech_ms
                self._speech_ms = 0.0
                self._cooldown_until_ms = t_ms + self.cooldown_ms
                return BargeInDecision(True, True, held_ms, prob, False)
            return BargeInDecision(False, True, self._speech_ms, prob, False)
        self._speech_ms = 0.0
        return BargeInDecision(False, False, 0.0, prob, False)


def evaluate_barge_in_gate(cfg: Any) -> dict[str, Any]:
    """Return effective voice barge-in enablement after applying feature-flag safety gates."""
    configured = bool(getattr(cfg, "voice_barge_in_enabled", False))
    mode = normalize_barge_in_mode(getattr(cfg, "voice_barge_in_mode", "headphone"))
    aec_exp = bool(getattr(cfg, "voice_speaker_aec_experimental", False))
    threshold = clamp_vad_threshold(getattr(cfg, "voice_vad_threshold", 0.55))
    min_speech_ms = clamp_vad_min_speech_ms(getattr(cfg, "voice_vad_min_speech_ms", 180))
    if not configured:
        return {
            "enabled": False, "configured_enabled": False, "mode": mode,
            "speaker_aec_experimental": aec_exp, "blocked_reason": "disabled",
            "warning": None, "threshold": threshold, "min_speech_ms": min_speech_ms,
        }
    if mode == "speaker_experimental" and not aec_exp:
        return {
            "enabled": False, "configured_enabled": True, "mode": mode,
            "speaker_aec_experimental": False, "blocked_reason": "speaker_aec_experimental_required",
            "warning": "speaker_experimental barge-in blocked: enable voice_speaker_aec_experimental to opt in.",
            "threshold": threshold, "min_speech_ms": min_speech_ms,
        }
    return {
        "enabled": True, "configured_enabled": True, "mode": mode,
        "speaker_aec_experimental": aec_exp, "blocked_reason": None,
        "warning": None, "threshold": threshold, "min_speech_ms": min_speech_ms,
    }


def detect_pipewire_aec(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
    module_paths: Iterable[str | Path] = _PIPEWIRE_ECHO_CANCEL_PATHS,
) -> dict[str, Any]:
    """Read-only probe for PipeWire echo-cancel module/node availability (never mutates routing)."""
    module_installed = any(Path(p).is_file() for p in module_paths)
    pactl = which_fn("pactl")
    pw_cli = which_fn("pw-cli")
    module_loaded = False
    active_node = False

    def _run_text(cmd: list[str]) -> str:
        try:
            proc = run_fn(cmd, shell=False, capture_output=True, text=True, timeout=2.0, check=False)
            if getattr(proc, "returncode", 1) == 0:
                return str(getattr(proc, "stdout", "") or "").lower()
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        return ""

    if pactl:
        mods = _run_text([pactl, "list", "modules", "short"])
        if "echo-cancel" in mods or "echo_cancel" in mods:
            module_loaded = True
        srcs = _run_text([pactl, "list", "short", "sources"])
        if "echo-cancel" in srcs or "echo_cancel" in srcs:
            active_node = True
    if pw_cli and not (module_loaded and active_node):
        out = _run_text([pw_cli, "ls", "Node"])
        if "echo-cancel" in out or "echo_cancel" in out:
            active_node = True
    available = bool(module_installed or module_loaded or active_node)
    parts = []
    if active_node:
        parts.append("active node")
    if module_loaded:
        parts.append("module loaded")
    if module_installed:
        parts.append("module installed")
    detail = ", ".join(parts) if parts else "echo-cancel module/node not detected"
    return {
        "available": available,
        "module_installed": module_installed,
        "module_loaded": module_loaded,
        "active_node": active_node,
        "tools": {"pactl": bool(pactl), "pw-cli": bool(pw_cli)},
        "detail": detail,
    }


def _build_raw_mic_cmd(which_fn: Callable[[str], str | None] = shutil.which) -> list[str] | None:
    adapter = detect_audio_record_adapter(which_fn=which_fn)
    if adapter is None:
        return None
    if adapter.name == "pw-record":
        return [adapter.path, "--rate", str(DEFAULT_SAMPLE_RATE), "--channels", "1", "--format", "s16", "-"]
    if adapter.name == "parec":
        return [adapter.path, "--rate=16000", "--channels=1", "--format=s16le", "--raw"]
    if adapter.name == "arecord":
        return [adapter.path, "-q", "-f", "S16_LE", "-r", str(DEFAULT_SAMPLE_RATE), "-c", "1", "-t", "raw", "-"]
    return None


class BargeInMonitor:
    """Background CPU-only VAD monitor that fires on_barge_in once sustained speech is detected."""

    def __init__(
        self,
        vad: SileroOnnxVad,
        hysteresis: BargeInHysteresis,
        on_barge_in: Callable[[BargeInDecision], None],
        *,
        frame_iter: Iterable[bytes] | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_samples: int = DEFAULT_FRAME_SAMPLES,
    ) -> None:
        self.vad = vad
        self.hysteresis = hysteresis
        self.on_barge_in = on_barge_in
        self._frame_iter = frame_iter
        self.sample_rate = int(sample_rate)
        self.frame_bytes = max(2, int(frame_samples) * 2)
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if self._frame_iter is None and _build_raw_mic_cmd() is None:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="vad-barge-in", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=0.3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def _iter_mic_frames(self) -> Iterable[bytes]:
        cmd = _build_raw_mic_cmd()
        if cmd is None:
            return
        try:
            proc = subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError:
            return
        self._proc = proc
        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set():
                chunk = proc.stdout.read(self.frame_bytes)
                if not chunk:
                    break
                yield chunk
        finally:
            self._proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass

    def _run(self) -> None:
        frames = self._frame_iter if self._frame_iter is not None else self._iter_mic_frames()
        for pcm in frames:
            if self._stop_event.is_set():
                break
            if not pcm:
                continue
            prob = self.vad.speech_probability(pcm, sample_rate=self.sample_rate)
            decision = self.hysteresis.process(prob)
            if decision.trigger_interrupt:
                self._stop_event.set()
                try:
                    self.on_barge_in(decision)
                except Exception:
                    pass
                break
