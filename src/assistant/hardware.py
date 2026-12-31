"""Stdlib-only hardware probing, profile resolver, hysteresis, and read-only throttle guidance."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DEFAULT_VRAM_RESERVE_MIB = 700
MIN_VRAM_RESERVE_MIB = 256
MAX_VRAM_RESERVE_MIB = 4096
DEFAULT_HYSTERESIS_COOLDOWN_S = 60.0

HARDWARE_PROFILES = ("auto", "CPU-Only", "Lean", "Balanced", "Pro", "Hybrid")
_PROFILE_BY_LOWER = {p.lower(): p for p in HARDWARE_PROFILES}

_NVIDIA_QUERY_EXT = (
    "name,pstate,clocks.mem,memory.used,memory.total,temperature.gpu,"
    "clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown"
)
_NVIDIA_QUERY_BASIC = "pstate,clocks.mem,memory.used,memory.total,temperature.gpu"

_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "CPU-Only": {
        "llm": {"recommended_model": "qwen3.5:1.5b", "num_ctx": 2048, "keep_alive": "0", "device": "cpu"},
        "stt": "cpu",
        "tts": "cpu",
        "embedding": "cpu",
    },
    "Lean": {
        "llm": {"recommended_model": "qwen3.5:4b", "num_ctx": 4096, "keep_alive": "5m", "device": "gpu"},
        "stt": "cpu",
        "tts": "cpu",
        "embedding": "cpu",
    },
    "Balanced": {
        "llm": {"recommended_model": "qwen3.5:7b", "num_ctx": 8192, "keep_alive": "10m", "device": "gpu"},
        "stt": "cuda-int8",
        "tts": "cpu",
        "embedding": "cpu",
    },
    "Pro": {
        "llm": {"recommended_model": "qwen3.5:14b", "num_ctx": 16384, "keep_alive": "15m", "device": "gpu"},
        "stt": "cuda",
        "tts": "cuda",
        "embedding": "cuda",
    },
    "Hybrid": {
        "llm": {"recommended_model": "qwen3.5:32b", "num_ctx": 32768, "keep_alive": "30m", "device": "gpu+hybrid"},
        "stt": "cuda",
        "tts": "cuda",
        "embedding": "cuda",
    },
}

CmdRunner = Callable[[list[str]], tuple[int | None, str, str]]


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time host CPU, RAM, GPU, and power snapshot (stdlib-only fields)."""

    cpu_cores: int = 1
    ram_total_mib: int | None = None
    ram_available_mib: int | None = None
    gpu_detected: bool = False
    gpu_name: str | None = None
    vram_total_mib: int | None = None
    vram_used_mib: int | None = None
    vram_free_mib: int | None = None
    pstate: str | None = None
    mem_clock_mhz: int | None = None
    gpu_temp_c: int | None = None
    throttle_reasons: tuple[str, ...] = ()
    ac_online: bool | None = None
    platform_profile: str | None = None


def normalize_profile_override(raw: Any) -> str:
    """Normalize hardware profile override to a canonical value or 'auto'."""
    if not isinstance(raw, str):
        return "auto"
    return _PROFILE_BY_LOWER.get(raw.strip().lower(), "auto")


def clamp_vram_reserve(raw: Any, default: int = DEFAULT_VRAM_RESERVE_MIB) -> int:
    """Validate and clamp VRAM headroom reserve in MiB to [256, 4096]."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return max(MIN_VRAM_RESERVE_MIB, min(MAX_VRAM_RESERVE_MIB, raw))


def _parse_int_metric(raw: str) -> int | None:
    m = re.search(r"-?\d+(?:\.\d+)?", raw or "")
    return int(round(float(m.group(0)))) if m else None


def _default_run_cmd(cmd: list[str]) -> tuple[int | None, str, str]:
    try:
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=3, check=False)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def _read_meminfo(path: Path = Path("/proc/meminfo")) -> tuple[int | None, int | None]:
    total_mib = avail_mib = None
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = _parse_int_metric(line)
                total_mib = kb // 1024 if kb is not None else None
            elif line.startswith("MemAvailable:"):
                kb = _parse_int_metric(line)
                avail_mib = kb // 1024 if kb is not None else None
    except OSError:
        return None, None
    return total_mib, avail_mib


def read_linux_power_state(
    power_dir: Path = Path("/sys/class/power_supply"),
    profile_path: Path = Path("/sys/firmware/acpi/platform_profile"),
) -> tuple[bool | None, str | None]:
    """Read AC adapter status and ACPI platform_profile when available on Linux."""
    ac_online: bool | None = None
    if power_dir.is_dir():
        try:
            for entry in sorted(power_dir.iterdir()):
                type_file = entry / "type"
                online_file = entry / "online"
                if not online_file.is_file():
                    continue
                t_val = type_file.read_text(encoding="utf-8", errors="ignore").strip().lower() if type_file.is_file() else ""
                if t_val in {"mains", "ac"} or entry.name.upper().startswith(("AC", "ADP")):
                    raw_on = online_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw_on in {"0", "1"}:
                        ac_online = raw_on == "1"
                        break
        except OSError:
            pass
    platform_profile: str | None = None
    if profile_path.is_file():
        try:
            val = profile_path.read_text(encoding="utf-8", errors="ignore").strip().lower()
            platform_profile = val or None
        except OSError:
            pass
    return ac_online, platform_profile


def parse_nvidia_smi_line(line: str, *, extended: bool) -> dict[str, Any] | None:
    """Parse one CSV line from extended (9-col) or basic (5-col) nvidia-smi output."""
    cols = [c.strip() for c in (line or "").split(",")]
    if extended and len(cols) >= 9:
        name = cols[0] or None
        pstate = cols[1].upper() or None
        mem_clk = _parse_int_metric(cols[2])
        vram_used = _parse_int_metric(cols[3])
        vram_total = _parse_int_metric(cols[4])
        temp_c = _parse_int_metric(cols[5])
        reasons: list[str] = []
        for col_idx, flag in ((6, "sw_power_cap"), (7, "hw_thermal"), (8, "hw_power_brake")):
            if cols[col_idx].lower() == "active":
                reasons.append(flag)
    elif len(cols) >= 5:
        name = None
        pstate = cols[0].upper() or None
        mem_clk = _parse_int_metric(cols[1])
        vram_used = _parse_int_metric(cols[2])
        vram_total = _parse_int_metric(cols[3])
        temp_c = _parse_int_metric(cols[4])
        reasons = []
    else:
        return None
    vram_free = max(0, vram_total - vram_used) if (vram_total is not None and vram_used is not None) else None
    return {
        "gpu_detected": True,
        "gpu_name": name,
        "pstate": pstate,
        "mem_clock_mhz": mem_clk,
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_total,
        "vram_free_mib": vram_free,
        "gpu_temp_c": temp_c,
        "throttle_reasons": tuple(reasons),
    }


def probe_hardware(*, run_cmd: CmdRunner | None = None) -> HardwareSnapshot:
    """Probe CPU, RAM, GPU (nvidia-smi with basic fallback), and Linux power state."""
    runner = run_cmd or _default_run_cmd
    cpu_cores = os.cpu_count() or 1
    ram_total, ram_avail = _read_meminfo()
    ac_online, platform_profile = read_linux_power_state()

    gpu_info: dict[str, Any] | None = None
    rc, out, _err = runner(["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY_EXT}", "--format=csv,noheader"])
    if rc == 0 and out:
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        gpu_info = parse_nvidia_smi_line(first, extended=True)
    if gpu_info is None:
        rc2, out2, _err2 = runner(["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY_BASIC}", "--format=csv,noheader"])
        if rc2 == 0 and out2:
            first2 = next((ln.strip() for ln in out2.splitlines() if ln.strip()), "")
            gpu_info = parse_nvidia_smi_line(first2, extended=False)

    if gpu_info is None:
        return HardwareSnapshot(
            cpu_cores=cpu_cores,
            ram_total_mib=ram_total,
            ram_available_mib=ram_avail,
            ac_online=ac_online,
            platform_profile=platform_profile,
        )
    return HardwareSnapshot(
        cpu_cores=cpu_cores,
        ram_total_mib=ram_total,
        ram_available_mib=ram_avail,
        ac_online=ac_online,
        platform_profile=platform_profile,
        **gpu_info,
    )


def _pstate_num(pstate: str | None) -> int | None:
    m = re.match(r"^P(\d+)$", str(pstate or "").strip().upper())
    return int(m.group(1)) if m else None


def _is_boost_healthy(snapshot: HardwareSnapshot) -> bool:
    """Return True when laptop RTX GPU is operating normally in P0/P1 despite benign sw_power_cap."""
    pstate = (snapshot.pstate or "").upper()
    mem_clk = snapshot.mem_clock_mhz
    return (
        pstate in {"P0", "P1"}
        and (mem_clk is None or mem_clk > 1000)
        and (snapshot.gpu_temp_c is None or snapshot.gpu_temp_c < 80)
    )


def is_gpu_throttled(snapshot: HardwareSnapshot) -> bool:
    """Return True only on real thermal, hardware slowdown, power-brake, or P5 low-clock throttling."""
    if not snapshot.gpu_detected:
        return False
    reasons = set(snapshot.throttle_reasons or ())
    pstate = (snapshot.pstate or "").upper()
    pnum = _pstate_num(pstate)
    mem_clk = snapshot.mem_clock_mhz
    if (
        "hw_thermal" in reasons
        or "sw_thermal" in reasons
        or "hw_slowdown" in reasons
        or (snapshot.gpu_temp_c is not None and snapshot.gpu_temp_c >= 82)
    ):
        return True
    if "hw_power_brake" in reasons:
        return True
    if pstate == "P5" or (pstate != "P8" and pnum is not None and pnum >= 5):
        return True
    if pstate != "P8" and mem_clk is not None and mem_clk <= 1000:
        return True
    if "sw_power_cap" in reasons and not _is_boost_healthy(snapshot):
        return True
    return False


def build_throttle_guidance(snapshot: HardwareSnapshot) -> list[str]:
    """Return read-only, OS-safe throttle guidance (never suggests VBIOS flashing or unsafe overrides)."""
    if not snapshot.gpu_detected:
        return []
    reasons = set(snapshot.throttle_reasons or ())
    pstate = (snapshot.pstate or "").upper()
    pnum = _pstate_num(pstate)
    low_clk_active = pstate != "P8" and snapshot.mem_clock_mhz is not None and snapshot.mem_clock_mhz <= 1000
    p5_locked = pstate == "P5" or (pstate != "P8" and pnum is not None and pnum >= 5) or low_clk_active
    real_sw_cap = "sw_power_cap" in reasons and not _is_boost_healthy(snapshot)

    tips: list[str] = []
    if (
        "hw_thermal" in reasons
        or "sw_thermal" in reasons
        or "hw_slowdown" in reasons
        or (snapshot.gpu_temp_c is not None and snapshot.gpu_temp_c >= 82)
    ):
        temp_str = f"{snapshot.gpu_temp_c}C" if snapshot.gpu_temp_c is not None else "high"
        tips.append(f"GPU thermal slowdown active ({temp_str}) — improve cooling/airflow and clear vents.")
    if "hw_power_brake" in reasons or snapshot.ac_online is False:
        tips.append("Running on reduced power/battery — plug the AC adapter in firmly for full GPU clocks.")
    if real_sw_cap or p5_locked:
        prof = snapshot.platform_profile or "unknown"
        tips.append(
            f"GPU power cap or P5 low-clock detected (profile={prof}) — keep the AC charger connected, "
            "switch Linux platform_profile to 'performance' if available, and check nvidia-powerd status "
            "(reboot with charger plugged in if P5 stays locked)."
        )
    return tips


def _select_auto_tier(snapshot: HardwareSnapshot, usable_vram_mib: int) -> tuple[str, str]:
    if not snapshot.gpu_detected or snapshot.vram_total_mib is None:
        return "CPU-Only", "No NVIDIA GPU detected — using CPU-only defaults."
    total = snapshot.vram_total_mib
    if total < 2048:
        return "CPU-Only", f"Total VRAM ({total} MiB) is below 2048 MiB GPU floor."
    if usable_vram_mib < 1536:
        return "CPU-Only", f"Usable VRAM ({usable_vram_mib} MiB after reserve) is below 1536 MiB."
    if snapshot.ram_available_mib is not None and snapshot.ram_available_mib < 2048:
        return "CPU-Only", f"Low available RAM ({snapshot.ram_available_mib} MiB) — protecting system stability."
    if total <= 7168 or usable_vram_mib < 6144:
        return "Lean", f"{total} MiB VRAM ({usable_vram_mib} MiB usable) — LLM on GPU, STT/TTS/embeddings on CPU."
    if total <= 13312 or usable_vram_mib < 12288:
        return "Balanced", f"{total} MiB VRAM ({usable_vram_mib} MiB usable) — 7B–8B LLM + CUDA int8 STT."
    if total <= 25600 or usable_vram_mib < 22528:
        return "Pro", f"{total} MiB VRAM ({usable_vram_mib} MiB usable) — 12B–14B LLM with full CUDA voice stack."
    return "Hybrid", f"{total} MiB VRAM ({usable_vram_mib} MiB usable) — large local + optional hybrid escalation."


def own_vram_mib_from_ps(ps_info: dict[str, Any] | None) -> int:
    """Sum VRAM bytes held by Lumen's own loaded Ollama models from a ps() payload, in MiB."""
    if not isinstance(ps_info, dict) or not (ps_info.get("online") or ps_info.get("ollama_online")):
        return 0
    total_bytes = 0
    for m in ps_info.get("models") or ():
        if not isinstance(m, dict):
            continue
        raw = m.get("size_vram_bytes")
        if raw is None:
            raw = m.get("size_vram")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            total_bytes += raw
    return total_bytes // (1024 * 1024)


def resolve_hardware_profile(
    snapshot: HardwareSnapshot,
    *,
    override: str = "auto",
    safe_mode: bool = False,
    reserve_mib: int = DEFAULT_VRAM_RESERVE_MIB,
    own_vram_mib: int = 0,
) -> dict[str, Any]:
    """Resolve an explainable hardware profile dict with 700 MiB default VRAM headroom."""
    reserve = clamp_vram_reserve(reserve_mib)
    norm_override = normalize_profile_override(override)
    own_mib = max(0, int(own_vram_mib)) if not isinstance(own_vram_mib, bool) else 0
    free_mib = snapshot.vram_free_mib if snapshot.vram_free_mib is not None else 0
    if snapshot.gpu_detected:
        eff_free = free_mib + own_mib
        if snapshot.vram_total_mib is not None:
            eff_free = min(snapshot.vram_total_mib, eff_free)
        usable_vram = max(0, eff_free - reserve)
    else:
        eff_free = 0
        usable_vram = 0

    override_active = False
    if safe_mode:
        profile = "CPU-Only"
        reason = "Safe Mode enabled — forced CPU-Only defaults."
    elif norm_override != "auto":
        profile = norm_override
        override_active = True
        reason = f"Manual override set to {profile}."
    else:
        profile, reason = _select_auto_tier(snapshot, usable_vram)

    spec = _PROFILE_SPECS[profile]
    return {
        "profile": profile,
        "reason": reason,
        "override_active": override_active,
        "safe_mode": bool(safe_mode),
        "reserve_vram_mb": reserve,
        "own_vram_mb": own_mib,
        "effective_free_vram_mb": eff_free,
        "usable_vram_mb": usable_vram,
        "llm": dict(spec["llm"]),
        "stt": spec["stt"],
        "tts": spec["tts"],
        "embedding": spec["embedding"],
        "throttle_guidance": build_throttle_guidance(snapshot),
    }


class ProfileHysteresis:
    """Cooldown stabilizer preventing transient VRAM/power flickers from flapping profiles."""

    def __init__(self, cooldown_s: float = DEFAULT_HYSTERESIS_COOLDOWN_S) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._active: dict[str, Any] | None = None
        self._last_switch_t: float = 0.0

    def update(
        self,
        resolved: dict[str, Any],
        *,
        now: float | None = None,
        own_vram_mib: int | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(now)
        cur = dict(resolved)
        if own_vram_mib is not None and not isinstance(own_vram_mib, bool):
            cur["own_vram_mb"] = max(0, int(own_vram_mib))
        if self._active is None or cur.get("override_active") or cur.get("safe_mode"):
            self._active = cur
            self._last_switch_t = ts
            out = dict(self._active)
            out["hysteresis_hold"] = False
            out["pending_profile"] = None
            return out

        if cur["profile"] == self._active["profile"]:
            self._active = cur
            out = dict(self._active)
            out["hysteresis_hold"] = False
            out["pending_profile"] = None
            return out

        elapsed = ts - self._last_switch_t
        if elapsed < self.cooldown_s:
            held = dict(self._active)
            held["usable_vram_mb"] = cur.get("usable_vram_mb", held.get("usable_vram_mb", 0))
            held["own_vram_mb"] = cur.get("own_vram_mb", held.get("own_vram_mb", 0))
            held["effective_free_vram_mb"] = cur.get("effective_free_vram_mb", held.get("effective_free_vram_mb", 0))
            held["throttle_guidance"] = list(cur.get("throttle_guidance") or [])
            held["hysteresis_hold"] = True
            held["pending_profile"] = cur["profile"]
            return held

        self._active = cur
        self._last_switch_t = ts
        out = dict(self._active)
        out["hysteresis_hold"] = False
        out["pending_profile"] = None
        return out
