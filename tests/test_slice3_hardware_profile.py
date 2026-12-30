"""Slice 3 unit tests: hardware profile resolver, hysteresis, Safe Mode, throttle guidance & health/doctor integration."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.actions.tools import get_system_health  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.hardware import (  # noqa: E402
    HardwareSnapshot,
    ProfileHysteresis,
    build_throttle_guidance,
    clamp_vram_reserve,
    normalize_profile_override,
    parse_nvidia_smi_line,
    probe_hardware,
    resolve_hardware_profile,
)
from assistant.ui.server import create_server  # noqa: E402


def _snap(
    *,
    gpu: bool = True,
    total: int | None = 5825,
    free: int | None = 4959,
    ram_avail: int | None = 8192,
    pstate: str = "P0",
    mem_clk: int = 6000,
    temp_c: int = 55,
    reasons: tuple[str, ...] = (),
    ac_online: bool | None = True,
    platform_profile: str | None = "performance",
) -> HardwareSnapshot:
    used = (total - free) if (total is not None and free is not None) else None
    return HardwareSnapshot(
        cpu_cores=8,
        ram_total_mib=16384,
        ram_available_mib=ram_avail,
        gpu_detected=gpu,
        gpu_name="Test GPU" if gpu else None,
        vram_total_mib=total if gpu else None,
        vram_used_mib=used if gpu else None,
        vram_free_mib=free if gpu else None,
        pstate=pstate if gpu else None,
        mem_clock_mhz=mem_clk if gpu else None,
        gpu_temp_c=temp_c if gpu else None,
        throttle_reasons=reasons,
        ac_online=ac_online,
        platform_profile=platform_profile,
    )


class Slice3HardwareConfigTests(unittest.TestCase):
    def test_config_defaults_validation_and_json_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(workspace_root=root)
            self.assertEqual(cfg.hardware_profile_override, "auto")
            self.assertFalse(cfg.hardware_safe_mode)
            self.assertFalse(cfg.hardware_auto_apply)
            self.assertEqual(cfg.hardware_vram_reserve_mib, 700)

            (root / "companion.json").write_text(
                json.dumps({
                    "hardware": {
                        "profile_override": "lean",
                        "safe_mode": True,
                        "auto_apply": False,
                        "vram_reserve_mib": 1024,
                    }
                }),
                encoding="utf-8",
            )
            cfg2 = Config(workspace_root=root)
            self.assertEqual(cfg2.hardware_profile_override, "Lean")
            self.assertTrue(cfg2.hardware_safe_mode)
            self.assertFalse(cfg2.hardware_auto_apply)
            self.assertEqual(cfg2.hardware_vram_reserve_mib, 1024)

            (root / "data").mkdir()
            (root / "data" / "companion.json").write_text(
                json.dumps({"hardware": {"profile_override": "bogus", "vram_reserve_mib": 99999}}),
                encoding="utf-8",
            )
            cfg3 = Config(workspace_root=root)
            self.assertEqual(cfg3.hardware_profile_override, "auto")
            self.assertEqual(cfg3.hardware_vram_reserve_mib, 4096)
            self.assertEqual(normalize_profile_override("PRO"), "Pro")
            self.assertEqual(normalize_profile_override(123), "auto")
            self.assertEqual(clamp_vram_reserve(10), 256)
            self.assertEqual(clamp_vram_reserve(True), 700)


class Slice3ResolverAndHysteresisTests(unittest.TestCase):
    def test_tier_mapping_across_gpu_classes_and_low_free_guards(self) -> None:
        # (a) CPU-only
        p_cpu = resolve_hardware_profile(_snap(gpu=False))
        self.assertEqual(p_cpu["profile"], "CPU-Only")
        self.assertEqual(p_cpu["llm"]["num_ctx"], 2048)
        self.assertEqual(p_cpu["llm"]["keep_alive"], "0")
        self.assertEqual((p_cpu["stt"], p_cpu["tts"], p_cpu["embedding"]), ("cpu", "cpu", "cpu"))

        # (a) 4 GB class
        p_4g = resolve_hardware_profile(_snap(total=4096, free=3600))
        self.assertEqual(p_4g["profile"], "Lean")
        self.assertEqual(p_4g["usable_vram_mb"], 2900)

        # (a, c) RTX 3050 6 GB class (5825 total / 4959 free) -> Lean, STT/TTS/embeddings strictly CPU
        p_3050 = resolve_hardware_profile(_snap(total=5825, free=4959))
        self.assertEqual(p_3050["profile"], "Lean")
        self.assertEqual(p_3050["reserve_vram_mb"], 700)
        self.assertEqual(p_3050["usable_vram_mb"], 4259)
        self.assertEqual(p_3050["llm"]["recommended_model"], "qwen3.5:4b")
        self.assertEqual(p_3050["llm"]["num_ctx"], 4096)
        self.assertEqual(p_3050["llm"]["keep_alive"], "5m")
        self.assertEqual((p_3050["stt"], p_3050["tts"], p_3050["embedding"]), ("cpu", "cpu", "cpu"))

        # (a) 12 GB class -> Balanced
        p_12g = resolve_hardware_profile(_snap(total=12288, free=11000))
        self.assertEqual(p_12g["profile"], "Balanced")
        self.assertEqual(p_12g["llm"]["num_ctx"], 8192)
        self.assertEqual(p_12g["stt"], "cuda-int8")
        self.assertEqual((p_12g["tts"], p_12g["embedding"]), ("cpu", "cpu"))
        self.assertNotIn("70b", p_12g["llm"]["recommended_model"].lower())

        # (a) 24 GB class -> Pro (never 70B)
        p_24g = resolve_hardware_profile(_snap(total=24576, free=23000))
        self.assertEqual(p_24g["profile"], "Pro")
        self.assertEqual(p_24g["llm"]["num_ctx"], 16384)
        self.assertEqual((p_24g["stt"], p_24g["tts"], p_24g["embedding"]), ("cuda", "cuda", "cuda"))
        self.assertNotIn("70b", p_24g["llm"]["recommended_model"].lower())

        # (a) >24 GB class -> Hybrid
        p_big = resolve_hardware_profile(_snap(total=49152, free=45000))
        self.assertEqual(p_big["profile"], "Hybrid")
        self.assertEqual(p_big["llm"]["num_ctx"], 32768)

        # (b) Large total VRAM but low free VRAM / RAM prevents over-allocation
        self.assertEqual(resolve_hardware_profile(_snap(total=24576, free=1500))["profile"], "CPU-Only")
        self.assertEqual(resolve_hardware_profile(_snap(total=24576, free=5000))["profile"], "Lean")
        self.assertEqual(resolve_hardware_profile(_snap(total=12288, free=11000, ram_avail=1024))["profile"], "CPU-Only")

        # Own Ollama model VRAM credit keeps RTX 3050 Lean while external load downgrades to CPU-Only
        own_loaded = resolve_hardware_profile(_snap(total=5825, free=1300), own_vram_mib=3600)
        self.assertEqual(own_loaded["profile"], "Lean")
        self.assertEqual(own_loaded["own_vram_mb"], 3600)
        self.assertEqual(own_loaded["effective_free_vram_mb"], 4900)
        self.assertEqual(own_loaded["usable_vram_mb"], 4200)
        # Capped at vram_total_mib
        capped = resolve_hardware_profile(_snap(total=5825, free=3000), own_vram_mib=9000)
        self.assertEqual(capped["effective_free_vram_mb"], 5825)
        ext_load = resolve_hardware_profile(_snap(total=5825, free=1300), own_vram_mib=0)
        self.assertEqual(ext_load["profile"], "CPU-Only")
        self.assertEqual(ext_load["usable_vram_mb"], 600)

    def test_override_safe_mode_and_hysteresis(self) -> None:
        hyst = ProfileHysteresis(cooldown_s=60.0)
        lean = resolve_hardware_profile(_snap(total=5825, free=4959))
        cpu = resolve_hardware_profile(_snap(total=5825, free=1200))

        r0 = hyst.update(lean, now=100.0)
        self.assertEqual(r0["profile"], "Lean")
        self.assertFalse(r0["hysteresis_hold"])

        # Transient dip within cooldown -> held on Lean
        r1 = hyst.update(cpu, now=120.0)
        self.assertEqual(r1["profile"], "Lean")
        self.assertTrue(r1["hysteresis_hold"])
        self.assertEqual(r1["pending_profile"], "CPU-Only")
        self.assertEqual(r1["usable_vram_mb"], 500)

        # Safe Mode bypasses cooldown immediately
        safe = resolve_hardware_profile(_snap(total=24576, free=22000), safe_mode=True)
        r2 = hyst.update(safe, now=125.0)
        self.assertEqual(r2["profile"], "CPU-Only")
        self.assertTrue(r2["safe_mode"])
        self.assertFalse(r2["hysteresis_hold"])

        # Manual override bypasses cooldown immediately
        ovr = resolve_hardware_profile(_snap(gpu=False), override="Hybrid")
        r3 = hyst.update(ovr, now=130.0)
        self.assertEqual(r3["profile"], "Hybrid")
        self.assertTrue(r3["override_active"])
        self.assertFalse(r3["hysteresis_hold"])

        # Auto transition after cooldown elapsed
        r4 = hyst.update(lean, now=200.0)
        self.assertEqual(r4["profile"], "Lean")
        self.assertFalse(r4["hysteresis_hold"])

    def test_nvidia_parser_fallback_and_throttle_guidance(self) -> None:
        ext_line = "NVIDIA GeForce RTX 3050 6GB Laptop GPU, P5, 810 MHz, 1200 MiB, 6144 MiB, 87, Active, Active, Active"
        parsed = parse_nvidia_smi_line(ext_line, extended=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["vram_free_mib"], 4944)
        self.assertEqual(parsed["throttle_reasons"], ("sw_power_cap", "hw_thermal", "hw_power_brake"))

        # Probe falls back to 5-col basic query if extended fails
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str]):
            calls.append(cmd)
            if "clocks_event_reasons" in " ".join(cmd):
                return 2, "", "Field not valid"
            return 0, "P5, 810 MHz, 1000 MiB, 6144 MiB, 62", ""

        snap = probe_hardware(run_cmd=fake_runner)
        self.assertEqual(len(calls), 2)
        self.assertTrue(snap.gpu_detected)
        self.assertEqual(snap.vram_free_mib, 5144)

        tips = build_throttle_guidance(
            _snap(pstate="P5", mem_clk=810, temp_c=88, reasons=("sw_power_cap", "hw_thermal", "hw_power_brake"), ac_online=False, platform_profile="balanced")
        )
        joined = " ".join(tips).lower()
        self.assertIn("cooling", joined)
        self.assertIn("ac adapter", joined)
        self.assertIn("nvidia-powerd", joined)
        self.assertIn("platform_profile", joined)
        for forbidden in ("vbios", "flash", "nvflash", "unsigned", "overvolt"):
            self.assertNotIn(forbidden, joined)


class Slice3HealthAndDoctorIntegrationTests(unittest.TestCase):
    def test_health_endpoint_and_doctor_json_include_hardware_profile(self) -> None:
        def fake_run(cmd, cwd=None):
            if cmd[0] == "free":
                return 0, "              total used free\nMem:          16000 6000 10000", ""
            if cmd[0] == "df":
                return 0, "Filesystem Size Used Avail Use% Mounted on\n/dev/nvme0n1 200G 100G 100G 50% /home", ""
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 3050 6GB Laptop GPU, P8, 405 MHz, 866 MiB, 5825 MiB, 50, Not Active, Not Active, Not Active", ""
            return None, "", "n/a"

        class _MockLLM:
            def ps(self, timeout_s: float = 1.0):
                return {"ok": True, "online": True, "loaded": False, "models": [], "error": None}

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            with patch("assistant.actions.tools._run_cmd", side_effect=fake_run):
                h = get_system_health(cfg)
                self.assertEqual(h["gpu"]["vram_free_mb"], 4959)
                self.assertEqual(h["gpu"]["throttle_reasons"], [])

                srv = create_server(cfg, port=0, client=_MockLLM())
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system/health", timeout=3) as r:
                        payload = json.loads(r.read().decode("utf-8"))
                    hp = payload["hardware_profile"]
                    self.assertEqual(hp["profile"], "Lean")
                    self.assertEqual(hp["usable_vram_mb"], 4259)
                    self.assertEqual(hp["reserve_vram_mb"], 700)
                finally:
                    srv.shutdown()
                    srv.server_close()

        # doctor.py --json includes hardware_profile
        import scripts.doctor as doctor

        with (
            patch.object(doctor, "probe_hardware", return_value=_snap(total=5825, free=1300)),
            patch.object(doctor.OllamaClient, "ps", return_value={
                "ok": True, "online": True, "loaded": True,
                "models": [{"name": "qwen3.5:4b", "size_vram_bytes": 3600 * 1024 * 1024}],
                "error": None,
            }),
            patch.object(doctor, "get_system_health", return_value={"gpu": {"available": True, "pstate": "P8", "vram_used_mib": 4525, "vram_total_mib": 5825, "temp_c": 50}}),
        ):
            report = doctor.run_diagnostics(strict=False)
        self.assertEqual(report["hardware_profile"]["profile"], "Lean")
        self.assertEqual(report["hardware_profile"]["own_vram_mb"], 3600)
        self.assertTrue(any(c["name"] == "Hardware profile" for c in report["checks"]))

        # /api/system/health credits own Ollama VRAM from ps()
        class _LoadedLLM:
            def ps(self, timeout_s: float = 1.0):
                return {
                    "ok": True, "online": True, "loaded": True,
                    "models": [{"name": "qwen3.5:4b", "size_vram_bytes": 3600 * 1024 * 1024}],
                    "error": None,
                }

        def fake_run_loaded(cmd, cwd=None):
            if cmd[0] == "free":
                return 0, "              total used free\nMem:          16000 6000 10000", ""
            if cmd[0] == "df":
                return 0, "Filesystem Size Used Avail Use% Mounted on\n/dev/nvme0n1 200G 100G 100G 50% /home", ""
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 3050 6GB Laptop GPU, P0, 6000 MHz, 4525 MiB, 5825 MiB, 60, Not Active, Not Active, Not Active", ""
            return None, "", "n/a"

        with tempfile.TemporaryDirectory() as tmp2:
            cfg2 = Config(workspace_root=Path(tmp2))
            with patch("assistant.actions.tools._run_cmd", side_effect=fake_run_loaded):
                srv2 = create_server(cfg2, port=0, client=_LoadedLLM())
                try:
                    hp2 = srv2.bridge.get_system_health()["hardware_profile"]
                    self.assertEqual(hp2["profile"], "Lean")
                    self.assertEqual(hp2["own_vram_mb"], 3600)
                    self.assertEqual(hp2["usable_vram_mb"], 4200)
                finally:
                    srv2.server_close()

        # server.py remains well under the 600-line cap (shrunk in Slice 4.5A)
        self.assertLessEqual(len((REPO_ROOT / "src" / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()), 600)


if __name__ == "__main__":
    unittest.main()
