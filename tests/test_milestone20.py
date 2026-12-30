"""Milestone 20 tests: preflight doctor, Fedora launcher, and .desktop installer."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class Milestone20Tests(unittest.TestCase):
    def test_doctor_json_offline_non_strict_passes(self) -> None:
        doctor = _load_script_module("m20_doctor", "scripts/doctor.py")
        fake_health = {
            "gpu": {
                "available": True,
                "pstate": "P8",
                "vram_used_mib": 120,
                "vram_total_mib": 6144,
                "temp_c": 44,
            }
        }
        buf = io.StringIO()
        with (
            mock.patch.object(doctor.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")),
            mock.patch.object(doctor, "get_system_health", return_value=fake_health),
            mock.patch.object(doctor, "semantic_status", return_value={"backend": "fts5", "reason": "offline"}),
            redirect_stdout(buf),
        ):
            rc = doctor.main(["--json"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["ok"])
        self.assertFalse(report["strict"])
        by_name = {c["name"]: c for c in report["checks"]}
        self.assertEqual(by_name["Ollama daemon"]["status"], "WARN")
        self.assertEqual(by_name["GPU (RTX 3050)"]["status"], "PASS")
        self.assertIn("Knowledge DB", by_name)
        self.assertIn("Kokoro ONNX", by_name)
        self.assertIn("Whisper small.en", by_name)
        self.assertIn("PipeWire audio", by_name)
        self.assertIn("PDF KB (pdftotext)", by_name)
        self.assertIn("Vision (spectacle+ffmpeg)", by_name)

    def test_doctor_strict_fails_when_ollama_unreachable_and_warns_on_p5(self) -> None:
        doctor = _load_script_module("m20_doctor_strict", "scripts/doctor.py")
        p5_health = {
            "gpu": {
                "available": True,
                "pstate": "P5",
                "vram_used_mib": 4200,
                "vram_total_mib": 6144,
                "temp_c": 79,
            }
        }
        buf = io.StringIO()
        with (
            mock.patch.object(doctor.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")),
            mock.patch.object(doctor, "get_system_health", return_value=p5_health),
            redirect_stdout(buf),
        ):
            rc = doctor.main(["--json", "--strict"])
        self.assertEqual(rc, 1)
        report = json.loads(buf.getvalue())
        self.assertFalse(report["ok"])
        by_name = {c["name"]: c for c in report["checks"]}
        self.assertEqual(by_name["Ollama daemon"]["status"], "FAIL")
        self.assertEqual(by_name["GPU (RTX 3050)"]["status"], "WARN")
        self.assertIn("P5", by_name["GPU (RTX 3050)"]["detail"])

    def test_doctor_strict_passes_when_ollama_and_model_present(self) -> None:
        doctor = _load_script_module("m20_doctor_ok", "scripts/doctor.py")
        fake_tags = {"models": [{"name": "qwen3.5:4b"}]}
        fake_health = {
            "gpu": {
                "available": True,
                "pstate": "P0",
                "vram_used_mib": 4300,
                "vram_total_mib": 6144,
                "temp_c": 61,
            }
        }
        buf = io.StringIO()
        with (
            mock.patch.object(doctor.urllib.request, "urlopen", return_value=_FakeResp(fake_tags)),
            mock.patch.object(doctor, "get_system_health", return_value=fake_health),
            redirect_stdout(buf),
        ):
            rc = doctor.main(["--json", "--strict"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        by_name = {c["name"]: c for c in report["checks"]}
        self.assertEqual(by_name["Ollama daemon"]["status"], "PASS")
        self.assertEqual(by_name["Model (qwen3.5:4b)"]["status"], "PASS")
        self.assertEqual(by_name["GPU (RTX 3050)"]["status"], "PASS")

    def test_install_desktop_app_dry_run_install_uninstall(self) -> None:
        installer = _load_script_module("m20_installer", "scripts/install_desktop_app.py")
        launcher = str(REPO_ROOT / "scripts" / "launch_companion.sh")
        dry_buf = io.StringIO()
        with redirect_stdout(dry_buf):
            rc = installer.main(["--dry-run"])
        self.assertEqual(rc, 0)
        text = dry_buf.getvalue()
        self.assertIn("[Desktop Entry]", text)
        self.assertIn(f"Exec={launcher}", text)
        self.assertIn("Icon=", text)
        self.assertIn("icons/hicolor/512x512/apps/lumen.png", text)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}),
                mock.patch.object(installer, "refresh_desktop_cache") as mock_refresh,
            ):
                expected = Path(tmp) / "applications" / "aria-companion.desktop"
                expected_icon = Path(tmp) / "icons" / "hicolor" / "512x512" / "apps" / "lumen.png"
                inst_buf = io.StringIO()
                with redirect_stdout(inst_buf):
                    rc_inst = installer.main([])
                self.assertEqual(rc_inst, 0)
                self.assertTrue(expected.is_file())
                self.assertTrue(expected_icon.is_file())
                self.assertEqual(expected_icon.read_bytes(), (REPO_ROOT / "src" / "assistant" / "ui" / "static" / "lumen-icon.png").read_bytes())
                content = expected.read_text(encoding="utf-8")
                self.assertIn("[Desktop Entry]", content)
                self.assertIn(f"Exec={launcher}", content)
                self.assertIn(f"Icon={expected_icon}", content)
                self.assertIn("Meta+Shift+A", inst_buf.getvalue())
                mock_refresh.assert_called_with(expected.parent)

                uninst_buf = io.StringIO()
                with redirect_stdout(uninst_buf):
                    rc_uninst = installer.main(["--uninstall"])
                self.assertEqual(rc_uninst, 0)
                self.assertFalse(expected.exists())
                self.assertFalse(expected_icon.exists())
                self.assertEqual(mock_refresh.call_count, 2)

    def test_launch_companion_syntax_executable_and_exports(self) -> None:
        launcher = REPO_ROOT / "scripts" / "launch_companion.sh"
        self.assertTrue(launcher.is_file())
        self.assertTrue(os.access(launcher, os.X_OK))
        res = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        body = launcher.read_text(encoding="utf-8")
        self.assertIn('export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-5m}"', body)
        self.assertIn('export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$HOME/.cache/fastembed}"', body)
        self.assertIn("companion.pid", body)
        self.assertIn("--stop", body)


if __name__ == "__main__":
    unittest.main()
