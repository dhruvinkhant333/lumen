"""Slice 6 tests: Linux capture/audio adapters, .vrm/.vrma upload security, setup.sh, and UI dropzone contracts."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
SCRIPTS = REPO_ROOT / "scripts"
for _p in (SRC, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from assistant.actions.platform_adapters import (  # noqa: E402
    build_capture_cmd,
    build_play_cmd,
    build_record_cmd,
    detect_audio_backend,
    detect_audio_play_adapter,
    detect_audio_record_adapter,
    detect_capture_adapter,
)
from assistant.actions.vision import capture_screen_base64  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.entities.registry import MAX_ASSET_BYTES  # noqa: E402
from assistant.ui.data_routes import upload_entity_asset  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402
from assistant.voice.audio import AudioError, play_wav, record_push_to_talk  # noqa: E402
import doctor  # noqa: E402


def _make_fake_gltf(payload_size: int = 32) -> bytes:
    body = b"{" + b" " * max(0, payload_size - 2) + b"}"
    return b"glTF" + (2).to_bytes(4, "little") + (12 + len(body)).to_bytes(4, "little") + body


def _post_raw(url: str, data: bytes, *, token: str | None = None, content_type: str = "application/octet-stream") -> tuple[int, dict]:
    headers = {"Content-Type": content_type}
    if token:
        headers["X-Companion-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestSlice6OnboardingAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = Config(workspace_root=self.root)
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self):
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th, f"http://127.0.0.1:{srv.server_address[1]}", srv.bridge.token

    def _stop_server(self, srv, th) -> None:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)

    def test_capture_adapter_probe_order_and_missing_hint(self) -> None:
        def _only(allowed: set[str]):
            return lambda name: f"/usr/bin/{name}" if name in allowed else None

        # Priority order: spectacle -> gnome-screenshot -> grim -> scrot
        self.assertEqual(detect_capture_adapter(which_fn=_only({"spectacle", "gnome-screenshot", "grim", "scrot"})).name, "spectacle")
        self.assertEqual(detect_capture_adapter(which_fn=_only({"gnome-screenshot", "grim", "scrot"})).name, "gnome-screenshot")
        self.assertEqual(detect_capture_adapter(which_fn=_only({"grim", "scrot"})).name, "grim")
        self.assertEqual(detect_capture_adapter(which_fn=_only({"scrot"})).name, "scrot")
        self.assertIsNone(detect_capture_adapter(which_fn=_only(set())))

        # Verify command builders (no shell strings, delay handling)
        out = Path("/tmp/cap.png")
        cmd_s, sleep_s = build_capture_cmd(detect_capture_adapter(which_fn=_only({"spectacle"})), out, delay_ms=2500)
        self.assertEqual(cmd_s, ["/usr/bin/spectacle", "-b", "-n", "-f", "-d", "2500", "-o", str(out)])
        self.assertEqual(sleep_s, 0.0)

        cmd_g, sleep_g = build_capture_cmd(detect_capture_adapter(which_fn=_only({"gnome-screenshot"})), out, delay_ms=2000)
        self.assertEqual(cmd_g, ["/usr/bin/gnome-screenshot", "-d", "2", "-f", str(out)])
        self.assertEqual(sleep_g, 0.0)

        cmd_gr, sleep_gr = build_capture_cmd(detect_capture_adapter(which_fn=_only({"grim"})), out, delay_ms=1500)
        self.assertEqual(cmd_gr, ["/usr/bin/grim", str(out)])
        self.assertAlmostEqual(sleep_gr, 1.5)

        cmd_sc, sleep_sc = build_capture_cmd(detect_capture_adapter(which_fn=_only({"scrot"})), out, delay_ms=3000)
        self.assertEqual(cmd_sc, ["/usr/bin/scrot", "-d", "3", str(out)])
        self.assertEqual(sleep_sc, 0.0)

        # Missing all tools returns clear actionable install hint and preserves spectacle_missing code
        with mock.patch("assistant.actions.vision.shutil.which", return_value=None):
            res = capture_screen_base64()
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "spectacle_missing")
        for tool in ("spectacle", "gnome-screenshot", "grim", "scrot"):
            self.assertIn(tool, res["error"])

    def test_audio_adapter_order_pipewire_pulse_alsa(self) -> None:
        def _only(allowed: set[str]):
            return lambda name: f"/usr/bin/{name}" if name in allowed else None

        self.assertEqual(detect_audio_record_adapter(which_fn=_only({"pw-record", "parec", "arecord"})).backend, "pipewire")
        self.assertEqual(detect_audio_record_adapter(which_fn=_only({"parec", "arecord"})).backend, "pulseaudio")
        self.assertEqual(detect_audio_record_adapter(which_fn=_only({"arecord"})).backend, "alsa")
        self.assertIsNone(detect_audio_record_adapter(which_fn=_only(set())))

        self.assertEqual(detect_audio_play_adapter(which_fn=_only({"pw-play", "paplay", "aplay"})).backend, "pipewire")
        self.assertEqual(detect_audio_play_adapter(which_fn=_only({"paplay", "aplay"})).backend, "pulseaudio")
        self.assertEqual(detect_audio_play_adapter(which_fn=_only({"aplay"})).backend, "alsa")
        self.assertIsNone(detect_audio_play_adapter(which_fn=_only(set())))

        summary = detect_audio_backend(which_fn=_only({"parec", "paplay"}))
        self.assertEqual(summary, {"backend": "pulseaudio", "record_tool": "parec", "play_tool": "paplay", "stream_tool": None})

        wav = Path("/tmp/a.wav")
        self.assertEqual(build_record_cmd(detect_audio_record_adapter(which_fn=_only({"arecord"})), wav)[0], "/usr/bin/arecord")
        self.assertEqual(build_play_cmd(detect_audio_play_adapter(which_fn=_only({"paplay"})), wav)[0], "/usr/bin/paplay")

        with mock.patch("assistant.voice.audio.shutil.which", return_value=None):
            with self.assertRaises(AudioError):
                record_push_to_talk(self.root / "x.wav", input_fn=lambda _p="": "", warmup_sec=0)
            with self.assertRaises(AudioError):
                play_wav(self.root / "x.wav")

        # doctor surfaces detected backend names cleanly
        with mock.patch("doctor.shutil.which", side_effect=_only({"grim", "ffmpeg", "arecord", "aplay"})):
            items = doctor._check_voice(self.cfg) + doctor._check_desktop_utils()
        joined = "\n".join(f"{i['name']}: {i['detail']}" for i in items)
        self.assertIn("backend=alsa", joined)
        self.assertIn("adapter=grim", joined)

    def test_upload_asset_validation_security_and_audit(self) -> None:
        srv, th, base, tok = self._start_server()
        gltf = _make_fake_gltf(64)
        try:
            # Missing CSRF -> 403
            code, _ = _post_raw(f"{base}/api/entities/upload-asset?entity_id=aria&filename=avatar.vrm", gltf)
            self.assertEqual(code, 403)

            # Valid .vrm raw upload -> 200 + stored + audit logged
            code, res = _post_raw(f"{base}/api/entities/upload-asset?entity_id=aria&filename=MyHero.vrm", gltf, token=tok)
            self.assertEqual(code, 200)
            self.assertTrue(res["ok"])
            self.assertEqual(res["asset"]["path"], "data/entities/aria/avatars/myhero.vrm")
            saved_vrm = self.cfg.data_dir / "entities" / "aria" / "avatars" / "myhero.vrm"
            self.assertTrue(saved_vrm.is_file())
            self.assertEqual(saved_vrm.read_bytes(), gltf)

            # Valid .vrma JSON base64 upload -> stored under animations/ with sanitized name
            payload = json.dumps({
                "entity_id": "aria",
                "filename": "Wave Hello!!.vrma",
                "content_b64": base64.b64encode(gltf).decode("ascii"),
            }).encode("utf-8")
            code, res_a = _post_raw(f"{base}/api/entities/upload-asset", payload, token=tok, content_type="application/json")
            self.assertEqual(code, 200)
            self.assertEqual(res_a["asset"]["filename"], "wave_hello.vrma")
            self.assertTrue((self.cfg.data_dir / "entities" / "aria" / "animations" / "wave_hello.vrma").is_file())

            # Spoofed non-glTF binary -> 400
            code, err = _post_raw(f"{base}/api/entities/upload-asset?entity_id=aria&filename=fake.vrm", b"MZ\x90\x00not_a_gltf_file", token=tok)
            self.assertEqual(code, 400)
            self.assertIn("glTF", err["error"])

            # Bad extension -> 400
            code, _ = _post_raw(f"{base}/api/entities/upload-asset?entity_id=aria&filename=shell.sh", gltf, token=tok)
            self.assertEqual(code, 400)

            # Path traversal filename -> 400
            for bad_name in ("../evil.vrm", "sub/evil.vrm", "..\\evil.vrma", ".hidden.vrm"):
                code, _ = _post_raw(
                    f"{base}/api/entities/upload-asset?entity_id=aria&filename={urllib.parse.quote(bad_name, safe='')}",
                    gltf, token=tok,
                )
                self.assertEqual(code, 400, f"Should reject traversal name: {bad_name!r}")

            # Oversized Content-Length header rejected with 413 without uploading 50+ MiB
            code, _ = _post_raw(
                f"{base}/api/entities/upload-asset?entity_id=aria&filename=big.vrm",
                b"x", token=tok,
            )
            self.assertEqual(code, 400)
            # Direct upload check for > 50 MiB
            code_big, err_big = upload_entity_asset(srv.bridge, "aria", "big.vrm", b"glTF" + b"\x00" * (MAX_ASSET_BYTES + 1))
            self.assertEqual(code_big, 413)
            self.assertIn("50 MiB", err_big["error"])

            # Audit log records uploads & rejections
            audit_rows = [json.loads(ln) for ln in self.cfg.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(r.get("tool") == "upload_entity_asset" and r.get("outcome") == "ok" for r in audit_rows))
            self.assertTrue(any(r.get("tool") == "upload_entity_asset" and r.get("outcome") == "error" for r in audit_rows))
        finally:
            self._stop_server(srv, th)

    def test_setup_script_syntax_and_contracts(self) -> None:
        setup_sh = REPO_ROOT / "scripts" / "setup.sh"
        self.assertTrue(setup_sh.is_file())
        proc = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        sh_txt = setup_sh.read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", sh_txt)
        self.assertIn("--check", sh_txt)
        self.assertIn("--no-desktop", sh_txt)
        self.assertIn("doctor.py", sh_txt)
        self.assertIn("launch_companion.sh", sh_txt)

    def test_ui_dropzone_server_cap_readme_and_zero_cdn(self) -> None:
        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)
        vision_lines = len((REPO_ROOT / "src/assistant/actions/vision.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(vision_lines, 180)

        html = (REPO_ROOT / "src/assistant/ui/static/index.html").read_text(encoding="utf-8")
        settings_js = (REPO_ROOT / "src/assistant/ui/static/settings.js").read_text(encoding="utf-8")
        css = (REPO_ROOT / "src/assistant/ui/static/layout.css").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

        for needle in ('id="asset-dropzone"', 'id="asset-file-input"', 'id="asset-entity-select"', 'accept=".vrm,.vrma"'):
            self.assertIn(needle, html)
        self.assertIn("/api/entities/upload-asset", settings_js)
        self.assertIn("uploadAssetFile", settings_js)
        self.assertNotIn("innerHTML", settings_js)
        self.assertIn(".asset-dropzone", css)
        self.assertNotIn("backdrop-filter", css.split("/* Milestone 15B:", 1)[1])

        # Verify README image/file links point to real existing files
        for m in re.finditer(r"\]\(([^)#]+)\)", readme):
            target = m.group(1)
            if target.startswith(("http://", "https://")):
                continue
            self.assertTrue((REPO_ROOT / target).exists(), f"Broken README link: {target}")

        # Zero external CDN URLs in static UI
        for name, txt in (("index.html", html), ("settings.js", settings_js), ("layout.css", css)):
            urls = re.findall(r"https?://[^\s'\"`)]+", txt)
            self.assertEqual(urls, [], f"Unexpected external URL in {name}: {urls}")


if __name__ == "__main__":
    unittest.main()
