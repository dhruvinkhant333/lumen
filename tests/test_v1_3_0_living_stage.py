"""Deterministic tests for v1.3.0 Slice 2: Living Stage, Touch Zones, Micro-Voices, and Emote Strip."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STATIC_DIR = SRC_DIR / "assistant" / "ui" / "static"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.ui.server import CompanionHTTPServer, UIBridge  # noqa: E402
from assistant.hardware import HardwareSnapshot, is_gpu_throttled  # noqa: E402
from assistant.voice.micro_voice import (  # noqa: E402
    MICRO_VOICE_CUES,
    _pcm_to_wav_bytes,
    cache_hash,
    micro_voice_path,
    polish_pcm_s16,
    resolve_micro_voice,
    resolve_voice_settings,
)


def _http_get(url: str) -> tuple[int, bytes, str, str]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=5) as resp:
            return (
                resp.status,
                resp.read(),
                str(resp.headers.get("Content-Type") or ""),
                str(resp.headers.get("X-Micro-Voice-Source") or ""),
            )
    except HTTPError as err:
        return (
            err.code,
            err.read(),
            str(err.headers.get("Content-Type") or ""),
            str(err.headers.get("X-Micro-Voice-Source") or ""),
        )


class MicroVoiceTests(unittest.TestCase):
    def test_allowlist_has_exact_8_cues_and_rejects_traversal(self) -> None:
        self.assertEqual(
            set(MICRO_VOICE_CUES.keys()),
            {"hey", "hmm", "hehe", "ooh", "nice", "hmph", "yay", "got_it"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            for bad_cue in ("../secret", "hey.wav", "foo/bar", "unknown", ""):
                with self.subTest(bad_cue=bad_cue), self.assertRaises(ValueError):
                    resolve_micro_voice(cfg, "aria", bad_cue)
            for bad_id in ("../aria", "aria/x", "..", ""):
                with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                    resolve_micro_voice(cfg, bad_id, "hehe")

    def test_cache_hit_and_204_unavailable_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            # Unavailable Kokoro -> graceful 204
            code, data, ctype = resolve_micro_voice(cfg, "aria", "hehe", available_fn=lambda _c: False)
            self.assertEqual((code, data, ctype), (204, b"", ""))

            # First miss synthesizes once & caches versioned file, cleaning up stale unversioned file
            stale = micro_voice_path(cfg.data_dir, "aria", "hehe")
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_bytes(b"stale")
            synth_calls: list[str] = []
            sample_wav = _pcm_to_wav_bytes(b"\x00\x00" * 64, sample_rate=24000)

            def _fake_synth(phrase: str, _cfg: object) -> bytes:
                synth_calls.append(phrase)
                return sample_wav

            vid, spd, _expr = resolve_voice_settings(cfg, None, "hehe")
            vhash = cache_hash("hehe", vid, spd)
            c1, d1, t1 = resolve_micro_voice(cfg, "aria", "hehe", synth_fn=_fake_synth)
            self.assertEqual((c1, t1), (200, "audio/wav"))
            self.assertEqual(d1, sample_wav)
            self.assertEqual(synth_calls, ["Hey now."])
            self.assertTrue(micro_voice_path(cfg.data_dir, "aria", "hehe", version_hash=vhash).is_file())
            self.assertFalse(stale.exists())

            # Second request serves directly from disk cache without re-synthesizing
            c2, d2, t2 = resolve_micro_voice(cfg, "aria", "hehe", synth_fn=_fake_synth)
            self.assertEqual((c2, d2, t2), (200, sample_wav, "audio/wav"))
            self.assertEqual(len(synth_calls), 1)

    def test_micro_voice_natural_phrases_and_pcm_polish(self) -> None:
        from array import array
        # Default cues stay understated & natural (no fake laugh "Haha" or cheesy "Yay").
        for cue, phrase in MICRO_VOICE_CUES.items():
            with self.subTest(cue=cue):
                self.assertNotIn("haha", phrase.lower())
                self.assertNotIn("yay", phrase.lower())
                self.assertLessEqual(len(phrase.split()), 2)
        # Verify silence trimming, fade-in/out (zero click edges), LPF softening, and peak ceiling <= -5.5 dB.
        raw = array("h", [0] * 4800 + [18000, -18000] * 600 + [0] * 4800)
        polished_bytes = polish_pcm_s16(raw.tobytes(), 24000)
        polished = array("h")
        polished.frombytes(polished_bytes)
        self.assertLess(len(polished), len(raw))
        self.assertLess(abs(polished[0]), 200)
        self.assertLess(abs(polished[-1]), 200)
        peak = max(abs(x) for x in polished)
        max_allowed = int(32767 * (10 ** (-5.5 / 20.0))) + 10
        self.assertGreater(peak, 8000)
        self.assertLessEqual(peak, max_allowed)
        wav = _pcm_to_wav_bytes(polished_bytes, 24000)
        self.assertTrue(wav.startswith(b"RIFF"))

    def test_http_endpoint_serves_400_204_tts_and_custom_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Config(workspace_root=tmp_path, feature_worlds_3d=False)
            data_dir = cfg.data_dir
            bridge = UIBridge(cfg)
            srv = CompanionHTTPServer(("127.0.0.1", 0), bridge)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Path traversal and invalid cue rejected with 400
                self.assertEqual(_http_get(f"{base}/api/entities/aria/micro-voice/%2e%2e")[0], 400)
                self.assertEqual(_http_get(f"{base}/api/entities/aria/micro-voice/not_allowed")[0], 400)

                # Cache hit returns 200 audio/wav with X-Micro-Voice-Source: tts
                sample_wav = _pcm_to_wav_bytes(b"\x01\x00" * 32, sample_rate=24000)
                ent = bridge.life.entities.get("aria")
                vid, spd, _expr = resolve_voice_settings(cfg, ent, "yay")
                vhash = cache_hash("yay", vid, spd)
                target = micro_voice_path(data_dir, "aria", "yay", version_hash=vhash)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(sample_wav)
                code, body, ctype, src = _http_get(f"{base}/api/entities/aria/micro-voice/yay")
                self.assertEqual((code, ctype, src, body), (200, "audio/wav", "tts", sample_wav))

                # Custom drop-in overrides Kokoro cache with exact Content-Type & X-Micro-Voice-Source: custom
                custom_dir = data_dir / "entities" / "aria" / "sfx" / "custom"
                custom_dir.mkdir(parents=True, exist_ok=True)
                for ext, mime, payload in (
                    (".mp3", "audio/mpeg", b"ID3fake-mp3"),
                    (".ogg", "audio/ogg", b"OggSfake-ogg"),
                    (".wav", "audio/wav", b"RIFFfake-wav"),
                ):
                    cfile = custom_dir / f"yay{ext}"
                    cfile.write_bytes(payload)
                    cc, cb, ct, cs = _http_get(f"{base}/api/entities/aria/micro-voice/yay")
                    self.assertEqual((cc, ct, cs, cb), (200, mime, "custom", payload))

                # Missing cache with unavailable Kokoro returns 204 cleanly
                from unittest.mock import patch
                with patch("assistant.voice.providers.kokoro_provider.is_available", return_value=False):
                    c204, b204, _ct, _cs = _http_get(f"{base}/api/entities/aria/micro-voice/hmph")
                self.assertEqual((c204, b204), (204, b""))
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)


class LivingStageContractsTests(unittest.TestCase):
    def test_stage_life_touch_zones_escalation_and_emotes_in_node(self) -> None:
        script = r"""
import {
  EMOTES,
  TAP_MAX_DIST_PX,
  TAP_MAX_DURATION_MS,
  classifyTapZone,
  evaluatePokeEscalation,
} from "./src/assistant/ui/static/stage_life.js";

if (TAP_MAX_DIST_PX !== 6 || TAP_MAX_DURATION_MS !== 300) {
  throw new Error("Unexpected tap guard thresholds");
}
if (!Array.isArray(EMOTES) || EMOTES.length !== 6) {
  throw new Error("Expected 6 emotes");
}
const labels = EMOTES.map((e) => e.label).join(",");
if (labels !== "Wave,Cheer,Laugh,Shy,Tease,Shrug") {
  throw new Error("Unexpected emote labels: " + labels);
}

const bones = {
  headTop: { x: 400, y: 120 },
  head: { x: 400, y: 200 },
  neck: { x: 400, y: 270 },
  chest: { x: 400, y: 360 },
  leftUpperArm: { x: 320, y: 330 },
  rightUpperArm: { x: 480, y: 330 },
  leftHand: { x: 270, y: 450 },
  rightHand: { x: 530, y: 450 },
};
// headPx = 270 - 120 = 150; eyeLineY = 200 - 22.5 = 177.5; crownTopY = 120 - 22.5 = 97.5
if (classifyTapZone(400, 140, bones) !== "head") throw new Error("Expected head zone");
if (classifyTapZone(400, 215, bones) !== "cheek") throw new Error("Expected cheek zone");
if (classifyTapZone(272, 450, bones) !== "hand") throw new Error("Expected hand zone");
if (classifyTapZone(400, 360, bones) !== "body") throw new Error("Expected body zone");
if (classifyTapZone(80, 80, bones) !== null) throw new Error("Expected null zone far away");

// Zoomed-in 2x check: crown & cheek scale accurately with headPx.
const zoomBones = {
  headTop: { x: 400, y: 40 },
  head: { x: 400, y: 200 },
  neck: { x: 400, y: 340 },
  chest: { x: 400, y: 520 },
};
if (classifyTapZone(400, 90, zoomBones) !== "head") throw new Error("Expected zoomed head zone");
if (classifyTapZone(400, 260, zoomBones) !== "cheek") throw new Error("Expected zoomed cheek zone");

// Rapid poke escalation: 3 taps within 3.5s triggers escalation.
let hist = [];
let r = evaluatePokeEscalation(hist, 1000);
if (r.escalated) throw new Error("Tap 1 must not escalate");
r = evaluatePokeEscalation(r.history, 2100);
if (r.escalated) throw new Error("Tap 2 must not escalate");
r = evaluatePokeEscalation(r.history, 3200);
if (!r.escalated) throw new Error("Tap 3 within 3.5s must escalate");

// Old taps outside 3.5s window expire.
r = evaluatePokeEscalation([100, 200], 5000);
if (r.escalated || r.history.length !== 1) throw new Error("Stale taps should expire");

console.log("OK");
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"node failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)

    def test_html_css_js_and_guardrail_contracts(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        stage_js = (STATIC_DIR / "stage_life.js").read_text(encoding="utf-8")
        vrm_stage = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8")
        cam_js = (STATIC_DIR / "vrm_camera.js").read_text(encoding="utf-8")

        self.assertIn('id="stage-mode-btn"', html)
        self.assertIn("vn-subtitle-pill", stage_js)
        self.assertIn("stage-dock", stage_js)
        self.assertIn("emote-strip", stage_js)
        self.assertIn("getProjectedBones", vrm_stage)
        self.assertIn("headTop", vrm_stage)
        self.assertIn("leftUpperArm", vrm_stage)
        self.assertIn("stage-tap-ripple", stage_js)
        self.assertIn("playSoftChime", stage_js)
        self.assertIn("X-Micro-Voice-Source", stage_js)
        self.assertIn("audio.volume = 0.55", stage_js)
        self.assertIn("audio.volume = 0.72", stage_js)
        self.assertIn("setEmoteOpen(false);\n      setTypeOpen(false);", stage_js)
        self.assertIn("miniInput.focus()", stage_js)
        self.assertNotIn("setTypeOpen(false);\n    if (typeof onSendChat", stage_js)
        self.assertIn("stage-mode", cam_js)
        self.assertIn(".app-shell.stage-mode .chat-panel", css)
        self.assertIn(".vn-subtitle-pill", css)
        self.assertIn("-webkit-line-clamp: 3", css)
        self.assertIn("white-space: normal", css)
        self.assertIn("has-mini-open", css)
        self.assertIn(".stage-tap-ripple", css)
        self.assertIn(".emote-strip", css)
        for cool_hex in ("#0f172a", "#f1f5f9", "rgba(12, 16, 28", "rgba(14, 18, 28", "rgba(15, 23, 42"):
            self.assertNotIn(cool_hex, css)

    def test_gpu_p1_power_cap_at_safe_temp_not_throttled(self) -> None:
        p1_safe = HardwareSnapshot(
            gpu_detected=True, pstate="P1", mem_clock_mhz=5001, gpu_temp_c=51,
            throttle_reasons=("sw_power_cap",), ac_online=True,
        )
        self.assertFalse(is_gpu_throttled(p1_safe))
        p1_thermal = HardwareSnapshot(
            gpu_detected=True, pstate="P1", mem_clock_mhz=5001, gpu_temp_c=83,
            throttle_reasons=("hw_thermal",), ac_online=True,
        )
        self.assertTrue(is_gpu_throttled(p1_thermal))
        p1_sw_thermal = HardwareSnapshot(
            gpu_detected=True, pstate="P1", mem_clock_mhz=5001, gpu_temp_c=82,
            throttle_reasons=("sw_thermal",), ac_online=True,
        )
        self.assertTrue(is_gpu_throttled(p1_sw_thermal))

        self.assertLessEqual(len((SRC_DIR / "assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 450)
        self.assertLessEqual(len((STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8").splitlines()), 220)
        self.assertLessEqual(len(build_system_prompt().split()), 220)

        cdn_re = re.compile(r"https?://(?:cdn\.|unpkg\.com|cdnjs\.|fonts\.googleapis\.com|fonts\.gstatic\.com|esm\.sh)", re.IGNORECASE)
        for p in STATIC_DIR.rglob("*"):
            if p.suffix.lower() not in {".js", ".css", ".html"}:
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(cdn_re.search(txt), f"CDN URL in {p}")
            self.assertNotIn("innerHTML", txt, f"innerHTML in {p}")


if __name__ == "__main__":
    unittest.main()
