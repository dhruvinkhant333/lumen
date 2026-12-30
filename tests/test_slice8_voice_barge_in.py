"""Slice 8 tests: staged voice barge-in, CPU ONNX Silero VAD fallback, AEC probe, atomic cancel."""

from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.config import Config  # noqa: E402
from assistant.ui.server import UIBridge  # noqa: E402
from assistant.ui.voice_pipeline import _LiveSpeaker, start_barge_in_guard  # noqa: E402
from assistant.voice.audio import (  # noqa: E402
    cancel_playback,
    register_playback_proc,
    set_playback_stop_event,
    unregister_playback_proc,
)
from assistant.voice.vad import (  # noqa: E402
    BargeInHysteresis,
    EnergyVadFallback,
    SileroOnnxVad,
    detect_pipewire_aec,
    evaluate_barge_in_gate,
)

_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)",
    re.IGNORECASE,
)


def _pcm_frame(amp: int, n_samples: int = 512, freq_hz: float = 220.0, sr: int = 16000) -> bytes:
    samples = [
        int(max(-32767, min(32767, amp * math.sin(2.0 * math.pi * freq_hz * i / sr))))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


class _StubInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _StubOnnxSession:
    def __init__(self, probs: list[float], *, input_names: tuple[str, ...] = ("input", "state", "sr")) -> None:
        self.probs = list(probs)
        self.idx = 0
        self.input_names = input_names
        self.feeds: list[dict] = []

    def get_inputs(self):
        return [_StubInput(n) for n in self.input_names]

    def run(self, _outputs, feed):
        self.feeds.append(dict(feed))
        p = self.probs[min(self.idx, len(self.probs) - 1)]
        self.idx += 1
        if "state" in self.input_names:
            return [[[p]], [[[float(self.idx)]]]]
        if "h" in self.input_names and "c" in self.input_names:
            return [[[p]], [[[float(self.idx)]]], [[[float(self.idx)]]]]
        return [[[p]]]


class TestBargeInHysteresis(unittest.TestCase):
    def test_ignores_clicks_triggers_on_sustained_speech_and_respects_cooldown(self) -> None:
        hyst = BargeInHysteresis(threshold=0.55, min_speech_ms=180, frame_ms=32, cooldown_ms=200)

        # Brief 32-96ms noise clicks must not trigger interrupt.
        for _ in range(3):
            self.assertFalse(hyst.process(0.90).trigger_interrupt)
        # Silence resets accumulated speech window.
        d_sil = hyst.process(0.05)
        self.assertFalse(d_sil.trigger_interrupt)
        self.assertEqual(d_sil.speech_ms, 0.0)

        # Another 2-frame click (64ms) still ignored.
        self.assertFalse(hyst.process(0.85).trigger_interrupt)
        self.assertFalse(hyst.process(0.85).trigger_interrupt)
        self.assertFalse(hyst.process(0.10).trigger_interrupt)

        # Sustained speech >= 180ms (6 x 32ms = 192ms) triggers on frame 6.
        results = [hyst.process(0.80) for _ in range(6)]
        self.assertEqual([r.trigger_interrupt for r in results], [False, False, False, False, False, True])

        # Cooldown blocks immediate double-triggering.
        for _ in range(6):
            cd = hyst.process(0.95)
            self.assertFalse(cd.trigger_interrupt)
            self.assertTrue(cd.in_cooldown)

        # After cooldown expires (7 x 32ms = 224ms > 200ms), sustained speech can trigger again.
        post = [hyst.process(0.90) for _ in range(7)]
        self.assertFalse(post[0].in_cooldown)
        self.assertTrue(any(r.trigger_interrupt for r in post))


class TestSileroOnnxVad(unittest.TestCase):
    def test_fallback_when_model_or_onnxruntime_missing(self) -> None:
        vad_no_model = SileroOnnxVad(Path("/nonexistent/silero_vad.onnx"))
        self.assertEqual(vad_no_model.backend, "energy_fallback")
        self.assertEqual(vad_no_model.fallback_reason, "model_missing")
        self.assertLess(vad_no_model.speech_probability(_pcm_frame(0)), 0.1)
        self.assertGreater(vad_no_model.speech_probability(_pcm_frame(4000)), 0.8)

        with tempfile.TemporaryDirectory() as tmp:
            fake_model = Path(tmp) / "silero_vad.onnx"
            fake_model.write_bytes(b"fake-onnx")
            with mock.patch("assistant.voice.vad.importlib.import_module", side_effect=ImportError("no ort")):
                vad_no_ort = SileroOnnxVad(fake_model)
                self.assertEqual(vad_no_ort.backend, "energy_fallback")
                self.assertIn("onnx_unavailable", str(vad_no_ort.fallback_reason))
                self.assertEqual(vad_no_ort.status()["device"], "cpu")

        fb = EnergyVadFallback()
        self.assertEqual(fb.speech_probability(b""), 0.0)

    def test_mocked_onnx_session_cpu_options_and_determinism(self) -> None:
        stub_sess = _StubOnnxSession([0.12, 0.78, 0.91])
        captured: dict = {}

        class _FakeOpts:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0

        class _FakeOrt:
            SessionOptions = _FakeOpts

            @staticmethod
            def InferenceSession(path, sess_options=None, providers=None):
                captured["path"] = path
                captured["intra"] = getattr(sess_options, "intra_op_num_threads", None)
                captured["providers"] = list(providers or [])
                return stub_sess

        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "silero_vad.onnx"
            model_file.write_bytes(b"stub")
            vad = SileroOnnxVad(model_file, ort_module=_FakeOrt)
            self.assertEqual(vad.backend, "silero_onnx")
            self.assertEqual(captured["intra"], 1)
            self.assertEqual(captured["providers"], ["CPUExecutionProvider"])

            frame = _pcm_frame(1200)
            self.assertAlmostEqual(vad.speech_probability(frame), 0.12, places=4)
            self.assertAlmostEqual(vad.speech_probability(frame), 0.78, places=4)
            self.assertAlmostEqual(vad.speech_probability(frame), 0.91, places=4)
            # State tensor updated deterministically between frames.
            self.assertEqual(len(stub_sess.feeds), 3)

        # Also test Silero v4 (h, c) signature directly.
        v4_sess = _StubOnnxSession([0.66], input_names=("input", "h", "c", "sr"))
        v4 = SileroOnnxVad(session=v4_sess)
        self.assertAlmostEqual(v4.speech_probability(_pcm_frame(1000)), 0.66, places=4)


class TestAtomicCancellation(unittest.TestCase):
    def test_cancel_playback_idempotent_and_drains_queues(self) -> None:
        stop_ev = threading.Event()
        q1: queue.Queue = queue.Queue()
        q1.put("chunk-1")
        q1.put("chunk-2")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.PIPE)
        set_playback_stop_event(stop_ev)
        register_playback_proc(proc)
        try:
            killed1 = cancel_playback(stop_ev, drain_queues=(q1,))
            killed2 = cancel_playback(stop_ev, drain_queues=(q1,))
            self.assertEqual(killed1, 1)
            self.assertEqual(killed2, 0)
            self.assertTrue(stop_ev.is_set())
            self.assertIsNotNone(proc.poll())
            self.assertIsNone(q1.get_nowait())
            with self.assertRaises(queue.Empty):
                q1.get_nowait()
        finally:
            set_playback_stop_event(None)
            unregister_playback_proc(proc)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
            if proc.stdin is not None:
                proc.stdin.close()

    def test_live_speaker_double_cancel_no_deadlock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            bridge = UIBridge(cfg)
            try:
                sp = _LiveSpeaker(bridge, use_prep=False)
                sp._sent_q.put("Sentence one.")
                sp._sent_q.put("Sentence two.")
                sp.cancel()
                sp.cancel()
                sp._prod.join(timeout=2.0)
                self.assertFalse(sp._prod.is_alive())
                self.assertTrue(sp._cancelled())
            finally:
                bridge.scheduler.stop()
                bridge.task_center.shutdown(wait=False)

    def test_interrupt_speaking_cancels_active_streamer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            bridge = UIBridge(cfg)
            try:
                cancelled = []

                class _FakeStreamer:
                    def cancel(self) -> None:
                        cancelled.append(True)

                bridge.set_active_streamer(_FakeStreamer())
                res = bridge.interrupt_speaking()
                self.assertTrue(res["ok"])
                self.assertEqual(res["state"], "LISTENING")
                self.assertEqual(cancelled, [True])
                self.assertTrue(bridge.stop_speaking_event.is_set())
                # Second call is idempotent and clean.
                res2 = bridge.interrupt_speaking()
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["interrupted"], 0)
            finally:
                bridge.scheduler.stop()
                bridge.task_center.shutdown(wait=False)


class TestFeatureFlagsAndProbes(unittest.TestCase):
    def test_config_defaults_and_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            cfg_def = Config(workspace_root=ws)
            self.assertFalse(cfg_def.voice_barge_in_enabled)
            self.assertEqual(cfg_def.voice_barge_in_mode, "headphone")
            self.assertFalse(cfg_def.voice_speaker_aec_experimental)
            self.assertAlmostEqual(cfg_def.voice_vad_threshold, 0.55)
            self.assertEqual(cfg_def.voice_vad_min_speech_ms, 180)

            (ws / "companion.json").write_text(json.dumps({
                "voice": {
                    "barge_in_enabled": True,
                    "barge_in_mode": "invalid_mode",
                    "speaker_aec_experimental": False,
                    "vad_threshold": 0.99,
                    "vad_min_speech_ms": 20,
                }
            }), encoding="utf-8")
            cfg_clamped = Config(workspace_root=ws)
            self.assertTrue(cfg_clamped.voice_barge_in_enabled)
            self.assertEqual(cfg_clamped.voice_barge_in_mode, "headphone")
            self.assertAlmostEqual(cfg_clamped.voice_vad_threshold, 0.95)
            self.assertEqual(cfg_clamped.voice_vad_min_speech_ms, 60)

            (ws / "data").mkdir(exist_ok=True)
            (ws / "data" / "companion.json").write_text(json.dumps({
                "voice": {
                    "barge_in_mode": "speaker_experimental",
                    "vad_threshold": 0.01,
                    "vad_min_speech_ms": 5000,
                }
            }), encoding="utf-8")
            cfg_ov = Config(workspace_root=ws)
            self.assertEqual(cfg_ov.voice_barge_in_mode, "speaker_experimental")
            self.assertAlmostEqual(cfg_ov.voice_vad_threshold, 0.20)
            self.assertEqual(cfg_ov.voice_vad_min_speech_ms, 1000)

    def test_feature_flag_gating_and_barge_in_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            # Disabled by default.
            cfg_off = Config(workspace_root=ws)
            self.assertFalse(evaluate_barge_in_gate(cfg_off)["enabled"])
            bridge_off = UIBridge(cfg_off)
            try:
                self.assertIsNone(start_barge_in_guard(bridge_off, lambda *_: None, frame_iter=[_pcm_frame(5000)] * 8))
            finally:
                bridge_off.scheduler.stop()
                bridge_off.task_center.shutdown(wait=False)

            # speaker_experimental blocked without voice_speaker_aec_experimental=True.
            cfg_blk = Config(
                workspace_root=ws,
                voice_barge_in_enabled=True,
                voice_barge_in_mode="speaker_experimental",
                voice_speaker_aec_experimental=False,
            )
            gate_blk = evaluate_barge_in_gate(cfg_blk)
            self.assertFalse(gate_blk["enabled"])
            self.assertEqual(gate_blk["blocked_reason"], "speaker_aec_experimental_required")
            self.assertTrue(gate_blk["warning"])

            # speaker_experimental allowed when explicitly opted in.
            cfg_exp = Config(
                workspace_root=ws,
                voice_barge_in_enabled=True,
                voice_barge_in_mode="speaker_experimental",
                voice_speaker_aec_experimental=True,
            )
            self.assertTrue(evaluate_barge_in_gate(cfg_exp)["enabled"])

            # Headphone mode emits barge_in SSE event on sustained speech.
            cfg_on = Config(workspace_root=ws, voice_barge_in_enabled=True, voice_barge_in_mode="headphone")
            bridge_on = UIBridge(cfg_on)
            events: list[tuple[str, dict]] = []
            done = threading.Event()
            try:
                frames = [_pcm_frame(0)] * 2 + [_pcm_frame(5000)] * 8
                mon = start_barge_in_guard(
                    bridge_on,
                    lambda ev, data: events.append((ev, data)),
                    vad=EnergyVadFallback(),
                    frame_iter=frames,
                    on_barge_in=lambda _d: done.set(),
                )
                self.assertIsNotNone(mon)
                self.assertTrue(done.wait(timeout=2.0))
                if mon is not None:
                    mon.stop()
                barge_evs = [d for e, d in events if e == "barge_in"]
                self.assertEqual(len(barge_evs), 1)
                self.assertEqual(barge_evs[0]["mode"], "headphone")
                self.assertTrue(bridge_on.stop_speaking_event.is_set())
            finally:
                bridge_on.scheduler.stop()
                bridge_on.task_center.shutdown(wait=False)

    def test_detect_pipewire_aec_mocked_and_guardrails(self) -> None:
        class _Proc:
            def __init__(self, rc: int, out: str) -> None:
                self.returncode = rc
                self.stdout = out

        def _run_loaded(cmd, **_kw):
            if cmd[1:3] == ["list", "modules"]:
                return _Proc(0, "42\tmodule-echo-cancel\t\n")
            if cmd[1:3] == ["list", "short"]:
                return _Proc(0, "77\techo-cancel-source\tPipeWire\n")
            return _Proc(0, "")

        res_on = detect_pipewire_aec(
            which_fn=lambda name: f"/usr/bin/{name}" if name in {"pactl", "pw-cli"} else None,
            run_fn=_run_loaded,
            module_paths=("/nonexistent/libpipewire-module-echo-cancel.so",),
        )
        self.assertTrue(res_on["available"])
        self.assertTrue(res_on["module_loaded"])
        self.assertTrue(res_on["active_node"])

        res_off = detect_pipewire_aec(
            which_fn=lambda _name: None,
            run_fn=lambda *_a, **_kw: _Proc(1, ""),
            module_paths=("/nonexistent/libpipewire-module-echo-cancel.so",),
        )
        self.assertFalse(res_off["available"])
        self.assertFalse(res_off["module_installed"])

        # server.py <= 450 lines guardrail.
        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)

        # Zero external CDN URLs across static assets.
        static_dir = REPO_ROOT / "src/assistant/ui/static"
        cdn_hits: list[str] = []
        for p in static_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".mjs", ".css"}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                if _CDN_RE.search(text):
                    cdn_hits.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(cdn_hits, [])

        # app.js carries WebRTC AEC constraints and handles barge_in SSE event.
        app_js = (static_dir / "app.js").read_text(encoding="utf-8")
        self.assertIn("echoCancellation: true", app_js)
        self.assertIn("noiseSuppression: true", app_js)
        self.assertIn("autoGainControl: true", app_js)
        self.assertIn('ev === "barge_in"', app_js)


if __name__ == "__main__":
    unittest.main()
