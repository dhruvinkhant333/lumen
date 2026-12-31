"""Tests for Milestone 16B: Centered Dynamic Camera, 3-Point Rim Lighting, VRM Overrides & Micro-Actions."""

from __future__ import annotations

import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.config import Config  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


class _FakeClient:
    def chat_stream(self, *_a, **_kw):
        raise RuntimeError("unused")


def _http_get(url: str) -> tuple[int, str]:
    with urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


class TestMilestone16B(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir(parents=True)
        self.cfg = Config(workspace_root=self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_vrm_camera_stage_motion_and_layout_guards(self) -> None:
        srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0, client=_FakeClient())
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            code, cam_js = _http_get(f"{base}/static/vrm_camera.js")
            self.assertEqual(code, 200)
            self.assertLessEqual(len(cam_js.splitlines()), 180)
            self.assertIsNone(re.search(r"https?://", cam_js, re.IGNORECASE))
            for tok in (
                "PORTRAIT_DISTANCE_TIERS",
                "resolvePortraitTier",
                "computeStageCenterX",
                "computeWorldPivotBias",
                "updateMicroGaze",
                "0.72",
                "0.88",
                "1.10",
                "clean-view",
            ):
                self.assertIn(tok, cam_js)

            code, stage_js = _http_get(f"{base}/static/vrm_stage.js")
            self.assertEqual(code, 200)
            self.assertIsNone(re.search(r"https?://", stage_js, re.IGNORECASE))
            for rel in ("vrm_expressions.js", "vrm_lighting.js", "vrm_input.js"):
                c_sub, sub_js = _http_get(f"{base}/static/{rel}")
                self.assertEqual(c_sub, 200, rel)
                self.assertIsNone(re.search(r"https?://", sub_js, re.IGNORECASE), rel)
                stage_js += "\n" + sub_js
            for tok in (
                'from "./vrm_camera.js"',
                "castShadow = false",
                "receiveShadow = false",
                "shadowMap.enabled = false",
                "HemisphereLight",
                "_rimLight",
                "BLINK_SUPPRESS_MOODS",
                "eyes_closed",
                "super_happy",
                "sleepy",
                "baseBlink > 0.35",
                "VOICED_EXPR_BOOST = 1.18",
                "UPPER_FACE_BOOST_KEYS",
                "playAnimationClip",
                "computeStageCenterX",
                "resolvePortraitTier",
                "updateMicroGaze",
                "mouthOpen >= 0.05",
            ):
                self.assertIn(tok, stage_js)

            code, motion_js = _http_get(f"{base}/static/vrm_motion.js")
            self.assertEqual(code, 200)
            self.assertLessEqual(len(motion_js.splitlines()), 220)
            self.assertIsNone(re.search(r"https?://", motion_js, re.IGNORECASE))
            self.assertIn("CROSSFADE_S = 0.35", motion_js)
            self.assertIn("playClipByStem", motion_js)
            self.assertIn("hasActiveClip", motion_js)

            code, world_js = _http_get(f"{base}/static/world_3d.js")
            self.assertEqual(code, 200)
            self.assertLessEqual(len(world_js.splitlines()), 320)

            code, css = _http_get(f"{base}/static/layout.css")
            self.assertEqual(code, 200)
            self.assertIn("overflow-wrap: anywhere", css)
            self.assertNotIn("backdrop-filter", css.split("/* Milestone 15B:", 1)[1])
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
