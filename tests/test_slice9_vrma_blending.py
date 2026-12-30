"""Slice 9 tests: .vrma discovery/serving, upload round-trip, mixer/cross-fade contracts, gesture mapping."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.config import Config  # noqa: E402
from assistant.entities.registry import canonical_animation_name, normalize_animation_stem  # noqa: E402
from assistant.ui.envelope import match_gesture_stem  # noqa: E402
from assistant.ui.expression_policy import resolve_gesture  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"
_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)",
    re.IGNORECASE,
)


def _req(
    method: str,
    url: str,
    body: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["X-Companion-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


class TestSlice9VrmaBlending(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = Config(workspace_root=self.root)
        self.srv = create_server(cfg=self.cfg, host="127.0.0.1", port=0)
        self.token = self.srv.bridge.token
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def test_animation_manifest_serving_and_path_guards(self) -> None:
        anim_dir = self.cfg.data_dir / "entities" / "aria" / "animations"
        anim_dir.mkdir(parents=True, exist_ok=True)
        idle_bytes = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00IDLE"
        wave_bytes = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00WAVE"
        (anim_dir / "idle.vrma").write_bytes(idle_bytes)
        (anim_dir / "wave_hello.vrma").write_bytes(wave_bytes)
        (anim_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
        (anim_dir / ".hidden.vrma").write_bytes(idle_bytes)

        st, _hdr, raw = _req("GET", f"{self.base}/api/entities/aria/animations")
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["entity_id"], "aria")
        self.assertEqual(data["animations"], ["idle.vrma", "wave_hello.vrma"])
        by_file = {c["filename"]: c for c in data["clips"]}
        self.assertEqual(by_file["idle.vrma"]["canonical"], "idle")
        self.assertTrue(by_file["idle.vrma"]["loop"])
        self.assertEqual(by_file["wave_hello.vrma"]["canonical"], "wave")
        self.assertFalse(by_file["wave_hello.vrma"]["loop"])
        self.assertEqual(by_file["wave_hello.vrma"]["url"], "/api/entities/aria/animations/wave_hello.vrma")

        st_bin, hdr_bin, raw_bin = _req("GET", f"{self.base}/api/entities/aria/animations/idle.vrma")
        self.assertEqual(st_bin, 200)
        self.assertEqual(hdr_bin.get("content-type"), "model/gltf-binary")
        self.assertEqual(raw_bin, idle_bytes)

        # Reject path traversal, encoded traversal, hidden files, and non-.vrma files.
        for bad in (
            "/api/entities/aria/animations/notes.txt",
            "/api/entities/aria/animations/.hidden.vrma",
            "/api/entities/aria/animations/..%2Fentity.json",
            "/api/entities/aria/animations/..%5Centity.json",
            "/api/entities/aria/animations/a%2Fb.vrma",
        ):
            self.assertIn(_req("GET", f"{self.base}{bad}")[0], (400, 404), f"Expected reject for {bad}")

        self.assertEqual(_req("GET", f"{self.base}/api/entities/aria/animations/missing.vrma")[0], 404)

    def test_slice6_upload_round_trip_to_manifest_and_capabilities(self) -> None:
        clap_bytes = b"glTF\x02\x00\x00\x00\x14\x00\x00\x00CLAPCLIP"
        code, _hdr, raw = _req(
            "POST",
            f"{self.base}/api/entities/upload-asset",
            body={
                "entity_id": "aria",
                "filename": "clap.vrma",
                "content_b64": base64.b64encode(clap_bytes).decode("ascii"),
            },
            token=self.token,
        )
        self.assertEqual(code, 200)
        up = json.loads(raw.decode("utf-8"))
        self.assertTrue(up["ok"])
        self.assertEqual(up["asset"]["filename"], "clap.vrma")

        st_m, _hm, raw_m = _req("GET", f"{self.base}/api/entities/aria/animations")
        self.assertEqual(st_m, 200)
        manifest = json.loads(raw_m.decode("utf-8"))
        self.assertIn("clap.vrma", manifest["animations"])
        clap_entry = next(c for c in manifest["clips"] if c["filename"] == "clap.vrma")
        self.assertEqual(clap_entry["canonical"], "clap")
        self.assertFalse(clap_entry["loop"])

        st_c, _hc, raw_c = _req("GET", f"{self.base}/api/capabilities")
        self.assertEqual(st_c, 200)
        caps = json.loads(raw_c.decode("utf-8"))
        self.assertIn("clap.vrma", caps["animations"])
        self.assertTrue(any(c["canonical"] == "clap" for c in caps["animation_clips"]))

        st_get, hdr_get, raw_get = _req("GET", f"{self.base}/api/entities/aria/animations/clap.vrma")
        self.assertEqual(st_get, 200)
        self.assertEqual(hdr_get.get("content-type"), "model/gltf-binary")
        self.assertEqual(raw_get, clap_bytes)

    def test_static_js_contracts_and_no_cdn(self) -> None:
        vrma_js = (STATIC_DIR / "vrm_vrma.js").read_text(encoding="utf-8")
        motion_js = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        stage_js = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8")
        presence_js = (STATIC_DIR / "presence.js").read_text(encoding="utf-8")

        for name, src in (
            ("vrm_vrma.js", vrma_js),
            ("vrm_motion.js", motion_js),
            ("vrm_stage.js", stage_js),
            ("presence.js", presence_js),
        ):
            self.assertIsNone(_URL_RE.search(src), f"External URL in {name}")
            self.assertNotIn("innerHTML", src, f"innerHTML found in {name}")

        for tok in (
            "export class VrmaClipManager",
            "export function buildFallbackVrmaClip",
            "export function resolveGestureName",
            "VRMC_vrm_animation",
            "getNormalizedBoneNode",
            "THREE.AnimationMixer",
            "crossFadeTo",
            "fadeIn",
            "fadeOut",
            "THREE.LoopOnce",
            "THREE.LoopRepeat",
            "stopAllAction",
            "uncacheRoot",
            "uncacheClip",
            "dispose()",
        ):
            self.assertIn(tok, vrma_js)

        self.assertIn('from "./vrm_vrma.js"', motion_js)
        self.assertIn("playGesture", motion_js)
        self.assertIn("dispose()", motion_js)
        self.assertLessEqual(len(motion_js.splitlines()), 220)
        self.assertIn("this._motion.dispose()", stage_js)
        self.assertIn("playGesture", stage_js)
        self.assertIn("playGesture", presence_js)

        # server.py <= 450 lines guardrail.
        server_lines = len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(server_lines, 450)

        # Zero CDN URLs across entire static tree.
        cdn_hits = [
            str(p.relative_to(REPO_ROOT))
            for p in STATIC_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".mjs", ".css"}
            and _CDN_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(cdn_hits, [])

    def test_clap_does_not_alias_to_wave(self) -> None:
        self.assertEqual(normalize_animation_stem("Clap-Hands!!.vrma"), "clap_hands")
        self.assertEqual(canonical_animation_name("clap.vrma"), "clap")
        self.assertEqual(canonical_animation_name("clapping.vrma"), "clap")
        self.assertNotEqual(canonical_animation_name("clap.vrma"), "wave")
        self.assertEqual(canonical_animation_name("wave_hello.vrma"), "wave")
        self.assertEqual(canonical_animation_name("nodding.vrma"), "nod")
        self.assertEqual(canonical_animation_name("thinking.vrma"), "think")
        self.assertEqual(resolve_gesture("clap"), "clap")
        self.assertEqual(resolve_gesture("clapping"), "clap")
        self.assertNotEqual(resolve_gesture("clap"), "wave")
        self.assertEqual(match_gesture_stem("clap your hands"), "clap")
        self.assertEqual(match_gesture_stem("wave at me"), "wave")

        vrma_js = (STATIC_DIR / "vrm_vrma.js").read_text(encoding="utf-8")
        self.assertIn('clap: "clap"', vrma_js)
        self.assertIn('clapping: "clap"', vrma_js)
        self.assertNotIn('clap: "wave"', vrma_js)
        self.assertNotIn('clapping: "wave"', vrma_js)


if __name__ == "__main__":
    unittest.main()
