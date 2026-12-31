"""Slice 9 tests: .vrma discovery/serving, upload round-trip, mixer/cross-fade contracts, gesture mapping."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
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
        stage_js = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_expressions.js").read_text(encoding="utf-8")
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

    def test_vrm0_orientation_and_pose_contracts(self) -> None:
        stage_js = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8")
        motion_js = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        vrma_js = (STATIC_DIR / "vrm_vrma.js").read_text(encoding="utf-8")

        # VRM 0.x rotated once via VRMUtils.rotateVRM0(vrm), never reset back to 0.
        self.assertIn('const isVrm0 = vrm.meta?.metaVersion === "0";', stage_js)
        self.assertIn("this._baseYaw = isVrm0 ? Math.PI : 0;", stage_js)
        self.assertIn("if (isVrm0 && VRMUtils.rotateVRM0) VRMUtils.rotateVRM0(vrm);", stage_js)
        self.assertNotIn("vrm.scene.rotation.y = 0;", stage_js)
        self.assertIn("vrm.scene.rotation.y = this._baseYaw + this._yaw3d;", stage_js)
        self.assertIn("vrm.scene.rotation.y = this._baseYaw;", stage_js)

        # Strict per-frame order: mixer.update(dt) -> procedural layer -> vrm.update(dt).
        idx_motion = stage_js.index("this._motion.update(vrm, dt);")
        idx_gaze = stage_js.index("updateMicroGaze(")
        idx_blink = stage_js.index('this._setExprCompat(em, "blink"')
        idx_vrm_update = stage_js.index("vrm.update(dt);")
        self.assertLess(idx_motion, idx_gaze)
        self.assertLess(idx_gaze, idx_blink)
        self.assertLess(idx_blink, idx_vrm_update)

        idx_mixer = motion_js.index("this._vrma.update(step);")
        idx_active_return = motion_js.index("if (this._vrma.hasActiveClip()) {")
        self.assertLess(idx_mixer, idx_active_return)
        active_block = motion_js[idx_active_return:idx_active_return + 220]
        self.assertNotIn("head.rotation.z", active_block)
        self.assertNotIn("ch.rotation.x", active_block)

        # Normalized bone nodes only (never raw bone nodes) across motion and retargeter.
        for name, src in (("vrm_motion.js", motion_js), ("vrm_vrma.js", vrma_js)):
            self.assertIn("getNormalizedBoneNode", src, name)
            self.assertNotIn("getRawBoneNode", src, name)
        self.assertIn('const axis = vrm?.meta?.metaVersion === "0" ? -1 : 1;', motion_js)
        self.assertIn('const isVrm0 = vrm?.meta?.metaVersion === "0";', vrma_js)

        # Runtime check against vendored three.js & three-vrm-animation when node is available.
        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed")
        script = r"""
import assert from "node:assert/strict";
import { register } from "node:module";
import { pathToFileURL } from "node:url";

const threeUrl = pathToFileURL("src/assistant/ui/static/vendor/three.module.min.js").href;
register("data:text/javascript," + encodeURIComponent(`
  export async function resolve(specifier, context, next) {
    if (specifier === "three") return { url: ${JSON.stringify(threeUrl)}, shortCircuit: true };
    return next(specifier, context);
  }
`));

const THREE = await import("three");
const { VRMMotionController } = await import("./src/assistant/ui/static/vrm_motion.js");
const { buildFallbackVrmaClip } = await import("./src/assistant/ui/static/vrm_vrma.js");
const { createVRMAnimationClip, VRMAnimation } = await import("./src/assistant/ui/static/vendor/three-vrm-animation.module.min.js");

const makeRig = (metaVersion) => {
  const bones = {};
  const getNormalizedBoneNode = (n) => (bones[n] ||= { name: "Norm_" + n, position: { x: 0, y: 1, z: 0 }, rotation: { x: 0, y: 0, z: 0 } });
  return {
    meta: { metaVersion },
    humanoid: {
      getNormalizedBoneNode,
      getRawBoneNode: () => { throw new Error("getRawBoneNode called"); },
      normalizedRestPose: { hips: { position: [0, 1, 0] } },
    },
    bones,
  };
};

// Procedural rest pose: arms lowered in both VRM 0.x and VRM 1.0 local frames.
const v0 = makeRig("0"), v1 = makeRig("1");
const m0 = new VRMMotionController(), m1 = new VRMMotionController();
for (let i = 0; i < 60; i++) { m0.update(v0, 0.05); m1.update(v1, 0.05); }
assert.ok(v0.bones.leftUpperArm.rotation.z > 1.0, "VRM0 left arm must drop (+Z)");
assert.ok(v0.bones.rightUpperArm.rotation.z < -1.0, "VRM0 right arm must drop (-Z)");
assert.ok(v1.bones.leftUpperArm.rotation.z < -1.0, "VRM1 left arm must drop (-Z)");
assert.ok(v1.bones.rightUpperArm.rotation.z > 1.0, "VRM1 right arm must drop (+Z)");
assert.equal(Math.round(v0.bones.leftLowerArm.rotation.y * 1000), Math.round(v1.bones.leftLowerArm.rotation.y * 1000));
assert.equal(Math.round(v0.bones.rightLowerArm.rotation.y * 1000), Math.round(v1.bones.rightLowerArm.rotation.y * 1000));

// Retargeting parity: fallback matches vendored createVRMAnimationClip for VRM 0.x and VRM 1.0.
const anim = new VRMAnimation();
anim.duration = 1;
anim.restHipsPosition.set(0, 1, 0);
anim.humanoidTracks.translation.set("hips", new THREE.VectorKeyframeTrack("Hips.position", [0], [1, 2, 3]));
anim.humanoidTracks.rotation.set("leftUpperArm", new THREE.QuaternionKeyframeTrack("LArm.quaternion", [0], [0.1, 0.2, 0.3, 0.9]));
const gltf = {
  parser: { json: { nodes: [{ name: "Hips" }, { name: "LArm" }], extensions: { VRMC_vrm_animation: { humanoid: { humanBones: { hips: { node: 0 }, leftUpperArm: { node: 1 } } } } } } },
  animations: [{ duration: 1, tracks: [
    { name: "Hips.position", times: new Float32Array([0]), values: new Float32Array([1, 2, 3]) },
    { name: "LArm.quaternion", times: new Float32Array([0]), values: new Float32Array([0.1, 0.2, 0.3, 0.9]) },
  ] }],
};
for (const ver of ["0", "1"]) {
  const rig = makeRig(ver);
  const off = createVRMAnimationClip(anim, rig);
  const fb = buildFallbackVrmaClip(gltf, rig, "fb");
  assert.ok(fb);
  const offMap = Object.fromEntries(off.tracks.map(t => [t.name, Array.from(t.values).map(v => Math.round(v * 10000))]));
  const fbMap = Object.fromEntries(fb.tracks.map(t => [t.name, Array.from(t.values).map(v => Math.round(v * 10000))]));
  assert.deepEqual(fbMap, offMap);
}
"""
        res = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"node failed:\n{res.stderr}\n{res.stdout}")

    def test_vrma_blend_think_delay_and_gesture_routing_regressions(self) -> None:
        vrma_js = (STATIC_DIR / "vrm_vrma.js").read_text(encoding="utf-8")
        motion_js = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        stage_js = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_expressions.js").read_text(encoding="utf-8")
        presence_js = (STATIC_DIR / "presence.js").read_text(encoding="utf-8")
        app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

        # (a) clampWhenFinished = true on LoopOnce; stopAllAction() only inside dispose().
        self.assertIn("act.clampWhenFinished = !loop;", vrma_js)
        self.assertEqual(vrma_js.count("stopAllAction()"), 1)
        self.assertGreater(vrma_js.index("stopAllAction()"), vrma_js.index("dispose() {"))
        self.assertIn("crossFadeTo(act, fade, false)", vrma_js)

        # (b) Thinking gesture delayed >= 1.5s in both presence.js and vrm_motion.js; cancelled on token/gesture/done.
        self.assertIn("THINK_GESTURE_DELAY_MS = 1800", presence_js)
        self.assertIn("cancelThinkingTimer()", presence_js)
        self.assertIn("THINK_DELAY_S = 1.8", motion_js)
        self.assertLessEqual(len(motion_js.splitlines()), 220)
        self.assertIn('else if (ev === "gesture")', app_js)
        self.assertIn("AriaPresence.cancelThinkingTimer()", app_js)

        # (d) Fast smooth decay for high-intensity mouth-open expressions after speech/gesture ends.
        self.assertIn("RELAX_MOUTH_OPEN_MS = 1500", stage_js)
        self.assertIn("MOUTH_OPEN_DECAY_MOODS", stage_js)
        self.assertIn("isOneShotActive", stage_js)

        # (c) Canonical recognition + explicit prompt routing for all installed gesture stems.
        for stem in (
            "idle", "wave", "wave_both", "clap", "nod", "shake", "think",
            "laugh", "shrug", "bow", "salute", "surprised", "bashful",
            "facepalm", "happy", "dance", "hip_hop", "wave_dance", "samba",
            "arms_crossed", "weight_shift", "walk", "sit",
        ):
            self.assertEqual(canonical_animation_name(f"{stem}.vrma"), stem)
        self.assertEqual(canonical_animation_name("wave_both_v2.vrma"), "wave_both")
        self.assertEqual(canonical_animation_name("wave_dance_v2.vrma"), "wave_dance")

        expected_prompts = {
            "clap for me": "clap",
            "clap": "clap",
            "dance": "dance",
            "laugh": "laugh",
            "wave": "wave",
            "wave both hands": "wave_both",
            "bow": "bow",
            "shrug": "shrug",
            "nod": "nod",
            "shake head": "shake",
            "salute": "salute",
            "facepalm": "facepalm",
            "cross your arms": "arms_crossed",
            "shift your weight": "weight_shift",
            "do a hip hop dance": "hip_hop",
            "wave dance": "wave_dance",
            "samba": "samba",
        }
        for prompt, expected in expected_prompts.items():
            self.assertEqual(match_gesture_stem(prompt), expected, f"Prompt failed: {prompt!r}")
        self.assertEqual(resolve_gesture("dance", available={"hip_hop", "idle"}), "hip_hop")
        self.assertEqual(resolve_gesture("dance", available={"wave_dance", "idle"}), "wave_dance")
        self.assertEqual(resolve_gesture("dance", available={"samba", "idle"}), "samba")
        self.assertEqual(resolve_gesture("dance", available={"dance", "hip_hop"}), "dance")

        # Runtime Node check: VrmaClipManager cross-fade safety + dance fallback + 1.8s think delay.
        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed")
        script = r"""
import assert from "node:assert/strict";
import { register } from "node:module";
import { pathToFileURL } from "node:url";

const threeUrl = pathToFileURL("src/assistant/ui/static/vendor/three.module.min.js").href;
register("data:text/javascript," + encodeURIComponent(`
  export async function resolve(specifier, context, next) {
    if (specifier === "three") return { url: ${JSON.stringify(threeUrl)}, shortCircuit: true };
    return next(specifier, context);
  }
`));

const THREE = await import("three");
const { VrmaClipManager } = await import("./src/assistant/ui/static/vrm_vrma.js");
const { VRMMotionController } = await import("./src/assistant/ui/static/vrm_motion.js");

let stopAllCalls = 0;
const makeAction = (clip) => {
  const act = {
    clip,
    loop: THREE.LoopRepeat,
    clampWhenFinished: false,
    enabled: true,
    time: 0,
    weight: 1,
    stopped: false,
    crossFadedTo: null,
    getClip() { return this.clip; },
    setLoop(mode) { this.loop = mode; return this; },
    setEffectiveWeight(w) { this.weight = w; return this; },
    reset() { this.time = 0; this.stopped = false; this.enabled = true; return this; },
    play() { this.enabled = true; return this; },
    stop() { this.stopped = true; return this; },
    fadeIn() { this.enabled = true; return this; },
    fadeOut() { return this; },
    crossFadeTo(to) { this.crossFadedTo = to; to.enabled = true; return this; },
  };
  return act;
};
const actions = new Map();
const fakeMixer = {
  listeners: new Map(),
  addEventListener(ev, fn) { this.listeners.set(ev, fn); },
  removeEventListener(ev) { this.listeners.delete(ev); },
  clipAction(clip) {
    if (!actions.has(clip)) actions.set(clip, makeAction(clip));
    return actions.get(clip);
  },
  update(dt) {
    for (const a of actions.values()) if (a.enabled && !a.stopped) a.time += dt;
  },
  stopAllAction() { stopAllCalls += 1; },
  uncacheRoot() {},
  uncacheClip() {},
};

const mgr = new VrmaClipManager(0.35);
mgr._mixer = fakeMixer;
mgr._root = {};
const idleClip = { name: "idle", duration: 2.0 };
const clapClip = { name: "clap", duration: 1.0 };
const hipHopClip = { name: "hip_hop", duration: 1.5 };
mgr.registerClip("idle", idleClip);
mgr.registerClip("clap", clapClip);
mgr.registerClip("hip_hop", hipHopClip);

assert.equal(actions.get(clapClip).clampWhenFinished, true);
assert.equal(actions.get(hipHopClip).clampWhenFinished, true);
assert.equal(actions.get(idleClip).clampWhenFinished, false);

// Play clap: cross-fades from idle base layer, zero stopAllAction() calls.
assert.equal(mgr.play("clap"), true);
assert.equal(stopAllCalls, 0);
assert.equal(actions.get(idleClip).crossFadedTo, actions.get(clapClip));
assert.equal(actions.get(clapClip).clampWhenFinished, true);

// Advance near end of clap clip (duration 1.0s, lead 0.35s -> fade starts at 0.65s).
mgr.update(0.7);
assert.equal(mgr.activeName(), "idle", "Should pre-fade cleanly back to idle before clip end");
assert.equal(stopAllCalls, 0);
assert.equal(actions.get(clapClip).stopped, false, "Must stay enabled/clamped during fade");

// After fade completes, old clap action may stop cleanly; still zero stopAllAction() calls.
mgr.update(0.4);
assert.equal(actions.get(clapClip).stopped, true);
assert.equal(stopAllCalls, 0);

// Dance fallback picks hip_hop when dance clip is absent.
assert.equal(mgr.play("dance"), true);
assert.equal(mgr.activeName(), "hip_hop");
assert.equal(stopAllCalls, 0);

// Thinking delay: stay in idle for < 1.8s, only switch to think after >= 1.8s.
const mc = new VRMMotionController();
const bones = {};
const fakeVrm = {
  meta: { metaVersion: "1" },
  scene: {},
  humanoid: { getNormalizedBoneNode: (n) => (bones[n] ||= { name: "N_" + n, position: { x: 0, y: 1, z: 0 }, rotation: { x: 0, y: 0, z: 0 } }) },
};
mc._mixer = fakeMixer;
mc._vrma._mixer = fakeMixer;
mc._vrma._root = fakeVrm.scene;
const thinkClip = { name: "think", duration: 2.0 };
mc.registerClip("idle", idleClip);
mc.registerClip("think", thinkClip);
mc.setState("thinking");
for (let i = 0; i < 20; i++) mc.update(fakeVrm, 0.05); // 1.0s
assert.notEqual(mc._curKey, "think", "Fast <1.5s thinking must not trigger think.vrma");
for (let i = 0; i < 20; i++) mc.update(fakeVrm, 0.05); // +1.0s = 2.0s
assert.equal(mc._curKey, "think", "Sustained >=1.8s thinking should trigger think.vrma");

mgr.dispose();
assert.equal(stopAllCalls, 1, "stopAllAction() must run only on dispose()");
"""
        res = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"node failed:\n{res.stderr}\n{res.stdout}")

    def test_manual_loop_preview_replay_and_full_body_zoom(self) -> None:
        # Canonical + loop classification for newly wired clips.
        self.assertEqual(canonical_animation_name("happy_idle.vrma"), "happy_idle")
        self.assertEqual(canonical_animation_name("catwalk.vrma"), "catwalk")
        self.assertEqual(canonical_animation_name("walk.vrma"), "walk")
        self.assertEqual(canonical_animation_name("facepalm.vrma"), "facepalm")
        self.assertEqual(canonical_animation_name("backflip.vrma"), "backflip")
        self.assertEqual(canonical_animation_name("breakdance.vrma"), "breakdance")
        self.assertEqual(canonical_animation_name("run_flip.vrma"), "run_flip")

        stage_js = (STATIC_DIR / "vrm_stage.js").read_text(encoding="utf-8") + "\n" + (STATIC_DIR / "vrm_input.js").read_text(encoding="utf-8")
        self.assertIn("Math.max(0.45, Math.min(1.85,", stage_js)
        self.assertIn("Math.max(-0.75, Math.min(0.75,", stage_js)
        self.assertIn("fullBodyBias", stage_js)
        self.assertIn("clearManualClip", stage_js)
        self.assertIn("playGestureAsync", stage_js)

        # Verify real .vrma binaries on disk (when present) contain valid VRMC_vrm_animation tracks.
        import struct
        anim_dir = REPO_ROOT / "data" / "entities" / "aria" / "animations"
        for fname in ("walk.vrma", "catwalk.vrma", "facepalm.vrma", "backflip.vrma", "happy_idle.vrma", "breakdance.vrma", "run_flip.vrma"):
            p = anim_dir / fname
            if p.is_file():
                raw = p.read_bytes()
                self.assertEqual(raw[:4], b"glTF", fname)
                clen = struct.unpack_from("<I", raw, 12)[0]
                glb_json = json.loads(raw[20:20 + clen].decode("utf-8"))
                ext = (glb_json.get("extensions") or {}).get("VRMC_vrm_animation") or {}
                self.assertGreater(len(((ext.get("humanoid") or {}).get("humanBones") or {})), 0, fname)
                anims = glb_json.get("animations") or []
                self.assertGreater(len(anims), 0, fname)
                self.assertGreater(len(anims[0].get("channels") or []), 0, fname)

        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed")
        script = r"""
import assert from "node:assert/strict";
import { register } from "node:module";
import { pathToFileURL } from "node:url";

const threeUrl = pathToFileURL("src/assistant/ui/static/vendor/three.module.min.js").href;
register("data:text/javascript," + encodeURIComponent(`
  export async function resolve(specifier, context, next) {
    if (specifier === "three") return { url: ${JSON.stringify(threeUrl)}, shortCircuit: true };
    return next(specifier, context);
  }
`));

const THREE = await import("three");
const { VRMMotionController } = await import("./src/assistant/ui/static/vrm_motion.js");

const actions = new Map();
const makeAction = (clip) => ({
  clip, loop: THREE.LoopRepeat, clampWhenFinished: false, enabled: true, paused: false,
  time: 0, weight: 1, stopped: false,
  getClip() { return this.clip; },
  setLoop(mode) { this.loop = mode; return this; },
  setEffectiveWeight(w) { this.weight = w; return this; },
  setEffectiveTimeScale() { return this; },
  reset() { this.time = 0; this.paused = false; this.stopped = false; this.enabled = true; return this; },
  play() { this.enabled = true; this.paused = false; return this; },
  stop() { this.stopped = true; return this; },
  fadeIn() { this.enabled = true; return this; },
  fadeOut() { return this; },
  crossFadeTo(to) { to.enabled = true; return this; },
});
const fakeMixer = {
  addEventListener() {}, removeEventListener() {}, stopAllAction() {}, uncacheRoot() {}, uncacheClip() {},
  clipAction(clip) { if (!actions.has(clip)) actions.set(clip, makeAction(clip)); return actions.get(clip); },
  update(dt) { for (const a of actions.values()) if (a.enabled && !a.stopped && !a.paused) a.time += dt; },
};

const mc = new VRMMotionController();
const bones = {};
const vrm = { meta: { metaVersion: "0" }, scene: {}, humanoid: { getNormalizedBoneNode: (n) => (bones[n] ||= { name: "N_" + n, position: { x: 0, y: 1, z: 0 }, rotation: { x: 0, y: 0, z: 0 } }) } };
mc._mixer = fakeMixer;
mc._vrma._mixer = fakeMixer;
mc._vrma._root = vrm.scene;

const idleClip = { name: "idle", duration: 2.0, tracks: [1] };
const catwalkClip = { name: "catwalk", duration: 2.0, tracks: [1] };
const walkClip = { name: "walk", duration: 2.0, tracks: [1] };
const facepalmClip = { name: "facepalm", duration: 1.5, tracks: [1] };
const backflipClip = { name: "backflip", duration: 1.2, tracks: [1] };

mc.registerClip("idle", idleClip, { loop: true });
mc.registerClip("catwalk", catwalkClip, { loop: true });
mc.registerClip("walk", walkClip, { loop: true });
mc.registerClip("facepalm", facepalmClip, { loop: false });
mc.registerClip("backflip", backflipClip, { loop: false });

// 1. Looping preview stays active across update() ticks (never hijacked back to idle).
assert.equal(mc.playGesture("catwalk"), true);
for (let i = 0; i < 30; i++) mc.update(vrm, 0.05);
assert.equal(mc.activeClipName(), "catwalk", "catwalk must not be hijacked back to idle");

assert.equal(mc.playGesture("walk"), true);
for (let i = 0; i < 15; i++) mc.update(vrm, 0.05);
assert.equal(mc.activeClipName(), "walk", "walk must stay active until released");

// 2. Chat/speech turn releases manual preview cleanly back to state-driven clip.
mc.setState("speaking");
mc.update(vrm, 0.05);
assert.equal(mc._manualClip, "");

// 3. Reset View (clearManualClip) returns looping preview back to idle.
mc.setState("idle");
mc.playGesture("catwalk");
mc.clearManualClip();
mc.update(vrm, 0.05);
assert.equal(mc.activeClipName(), "idle");

// 4. Re-triggering LoopOnce clip resets time=0 and paused=false cleanly.
assert.equal(mc.playGesture("facepalm"), true);
actions.get(facepalmClip).time = 0.8;
actions.get(facepalmClip).paused = true;
assert.equal(mc.playGesture("facepalm"), true);
assert.equal(actions.get(facepalmClip).time, 0, "Replay must reset time to 0");
assert.equal(actions.get(facepalmClip).paused, false, "Replay must unpause");

assert.equal(mc.playGesture("backflip"), true);
assert.equal(mc.activeClipName(), "backflip");
assert.equal(actions.get(backflipClip).clampWhenFinished, true);
"""
        res = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"node failed:\n{res.stderr}\n{res.stdout}")


if __name__ == "__main__":
    unittest.main()
