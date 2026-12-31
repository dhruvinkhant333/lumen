"""v1.2.3 tests: non-adjacent reminders, multi-avatar library, media prefs, anti-hallucination, and JS controls."""

from __future__ import annotations

import base64
from datetime import datetime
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

from assistant.actions.action_guard import parse_future_minutes  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaResult  # noqa: E402
from assistant.ui.envelope import match_gesture_stem  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402

STATIC_DIR = REPO_ROOT / "src" / "assistant" / "ui" / "static"
_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)",
    re.IGNORECASE,
)


def _req(method: str, url: str, body: dict | None = None, token: str | None = None) -> tuple[int, dict[str, str], bytes]:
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


def _parse_sse(raw: bytes) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_ev = ""
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        if line.startswith("event:"):
            cur_ev = line[6:].strip()
        elif line.startswith("data:") and cur_ev:
            try:
                events.append((cur_ev, json.loads(line[5:].strip())))
            except json.JSONDecodeError:
                pass
            cur_ev = ""
    return events


class _CaptureClient:
    def __init__(self, reply: str = "Got it.") -> None:
        self.reply = reply
        self.last_messages: list[dict] = []

    def chat_stream(self, messages, on_token=None, **_kwargs):
        self.last_messages = list(messages)
        if callable(on_token):
            on_token(self.reply)
        return OllamaResult(ok=True, content=self.reply)

    def chat(self, messages, **_kwargs):
        self.last_messages = list(messages)
        return OllamaResult(ok=True, content=self.reply)


class TestV123AvatarControls(unittest.TestCase):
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

    def test_non_adjacent_weekday_time_reminder_math(self) -> None:
        # Wed 2026-12-30 22:41 -> Fri 2027-01-01 12:00 = 1440 + 79 + 720 = 2239 minutes.
        wed = datetime(2026, 12, 30, 22, 41)
        self.assertEqual(
            parse_future_minutes("ohk i have to finish my one project till frieday remind me at 12 pm", now=wed),
            2239,
        )
        self.assertEqual(parse_future_minutes("finish project till frieday remind me at 12 p.m.", now=wed), 2239)
        self.assertEqual(parse_future_minutes("project due thrusday please ping me at noon", now=wed), 799)
        # Wed 10:30 am has passed -> next Wed 10:30 am = 10080 - 731 = 9349 minutes.
        self.assertEqual(parse_future_minutes("one task till wensday remind me at 10:30 am", now=wed), 9349)

    def test_multi_avatar_discovery_upload_and_csrf_switch(self) -> None:
        ent_dir = self.cfg.data_dir / "entities" / "aria"
        ent_dir.mkdir(parents=True, exist_ok=True)
        legacy_bytes = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00LEGACY"
        new_bytes = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00NEWVRM"
        (ent_dir / "avatar.vrm").write_bytes(legacy_bytes)

        # Uploading a second .vrm saves under avatars/ and does NOT overwrite legacy avatar.vrm.
        code, _hdr, raw = _req(
            "POST",
            f"{self.base}/api/entities/upload-asset",
            body={
                "entity_id": "aria",
                "filename": "MikuAlt.vrm",
                "content_b64": base64.b64encode(new_bytes).decode("ascii"),
            },
            token=self.token,
        )
        self.assertEqual(code, 200)
        up = json.loads(raw.decode("utf-8"))
        self.assertEqual(up["asset"]["path"], "data/entities/aria/avatars/mikualt.vrm")
        self.assertEqual((ent_dir / "avatar.vrm").read_bytes(), legacy_bytes)
        self.assertEqual((ent_dir / "avatars" / "mikualt.vrm").read_bytes(), new_bytes)

        st, _h, raw_list = _req("GET", f"{self.base}/api/entities/aria/avatars")
        self.assertEqual(st, 200)
        listed = json.loads(raw_list.decode("utf-8"))
        names = [a["filename"] for a in listed["avatars"]]
        self.assertEqual(names, ["avatar.vrm", "mikualt.vrm"])
        self.assertEqual(listed["active_avatar"], "mikualt.vrm")

        # Serving active /avatar returns mikualt.vrm; path traversal rejected.
        st_av, hdr_av, raw_av = _req("GET", f"{self.base}/api/entities/aria/avatar")
        self.assertEqual(st_av, 200)
        self.assertEqual(hdr_av.get("content-type"), "model/gltf-binary")
        self.assertEqual(raw_av, new_bytes)
        for bad in (
            "/api/entities/aria/avatars/..%2Fentity.json",
            "/api/entities/aria/avatars/..%5Centity.json",
            "/api/entities/aria/avatars/.hidden.vrm",
        ):
            self.assertIn(_req("GET", f"{self.base}{bad}")[0], (400, 404))

        # CSRF enforced on select.
        self.assertEqual(_req("POST", f"{self.base}/api/entities/aria/avatars/select", body={"avatar": "avatar.vrm"})[0], 403)
        st_sel, _hs, raw_sel = _req(
            "POST",
            f"{self.base}/api/entities/aria/avatars/select",
            body={"avatar": "avatar.vrm"},
            token=self.token,
        )
        self.assertEqual(st_sel, 200)
        self.assertEqual(json.loads(raw_sel.decode("utf-8"))["active_avatar"], "avatar.vrm")
        self.assertEqual(_req("GET", f"{self.base}/api/entities/aria/avatar")[2], legacy_bytes)

    def test_media_prefs_persistence_api_and_chat_filtering(self) -> None:
        anim_dir = self.cfg.data_dir / "entities" / "aria" / "animations"
        anim_dir.mkdir(parents=True, exist_ok=True)
        fake_vrma = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00VRMA"
        (anim_dir / "clap.vrma").write_bytes(fake_vrma)
        (anim_dir / "hip_hop.vrma").write_bytes(fake_vrma)

        # CSRF enforced.
        self.assertEqual(
            _req("POST", f"{self.base}/api/entities/aria/media-prefs", body={"disabled_animations": ["clap"]})[0],
            403,
        )
        st, _h, raw = _req(
            "POST",
            f"{self.base}/api/entities/aria/media-prefs",
            body={"disabled_animations": ["clap"], "disabled_expressions": ["surprised"]},
            token=self.token,
        )
        self.assertEqual(st, 200)
        prefs = json.loads(raw.decode("utf-8"))
        self.assertEqual(prefs["disabled_animations"], ["clap"])
        self.assertEqual(prefs["disabled_expressions"], ["surprised"])

        # Reflected in /animations and /capabilities.
        st_an, _ha, raw_an = _req("GET", f"{self.base}/api/entities/aria/animations")
        self.assertEqual(st_an, 200)
        an = json.loads(raw_an.decode("utf-8"))
        self.assertEqual(an["disabled_animations"], ["clap"])
        self.assertEqual(an["disabled_expressions"], ["surprised"])
        by_stem = {c["stem"]: c for c in an["clips"]}
        self.assertTrue(by_stem["clap"]["disabled"])
        self.assertFalse(by_stem["hip_hop"]["disabled"])

        caps = json.loads(_req("GET", f"{self.base}/api/capabilities")[2].decode("utf-8"))
        self.assertEqual(caps["disabled_animations"], ["clap"])
        self.assertEqual(caps["disabled_expressions"], ["surprised"])

        # Chat pipeline ignores disabled "clap" and fires enabled "hp hop" -> "hip_hop" with no refusal.
        self.assertEqual(match_gesture_stem("hp hop"), "hip_hop")
        client = _CaptureClient("Boom, check out this move.")
        self.srv.bridge._client_override = client
        st_clap, _hc, raw_clap = _req("POST", f"{self.base}/api/chat", body={"message": "clap"}, token=self.token)
        self.assertEqual(st_clap, 200)
        self.assertFalse(any(ev == "gesture" for ev, _ in _parse_sse(raw_clap)))

        st_hh, _hh, raw_hh = _req("POST", f"{self.base}/api/chat", body={"message": "hp hop"}, token=self.token)
        self.assertEqual(st_hh, 200)
        evs = _parse_sse(raw_hh)
        self.assertTrue(any(ev == "gesture" and d.get("gesture") == "hip_hop" for ev, d in evs))
        sys_txt = "\n".join(str(m.get("content") or "") for m in client.last_messages if m.get("role") == "system").lower()
        self.assertNotIn("no legs", sys_txt)
        self.assertNotIn("without legs", sys_txt)
        self.assertNotIn("not loaded on disk yet", sys_txt)
        self.assertIn("no tacked-on question", sys_txt)

    def test_js_controls_no_bone_fight_no_innerhtml_and_budgets(self) -> None:
        motion_js = (STATIC_DIR / "vrm_motion.js").read_text(encoding="utf-8")
        vrma_js = (STATIC_DIR / "vrm_vrma.js").read_text(encoding="utf-8")
        stage_js = "\n".join(
            (STATIC_DIR / n).read_text(encoding="utf-8")
            for n in ("vrm_stage.js", "vrm_expressions.js", "vrm_lighting.js", "vrm_input.js")
        )
        media_js = (STATIC_DIR / "media_controls.js").read_text(encoding="utf-8")
        settings_js = (STATIC_DIR / "settings.js").read_text(encoding="utf-8")

        self.assertLessEqual(len(motion_js.splitlines()), 220)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 450)
        for name, src in (
            ("vrm_motion.js", motion_js),
            ("vrm_vrma.js", vrma_js),
            ("vrm_stage.js", stage_js),
            ("media_controls.js", media_js),
            ("settings.js", settings_js),
        ):
            self.assertNotIn("innerHTML", src, name)

        # Drag/zoom/reset + localStorage persistence + visual style + consolidated VRM0 expression helper + dance lookAt fade.
        for tok in (
            "_userOffsetX", "_userOffsetY", "_userZoom", "PORTRAIT_VIEW_KEY",
            "resetPortraitView", "reloadAvatar", "setMediaPrefs", "previewExpression",
            "setVisualStyle", "VISUAL_STYLE_KEY", "VISUAL_PRESETS", "THREE.NoToneMapping",
            "getExprCompatNames", "VRM0_MAP", '"Blink_L"', '"Blink_R"', "DANCE_CLIPS", "_lookWeight",
        ):
            self.assertIn(tok, stage_js)
        self.assertNotIn("Math.abs(e.y) > 0.55", stage_js)
        self.assertNotIn("_clampEuler", stage_js)
        self.assertIn("createStudioController", settings_js)
        self.assertIn("Avatar API unavailable — restart server", media_js)

        # Studio drawer + top-bar 1-click avatar switcher DOM contract + unified theme tokens.
        index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        layout_css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")
        self.assertIn('id="studio-open-btn"', index_html)
        self.assertIn('id="studio-drawer"', index_html)
        self.assertIn('id="studio-drag-handle"', index_html)
        self.assertIn('id="avatar-quick-btn"', index_html)
        self.assertIn('id="avatar-quick-popover"', index_html)
        self.assertIn('id="brand-name"', index_html)
        self.assertNotIn('id="media-controls-details"', index_html)
        for tab in ('data-studio-tab="avatars"', 'data-studio-tab="motions"', 'data-studio-tab="faces"'):
            self.assertIn(tab, index_html)
        drawer_pos = index_html.index('id="studio-drawer"')
        self.assertNotIn("modal-backdrop", index_html[max(0, drawer_pos - 120):drawer_pos])
        self.assertIn(".studio-drawer {", layout_css)
        self.assertIn(".avatar-quick-popover {", layout_css)
        for cool_hex in ("#0f172a", "#f1f5f9", "rgba(12, 16, 28", "rgba(14, 18, 28", "rgba(15, 23, 42"):
            self.assertNotIn(cool_hex, layout_css, f"Hardcoded cool slate found: {cool_hex}")

        # Direct expression routing ("wink", "bored", "shocked", "smile") + short-turn cue & question strip.
        from assistant.ui.envelope import detect_requested_expression
        self.assertEqual(detect_requested_expression("wink"), "wink")
        self.assertEqual(detect_requested_expression("bored"), "deadpan")
        self.assertEqual(detect_requested_expression("shocked"), "surprised")
        self.assertEqual(detect_requested_expression("smile"), "soft_smile")
        wink_client = _CaptureClient("Right back at you. Want me to do it again?")
        self.srv.bridge._client_override = wink_client
        st_w, _hw, raw_w = _req("POST", f"{self.base}/api/chat", body={"message": "wink"}, token=self.token)
        self.assertEqual(st_w, 200)
        evs_w = _parse_sse(raw_w)
        self.assertTrue(any(ev == "expression" and d.get("name") == "wink" for ev, d in evs_w))
        done_w = next(d for ev, d in evs_w if ev == "done")
        self.assertEqual(done_w["reply"], "Right back at you.")
        wink_sys = "\n".join(str(m.get("content") or "") for m in wink_client.last_messages if m.get("role") == "system").lower()
        self.assertIn('"wink"', wink_sys)
        self.assertIn("no tacked-on question", wink_sys)

        # Multi-avatar discovery + URL-encoded fetch/select with spaces in filename.
        ent_dir = self.cfg.data_dir / "entities" / "aria"
        ent_dir.mkdir(parents=True, exist_ok=True)
        b_av = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00BASEAV"
        b_shibu = b"glTF\x02\x00\x00\x00\x10\x00\x00\x00SHIBUU"
        spaced_name = "Sendagaya Shibu _ Darkness_.vrm"
        (ent_dir / "avatar.vrm").write_bytes(b_av)
        (ent_dir / spaced_name).write_bytes(b_shibu)
        av_res = json.loads(_req("GET", f"{self.base}/api/entities/aria/avatars")[2].decode("utf-8"))
        self.assertEqual(len(av_res["avatars"]), 2)
        self.assertEqual([a["filename"] for a in av_res["avatars"]], [spaced_name, "avatar.vrm"])
        shibu_entry = next(a for a in av_res["avatars"] if a["filename"] == spaced_name)
        self.assertIn("%20", shibu_entry["url"])
        st_sp, hdr_sp, raw_sp = _req("GET", f"{self.base}{shibu_entry['url']}")
        self.assertEqual(st_sp, 200)
        self.assertEqual(hdr_sp.get("content-type"), "model/gltf-binary")
        self.assertEqual(raw_sp, b_shibu)
        st_ss, _hs, raw_ss = _req(
            "POST",
            f"{self.base}/api/entities/aria/avatars/select",
            body={"avatar": spaced_name},
            token=self.token,
        )
        self.assertEqual(st_ss, 200)
        sel_data = json.loads(raw_ss.decode("utf-8"))
        self.assertEqual(sel_data["active_avatar"], spaced_name)
        self.assertIn("%20", sel_data["avatar_url"])

        cdn_hits = [
            str(p.relative_to(REPO_ROOT))
            for p in STATIC_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".js", ".mjs", ".css"}
            and _CDN_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
        ]
        self.assertEqual(cdn_hits, [])

        # Node runtime check: active .vrma clip skips competing procedural head/chest writes.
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

const { VRMMotionController } = await import("./src/assistant/ui/static/vrm_motion.js");
const mc = new VRMMotionController();
const bones = {
  head: { name: "N_head", position: { x: 0, y: 1, z: 0 }, rotation: { x: 0, y: 0, z: 0.123 } },
  chest: { name: "N_chest", position: { x: 0, y: 0.8, z: 0 }, rotation: { x: 0.456, y: 0, z: 0 } },
};
const vrm = { meta: { metaVersion: "1" }, scene: {}, humanoid: { getNormalizedBoneNode: (n) => bones[n] || null } };
const idleClip = { name: "idle", duration: 2.0 };
const act = {
  clip: idleClip, loop: 2201, clampWhenFinished: false, enabled: true, time: 0, weight: 1,
  getClip: () => idleClip, setLoop() { return this; }, setEffectiveWeight() { return this; },
  reset() { return this; }, play() { return this; }, stop() {}, fadeIn() { return this; }, fadeOut() { return this; },
  crossFadeTo(to) { to.enabled = true; return this; },
};
mc._mixer = { clipAction: () => act, update() {}, addEventListener() {}, removeEventListener() {}, stopAllAction() {}, uncacheRoot() {}, uncacheClip() {} };
mc._vrma._mixer = mc._mixer;
mc._vrma._root = vrm.scene;
mc.registerClip("idle", idleClip, { loop: true });
mc.setHeadOffset(0.2, 0.2, 0.3, 0.05);
mc.update(vrm, 0.016);
mc.update(vrm, 0.016);
assert.equal(bones.head.rotation.z, 0.123, "head.rotation.z must not be fought during active .vrma");
assert.equal(bones.chest.rotation.x, 0.456, "chest.rotation.x must not be fought during active .vrma");
"""
        res = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"node failed:\n{res.stderr}\n{res.stdout}")


if __name__ == "__main__":
    unittest.main()
