// Offline 2D-Anime MToon cel-shaded 3D .vrm stage (Mode A: 2D wallpaper, Mode B: ink-outlined 3D world).
// RTX 3050 6GB guardrails: pixelRatio<=1.5, 30/60 FPS, document.hidden pause, full world dispose.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { VRMMotionController } from "./vrm_motion.js";
import { PORTRAIT_DISTANCE_TIERS, computeStageCenterX, computeWorldPivotBias, resolvePortraitTier, updateMicroGaze } from "./vrm_camera.js";
import { buildStarterAnimeRoom, loadGlbToonWorld, disposeWorld, sampleGroundY, probeObstacle, fogColorForSlot } from "./world_3d.js";

const IDLE_FRAME_MS = 1000 / 30;
const ACTIVE_FRAME_MS = 1000 / 60;
const GAZE_HOLD_MS = 3200;
const WALK_SPEED = 1.1;
const EXPR_KEYS = ["neutral", "happy", "angry", "sad", "relaxed", "surprised", "lookUp", "lookDown", "lookLeft", "lookRight"];
const VIS_KEYS = ["aa", "ih", "ou", "ee", "oh"];
const VRM0_MAP = { happy: "joy", sad: "sorrow", relaxed: "fun", angry: "angry", surprised: "surprised", neutral: "neutral" };
const BLINK_VRM0_ALIASES = { blink: ["Blink"], blinkLeft: ["blink_l", "Blink_L"], blinkRight: ["blink_r", "Blink_R"] };
const DANCE_CLIPS = new Set(["dance", "hip_hop", "wave_dance", "samba", "uprock", "breakdance", "backflip", "run_flip"]);
function getExprCompatNames(name) {
  const names = [name];
  const mapped = VRM0_MAP[name];
  if (mapped && mapped !== name) names.push(mapped);
  const cap = name ? name[0].toUpperCase() + name.slice(1) : "";
  if (cap && !names.includes(cap)) names.push(cap);
  if (mapped) {
    const capM = mapped[0].toUpperCase() + mapped.slice(1);
    if (capM && !names.includes(capM)) names.push(capM);
  }
  for (const alt of BLINK_VRM0_ALIASES[name] || []) if (!names.includes(alt)) names.push(alt);
  return names;
}
const VISUAL_STYLE_KEY = "companion_visual_style";
const VISUAL_PRESETS = {
  anime: { ambient: 0.42, hemi: 0.48, key: 0.65, faceFill: 0.14, faceFillClose: 0.18, rim: 0.24, toony: 0.94, shift: -0.08, outline: 0.0028, rimMix: 0.08 },
  studio: { ambient: 0.48, hemi: 0.60, key: 0.88, faceFill: 0.28, faceFillClose: 0.34, rim: 0.34, toony: 0.62, shift: -0.02, outline: 0.0014, rimMix: 0.16 },
};
const EXPR_ALIASES = {
  teasing_smirk: "smug", smirk: "smug", teasing: "smug",
  curious_tilt: "confused", curious: "confused",
  blush: "shy", blushing: "shy", embarrassed: "shy",
  unimpressed: "annoyed", irritated: "annoyed",
  shocked: "surprised", wow: "surprised",
  joyful: "super_happy", excited: "super_happy", thrilled: "super_happy",
  tired: "sleepy", flat: "deadpan", blank: "deadpan",
  care: "warm_care", caring: "warm_care", warm: "warm_care",
  smile: "soft_smile", winking: "wink",
};
const DECAY_MOODS = new Set(["happy", "super_happy", "surprised", "angry", "annoyed", "wink", "pout", "smug", "sad", "deadpan", "sleepy", "shy", "eyes_closed"]);
const MOUTH_OPEN_DECAY_MOODS = new Set(["happy", "super_happy", "surprised"]);
const BLINK_SUPPRESS_MOODS = new Set(["wink", "eyes_closed", "super_happy", "sleepy"]);
const UPPER_FACE_BOOST_KEYS = new Set(["happy", "sad", "angry", "surprised", "relaxed"]);
const VOICED_EXPR_BOOST = 1.18;
const RELAX_MOUTH_OPEN_MS = 1500;
const RELAX_AFTER_SPEECH_MS = 5000;
const RELAX_AFTER_IDLE_MS = 7000;
const PORTRAIT_VIEW_KEY = "companion_portrait_view";
const ROOM_CAM = { camZMul: 4.55, focusRatio: 0.64 };
const CLOSEUP_CAM = { camZMul: 0.90, focusRatio: 0.80 };
const PORTRAIT_CAM = { camZMul: 1.24, focusRatio: 0.83, xOffset: 0.33 };
const PORTRAIT_CLOSE_CAM = { camZMul: 0.96, focusRatio: 0.85, xOffset: 0.33 };
const ANCHOR_ALIAS = { study_desk: "desk", lounge_spot: "bed", lounge: "bed", couch: "bed", sofa: "bed" };
const ACTIVITY_GAZE = {
  desk: { yaw: 0.42, pitch: -0.22 },
  window: { yaw: -0.58, pitch: 0.08 },
  bed: { yaw: 0.25, pitch: -0.14 },
  workbench: { yaw: 0.45, pitch: -0.20 },
  monitors: { yaw: -0.35, pitch: -0.05 },
  whiteboard: { yaw: 0.30, pitch: 0.06 },
  bench: { yaw: -0.28, pitch: -0.12 },
  railing: { yaw: 0.50, pitch: 0.02 },
};
const lerp = (a, b, t) => a + (b - a) * t;
const springK = (lambda, dt) => 1 - Math.exp(-lambda * dt);
function lerpAngle(a, b, t) {
  let d = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (d < -Math.PI) d += Math.PI * 2;
  return a + d * t;
}

function applyAnimeCelStyle(root, styleName = "anime") {
  const cfg = VISUAL_PRESETS[styleName] || VISUAL_PRESETS.anime;
  const seen = new Set();
  root.traverse((obj) => {
    obj.frustumCulled = false;
    obj.castShadow = false;
    obj.receiveShadow = false;
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat || seen.has(mat)) continue;
      seen.add(mat);
      if (mat.isMToonMaterial || "shadingToonyFactor" in mat) {
        if (styleName === "anime") {
          mat.shadingToonyFactor = 0.94; mat.shadingShiftFactor = -0.08;
          mat.outlineWidthMode = "worldCoordinates"; mat.outlineWidthFactor = 0.0028;
        } else {
          mat.shadingToonyFactor = cfg.toony; mat.shadingShiftFactor = cfg.shift;
          mat.outlineWidthMode = "worldCoordinates"; mat.outlineWidthFactor = cfg.outline;
        }
        if ("rimLightingMixFactor" in mat) mat.rimLightingMixFactor = cfg.rimMix;
        if ("parametricRimFresnelPowerFactor" in mat) mat.parametricRimFresnelPowerFactor = 8.0;
        if ("parametricRimLiftFactor" in mat) mat.parametricRimLiftFactor = 0.04;
        if (mat.outlineColor && typeof mat.outlineColor.set === "function") mat.outlineColor.set("#1c1824");
        mat.outlineLightingMixFactor = 0.25;
      } else {
        if ("roughness" in mat) mat.roughness = 1.0;
        if ("metalness" in mat) mat.metalness = 0.0;
      }
      mat.needsUpdate = true;
    }
  });
}

function clampBlend(rawBlend) {
  const out = {};
  for (const [k, v] of Object.entries(rawBlend || {})) {
    if (typeof v !== "number") continue;
    out[k] = Math.max(0, Math.min(1, v));
  }
  return out;
}

export class VRMStage {
  constructor(canvas, opts = {}) {
    this._canvas = canvas;
    this._entityId = opts.entityId || "aria";
    this._vrmUrl = opts.vrmUrl || "/api/entities/aria/avatar";
    this._exprUrl = opts.exprUrl || "/api/entities/aria/expressions";
    this._renderer = this._scene = this._camera = this._vrm = this._raf = this._lookObj = this._ambientLight = this._hemiLight = this._keyLight = this._faceFill = this._rimLight = null;
    this._visualStyle = "anime";
    try { const sv = localStorage.getItem(VISUAL_STYLE_KEY); if (sv === "studio" || sv === "anime") this._visualStyle = sv; } catch (_e) {}
    this._lookWeight = 1.0;
    this._stageMode = "portrait"; this._lastLife = null;
    this._expressions = {};
    this._motion = new VRMMotionController();
    this._curBlend = { neutral: 1.0 }; this._targetBlend = { relaxed: 0.52, happy: 0.20 };
    this._exprName = "soft_smile"; this._exprCanon = "soft_smile"; this._exprSetAt = performance.now();
    this._lastSpeakEndMs = 0; this._wasVoicedTurn = false;
    this._lastGestureEndMs = 0; this._wasOneShotActive = false; this._softRelaxActive = false;
    this._showcaseTimers = [];
    this._targetTilt = 0.04; this._curTilt = 0;
    this._exprHeadTarget = { pitch: 0.01, yaw: 0, tilt: 0.04 }; this._exprHeadCur = { pitch: 0, yaw: 0, tilt: 0 };
    this._exprEyeTarget = { x: 0, y: 0 }; this._exprEyeCur = { x: 0, y: 0 };
    this._bounceTarget = 0; this._bounceCur = 0;
    this._idleMouthTarget = {};
    this._curBlink = 0; this._curBlinkLeft = 0; this._curBlinkRight = 0;
    this._state = "IDLE"; this._mouthTarget = 0; this._mouthCur = 0; this._userTyping = false;
    this._visemes = []; this._visemeStartMs = 0; this._visemeCur = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
    this._saccadeT = 0; this._saccadeX = 0; this._saccadeY = 0;
    this._ax = 0.32; this._ay = 0.72; this._asc = 1.0;
    this._tx = 0.32; this._ty = 0.72; this._tsc = 1.0;
    this._anchorId = ""; this._posture = "at_desk"; this._timeSlot = "night";
    this._viewMode = "room"; this._viewLocked = false; this._idleSince = performance.now();
    this._gazeUserUntil = 0; this._reactionUntil = 0;
    this._modelH = 1.6; this._modelMinY = 0; this._modelCenterX = 0; this._normScale = 1.0; this._baseYaw = 0;
    this._userOffsetX = 0; this._userOffsetY = 0; this._userZoom = 1.0;
    this._disabledAnimations = new Set(); this._disabledExpressions = new Set();
    this._loadPortraitView();
    this._camZ = 7.3; this._camY = 1.02;
    this._renderMode = "2d"; this._world = null; this._worldKey = ""; this._worldSeq = 0;
    this._anchors3d = []; this._lifeAnchors3d = []; this._snapped3d = false;
    this._pos3d = new THREE.Vector3(-1.52, 0, -0.82); this._dst3d = new THREE.Vector3(-1.52, 0, -0.82);
    this._yaw3d = 0.62; this._dstYaw3d = 0.62; this._walking = false;
    this._defaultCamPos = new THREE.Vector3(-0.15, 1.56, 3.85); this._defaultCamTarget = new THREE.Vector3(0.35, 0.94, -1.05);
    this._roomCamPos = this._defaultCamPos.clone(); this._roomCamTarget = this._defaultCamTarget.clone();
    this._camPos3d = this._defaultCamPos.clone(); this._camLook3d = this._defaultCamTarget.clone();
    this._floorOffset = 0; this._modelScale = 1.0; this._editMode = false; this._drag = null;
    this._followYaw = 0.36; this._followPitch = 0.24; this._followDist = 4.1;
    this._camRay = new THREE.Raycaster(); this._ptrBound = false; this._pinMode = false; this._fogSlot = "";
    this._onPinsCb = null; this._projVec = new THREE.Vector3();
    this._t = 0; this._lastTs = 0; this._lastDraw = 0;
    this._nextBlink = 2.6 + Math.random() * 2.8; this._blinkT = -1; this._doubleBlink = false;
    this._idleYaw = 0; this._idlePitch = 0; this._idleYawTarget = 0; this._idlePitchTarget = 0; this._nextLook = 4.0 + Math.random() * 2.5;
    this._lookTarget = new THREE.Vector3(0, 1.30, 2.2);
    this._gazeState = { idleYaw: 0, idlePitch: 0, idleYawTarget: 0, idlePitchTarget: 0, nextLook: 4.0, saccadeT: 0, saccadeX: 0, saccadeY: 0 };
    this._disposed = false;
    this._onVis = () => this._syncLoop();
    this._onResize = () => this.resize();
    this._onPtrDown = (e) => this._handlePtrDown(e);
    this._onPtrMove = (e) => this._handlePtrMove(e);
    this._onPtrUp = (e) => this._handlePtrUp(e);
    this._onWheel = (e) => this._handleWheel(e);
    this._onDblClick = () => { if (this.isPortrait() && !this._pinMode) this.resetPortraitView(); };
    this._onCtx = (e) => { if (this.isModeB()) e.preventDefault(); };
  }

  _loadPortraitView() {
    try {
      const raw = JSON.parse(localStorage.getItem(PORTRAIT_VIEW_KEY) || "null");
      if (raw && typeof raw === "object") {
        if (Number.isFinite(Number(raw.x))) this._userOffsetX = Math.max(-0.55, Math.min(0.55, Number(raw.x)));
        if (Number.isFinite(Number(raw.y))) this._userOffsetY = Math.max(-0.75, Math.min(0.75, Number(raw.y)));
        if (Number.isFinite(Number(raw.zoom))) this._userZoom = Math.max(0.45, Math.min(1.85, Number(raw.zoom)));
      }
    } catch (_e) {}
  }

  _savePortraitView() {
    try {
      localStorage.setItem(PORTRAIT_VIEW_KEY, JSON.stringify({
        x: Number(this._userOffsetX.toFixed(4)),
        y: Number(this._userOffsetY.toFixed(4)),
        zoom: Number(this._userZoom.toFixed(4)),
      }));
    } catch (_e) {}
  }

  resetPortraitView() {
    this._userOffsetX = 0;
    this._userOffsetY = 0;
    this._userZoom = 1.0;
    this._savePortraitView();
    if (this._motion.clearManualClip) this._motion.clearManualClip();
    if (this._vrm && this.isPortrait()) this._vrm.scene.rotation.y = this._baseYaw;
  }

  setMediaPrefs(prefs = {}) {
    if (Array.isArray(prefs.disabled_animations)) {
      this._disabledAnimations = new Set(prefs.disabled_animations.map((s) => String(s || "").trim().toLowerCase()).filter(Boolean));
      if (this._motion.setDisabledClips) this._motion.setDisabledClips(Array.from(this._disabledAnimations));
    }
    if (Array.isArray(prefs.disabled_expressions)) {
      this._disabledExpressions = new Set(prefs.disabled_expressions.map((s) => String(s || "").trim().toLowerCase()).filter(Boolean));
      if (this._disabledExpressions.has(this._exprCanon)) {
        const fb = this._disabledExpressions.has("soft_smile") ? "neutral" : "soft_smile";
        this.setExpression(fb, undefined, { react: false, decayed: true });
      }
    }
  }

  previewExpression(name) {
    this.setExpression(name, undefined, { react: false, preview: true });
  }

  setVisualStyle(styleName) {
    const clean = String(styleName || "anime").toLowerCase() === "studio" ? "studio" : "anime";
    this._visualStyle = clean;
    try { localStorage.setItem(VISUAL_STYLE_KEY, clean); } catch (_e) {}
    const cfg = VISUAL_PRESETS[clean];
    if (this._renderer) {
      this._renderer.toneMapping = THREE.NoToneMapping;
      this._renderer.toneMappingExposure = 1.0;
      this._renderer.outputColorSpace = THREE.SRGBColorSpace;
    }
    if (this._ambientLight) this._ambientLight.intensity = cfg.ambient;
    if (this._hemiLight) this._hemiLight.intensity = cfg.hemi;
    if (this._keyLight) this._keyLight.intensity = cfg.key;
    if (this._faceFill) this._faceFill.intensity = cfg.faceFill;
    if (this._rimLight) this._rimLight.intensity = cfg.rim;
    if (this._vrm?.scene) applyAnimeCelStyle(this._vrm.scene, clean);
    return clean;
  }

  getVisualStyle() { return this._visualStyle; }

  _loadVrmScene(vrm, gltfScene) {
    VRMUtils.removeUnnecessaryVertices(gltfScene);
    VRMUtils.removeUnnecessaryJoints(gltfScene);
    const isVrm0 = vrm.meta?.metaVersion === "0";
    this._baseYaw = isVrm0 ? Math.PI : 0;
    if (isVrm0 && VRMUtils.rotateVRM0) VRMUtils.rotateVRM0(vrm);
    applyAnimeCelStyle(vrm.scene, this._visualStyle);
    vrm.scene.updateMatrixWorld(true);
    const rawBox = new THREE.Box3().setFromObject(vrm.scene);
    const rawSize = new THREE.Vector3(), rawCenter = new THREE.Vector3();
    rawBox.getSize(rawSize); rawBox.getCenter(rawCenter);
    const normScale = rawSize.y > 0.05 ? 1.6 / rawSize.y : 1.0;
    vrm.scene.scale.setScalar(normScale);
    vrm.scene.position.set(-rawCenter.x * normScale, -rawBox.min.y * normScale, -rawCenter.z * normScale);
    vrm.scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(vrm.scene);
    const sz = new THREE.Vector3(), ctr = new THREE.Vector3();
    box.getSize(sz); box.getCenter(ctr);
    this._normScale = normScale; this._modelH = Math.max(0.5, sz.y);
    this._modelMinY = box.min.y; this._modelCenterX = ctr.x;
    this._camY = this._modelMinY + this._modelH * (this.isPortrait() ? PORTRAIT_CAM.focusRatio : ROOM_CAM.focusRatio);
    this._camZ = (this._modelH * (this.isPortrait() ? PORTRAIT_CAM.camZMul : ROOM_CAM.camZMul)) / (this.isPortrait() ? this._userZoom : 1.0);
  }

  async _syncEntityMediaPrefs(entityId) {
    try {
      const res = await fetch(`/api/entities/${encodeURIComponent(entityId)}/animations`, { cache: "no-store" });
      if (res.ok) {
        const d = await res.json();
        this.setMediaPrefs({ disabled_animations: d.disabled_animations || [], disabled_expressions: d.disabled_expressions || [] });
      }
    } catch (_e) {}
  }

  async reloadAvatar(vrmUrl, entityId = this._entityId) {
    if (this._disposed || !this._scene) return false;
    const nextEntity = entityId || this._entityId;
    const baseUrl = vrmUrl || `/api/entities/${encodeURIComponent(nextEntity)}/avatar`;
    const url = `${baseUrl}${baseUrl.includes("?") ? "&" : "?"}t=${Date.now()}`;
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await new Promise((resolve, reject) => loader.load(url, resolve, undefined, reject));
    if (this._disposed || !this._scene) return false;
    const nextVrm = gltf.userData.vrm;
    if (!nextVrm) throw new Error("Loaded GLB did not contain VRM metadata.");
    if (this._vrm) {
      if (this._motion && typeof this._motion.dispose === "function") this._motion.dispose();
      this._scene.remove(this._vrm.scene);
      if (VRMUtils.deepDispose) VRMUtils.deepDispose(this._vrm.scene);
    }
    this._entityId = nextEntity;
    this._vrmUrl = baseUrl;
    this._loadVrmScene(nextVrm, gltf.scene);
    this._vrm = nextVrm;
    this._scene.add(nextVrm.scene);
    if (nextVrm.lookAt) {
      if (!this._lookObj) {
        this._lookObj = new THREE.Object3D();
        this._lookObj.position.copy(this._lookTarget);
        this._scene.add(this._lookObj);
      }
      nextVrm.lookAt.target = this._lookObj;
    }
    if (this._motion.setPortraitMode) this._motion.setPortraitMode(this.isPortrait());
    await this._syncEntityMediaPrefs(this._entityId);
    if (this._motion.loadVrmaClips) await this._motion.loadVrmaClips(this._entityId, nextVrm).catch(() => {});
    if (this._renderer) { this._update(0.016); this._renderer.render(this._scene, this._camera); }
    return true;
  }

  async init() {
    if (this._disposed) return false;
    try {
      const exprRes = await fetch(this._exprUrl, { cache: "no-store" });
      if (exprRes.ok) this._expressions = await exprRes.json();
    } catch (_e) {}

    if (THREE.ColorManagement) THREE.ColorManagement.enabled = true;
    this._renderer = new THREE.WebGLRenderer({ canvas: this._canvas, alpha: true, antialias: true, powerPreference: "default" });
    this._renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this._renderer.shadowMap.enabled = false;
    this._renderer.outputColorSpace = THREE.SRGBColorSpace;
    this._renderer.toneMapping = THREE.NoToneMapping;
    this._renderer.toneMappingExposure = 1.0;
    this._renderer.setClearColor(0x000000, 0);

    this._scene = new THREE.Scene();
    this._camera = new THREE.PerspectiveCamera(24, 16 / 9, 0.05, 45.0);
    // Balanced Anime Cel studio lighting (total ~1.7, prevents glossy white blowout on MToon skin/hair).
    const lcfg = VISUAL_PRESETS[this._visualStyle] || VISUAL_PRESETS.anime;
    this._ambientLight = new THREE.AmbientLight(0xffffff, lcfg.ambient);
    this._hemiLight = new THREE.HemisphereLight(0xeef4ff, 0x5c5468, lcfg.hemi);
    this._keyLight = new THREE.DirectionalLight(0xfff8f0, lcfg.key);
    this._keyLight.position.set(1.1, 1.8, 3.2);
    this._keyLight.castShadow = false;
    this._faceFill = new THREE.PointLight(0xfff0e4, lcfg.faceFill, 4.2);
    this._faceFill.position.set(0, 1.45, 1.6);
    this._faceFill.castShadow = false;
    this._rimLight = new THREE.DirectionalLight(0xc8dcff, lcfg.rim);
    this._rimLight.position.set(-1.6, 2.0, -2.4);
    this._rimLight.castShadow = false;
    this._scene.add(this._ambientLight, this._hemiLight, this._keyLight, this._faceFill, this._rimLight);

    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await new Promise((resolve, reject) => loader.load(this._vrmUrl, resolve, undefined, reject));
    if (this._disposed) return false;
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error("Loaded GLB did not contain VRM metadata.");
    this._loadVrmScene(vrm, gltf.scene);

    this._vrm = vrm;
    this._scene.add(vrm.scene);
    if (this._motion.setPortraitMode) this._motion.setPortraitMode(this.isPortrait());
    if (this.isPortrait()) {
      this._camera.fov = 22;
      this._camera.updateProjectionMatrix();
      this._camY = this._modelMinY + this._modelH * PORTRAIT_CAM.focusRatio;
      this._camZ = (this._modelH * PORTRAIT_CAM.camZMul) / this._userZoom;
      this._ax = computeStageCenterX();
    }
    this._motion.triggerGreeting(1.6);
    await this._syncEntityMediaPrefs(this._entityId);
    if (this._motion.loadVrmaClips) this._motion.loadVrmaClips(this._entityId, vrm).catch(() => {});
    if (vrm.lookAt) {
      this._lookObj = new THREE.Object3D();
      this._lookObj.position.copy(this._lookTarget);
      this._scene.add(this._lookObj);
      vrm.lookAt.target = this._lookObj;
    }
    this._syncPointerEvents();
    this.resize();
    this._update(0.016);
    this._renderer.render(this._scene, this._camera);
    window.addEventListener("resize", this._onResize);
    document.addEventListener("visibilitychange", this._onVis);
    this._syncLoop();
    return true;
  }

  resize() {
    if (!this._renderer || !this._camera || !this._canvas?.parentElement) return;
    const rect = this._canvas.parentElement.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width)), h = Math.max(1, Math.floor(rect.height));
    this._renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this._renderer.setSize(w, h, false);
    this._camera.aspect = w / h;
    this._camera.updateProjectionMatrix();
  }

  isPortrait() { return this._stageMode === "portrait"; }
  isModeB() { return !this.isPortrait() && (this._renderMode === "3d_starter" || this._renderMode === "3d_glb"); }
  setStageMode(mode) {
    const next = String(mode || "portrait").toLowerCase() === "world" ? "world" : "portrait";
    if (this._stageMode === next) return;
    this._stageMode = next;
    if (this._motion.setPortraitMode) this._motion.setPortraitMode(next === "portrait");
    if (next === "portrait") {
      this._clearWorld();
      if (this._scene) { this._scene.fog = null; this._fogSlot = ""; }
      this.setEditMode(false); this._syncPointerEvents();
      if (this._renderer) this._renderer.setClearColor(0x000000, 0);
      if (this._camera) { this._camera.fov = 22; this._camera.updateProjectionMatrix(); }
      this._motion.setRoomMode(false);
      this._walking = false; this._snapped3d = false; this._worldKey = "portrait";
      if (this._vrm) this._vrm.scene.rotation.y = this._baseYaw;
    } else if (this._lastLife) {
      this._worldKey = "";
      this._syncWorld(this._lastLife);
    }
  }
  setOnProjectedPins(cb) { this._onPinsCb = typeof cb === "function" ? cb : null; }
  setPinActive(on) { this._pinMode = Boolean(on); this._syncPointerEvents(); }
  _syncPointerEvents() {
    if (!this._canvas) return;
    const interactive = (this.isModeB() || this.isPortrait()) && !this._pinMode;
    this._canvas.style.pointerEvents = interactive ? "auto" : "none";
    if (interactive && !this._ptrBound) {
      this._ptrBound = true;
      this._canvas.addEventListener("pointerdown", this._onPtrDown);
      window.addEventListener("pointermove", this._onPtrMove);
      window.addEventListener("pointerup", this._onPtrUp);
      this._canvas.addEventListener("wheel", this._onWheel, { passive: false });
      this._canvas.addEventListener("dblclick", this._onDblClick);
      this._canvas.addEventListener("contextmenu", this._onCtx);
    } else if (!interactive && this._ptrBound) {
      this._ptrBound = false; this._drag = null;
      this._canvas.removeEventListener("pointerdown", this._onPtrDown);
      window.removeEventListener("pointermove", this._onPtrMove);
      window.removeEventListener("pointerup", this._onPtrUp);
      this._canvas.removeEventListener("wheel", this._onWheel);
      this._canvas.removeEventListener("dblclick", this._onDblClick);
      this._canvas.removeEventListener("contextmenu", this._onCtx);
    }
  }
  setEditMode(on) {
    this._editMode = Boolean(on) && this.isModeB();
    this._drag = null;
    this._syncPointerEvents();
  }
  _handlePtrDown(e) {
    if (this._pinMode || (!this.isModeB() && !this.isPortrait())) return;
    if (this.isPortrait() && e.button !== 0) return;
    this._drag = { x: e.clientX, y: e.clientY, moved: 0, btn: e.button, pan: e.button === 2 || e.shiftKey, portrait: this.isPortrait() };
  }
  _handlePtrMove(e) {
    if (!this._drag) return;
    const dx = e.clientX - this._drag.x, dy = e.clientY - this._drag.y;
    this._drag.x = e.clientX; this._drag.y = e.clientY;
    this._drag.moved += Math.hypot(dx, dy);
    if (this._drag.portrait) {
      const rect = this._canvas?.getBoundingClientRect();
      const w = Math.max(1, rect?.width || window.innerWidth || 1);
      const h = Math.max(1, rect?.height || window.innerHeight || 1);
      this._userOffsetX = Math.max(-0.55, Math.min(0.55, this._userOffsetX + dx / w));
      this._userOffsetY = Math.max(-0.75, Math.min(0.75, this._userOffsetY - dy / h));
      return;
    }
    if (!this.isModeB()) return;
    if (this._drag.moved < 6) return;
    if (this._viewMode === "closeup") this.setViewMode("room");
    if (this._world?.isGlb) {
      this._followYaw -= dx * 0.0065;
      this._followPitch = Math.max(0.06, Math.min(1.15, this._followPitch + dy * 0.0065));
      return;
    }
    if (!this._editMode) {
      this._followYaw -= dx * 0.0065;
      this._followPitch = Math.max(0.06, Math.min(1.15, this._followPitch + dy * 0.0065));
      return;
    }
    const off = this._roomCamPos.clone().sub(this._roomCamTarget);
    if (this._drag.pan) {
      const right = new THREE.Vector3().crossVectors(this._camera.up, off).normalize();
      const up = new THREE.Vector3().crossVectors(off, right).normalize();
      const panScale = Math.max(0.002, off.length() * 0.0018);
      const shift = right.multiplyScalar(dx * panScale).add(up.multiplyScalar(-dy * panScale));
      this._roomCamTarget.add(shift); this._roomCamPos.add(shift);
    } else {
      const sph = new THREE.Spherical().setFromVector3(off);
      sph.theta -= dx * 0.0065;
      sph.phi = Math.max(0.14, Math.min(Math.PI - 0.14, sph.phi - dy * 0.0065));
      this._roomCamPos.copy(this._roomCamTarget).add(new THREE.Vector3().setFromSpherical(sph));
    }
    this._camPos3d.copy(this._roomCamPos); this._camLook3d.copy(this._roomCamTarget);
  }
  _handlePtrUp(e) {
    const drag = this._drag; this._drag = null;
    if (!drag || this._pinMode) return;
    if (drag.portrait) {
      if (drag.moved > 0) this._savePortraitView();
      return;
    }
    if (!this.isModeB() || this._editMode) return;
    if (drag.btn === 0 && drag.moved < 6 && this._viewMode !== "closeup") {
      const hit = this.pickWorldPoint(e.clientX, e.clientY, true);
      if (hit && Math.hypot(hit.pos[0] - this._pos3d.x, hit.pos[2] - this._pos3d.z) > 0.18) {
        this._dst3d.set(hit.pos[0], hit.pos[1], hit.pos[2]);
        this._posture = "standing_window";
        this._walking = true;
        this._motion.setPosture("walk");
      }
    }
  }
  _handleWheel(e) {
    if (this._pinMode) return;
    if (this.isPortrait()) {
      e.preventDefault();
      this._userZoom = Math.max(0.45, Math.min(1.85, this._userZoom * (1 - Math.sign(e.deltaY) * 0.08)));
      this._savePortraitView();
      return;
    }
    if (!this.isModeB()) return;
    e.preventDefault();
    if (this._world?.isGlb || !this._editMode) {
      this._followDist = Math.max(1.4, Math.min(12.0, this._followDist * (1 + Math.sign(e.deltaY) * 0.09)));
      return;
    }
    const off = this._roomCamPos.clone().sub(this._roomCamTarget);
    const sph = new THREE.Spherical().setFromVector3(off);
    sph.radius = Math.max(1.0, Math.min(18.0, sph.radius * (1 + Math.sign(e.deltaY) * 0.09)));
    this._roomCamPos.copy(this._roomCamTarget).add(new THREE.Vector3().setFromSpherical(sph));
    this._camPos3d.copy(this._roomCamPos);
  }
  setFloorOffset(val) {
    const n = Math.max(-2.0, Math.min(2.0, Number(val) || 0));
    this._floorOffset = n;
    if (this._world?.group) this._world.group.position.y = n;
  }
  _applyView3d(v3) {
    const dPos = this._world?.defaultCamPos || [-0.15, 1.56, 3.85];
    const dTgt = this._world?.defaultCamTarget || [0.35, 0.94, -1.05];
    this._defaultCamPos.set(dPos[0], dPos[1], dPos[2]);
    this._defaultCamTarget.set(dTgt[0], dTgt[1], dTgt[2]);
    if (v3 && Array.isArray(v3.cam_pos) && v3.cam_pos.length === 3) this._roomCamPos.set(Number(v3.cam_pos[0]) || 0, Number(v3.cam_pos[1]) || 0, Number(v3.cam_pos[2]) || 0);
    else this._roomCamPos.copy(this._defaultCamPos);
    if (v3 && Array.isArray(v3.cam_target) && v3.cam_target.length === 3) this._roomCamTarget.set(Number(v3.cam_target[0]) || 0, Number(v3.cam_target[1]) || 0, Number(v3.cam_target[2]) || 0);
    else this._roomCamTarget.copy(this._defaultCamTarget);
    if (this._world?.isGlb && v3 && Array.isArray(v3.cam_pos) && Array.isArray(v3.cam_target)) {
      const off = this._roomCamPos.clone().sub(this._roomCamTarget);
      const sph = new THREE.Spherical().setFromVector3(off);
      this._followDist = Math.max(1.4, Math.min(12.0, sph.radius));
      this._followYaw = sph.theta;
      this._followPitch = Math.max(0.06, Math.min(1.15, Math.PI / 2 - sph.phi));
    } else if (this._world?.isGlb) {
      this._followYaw = 0.36; this._followPitch = 0.24; this._followDist = 4.1;
    }
    this._camPos3d.copy(this._roomCamPos); this._camLook3d.copy(this._roomCamTarget);
    this._modelScale = Math.max(0.25, Math.min(4.0, Number(v3?.model_scale ?? 1.0) || 1.0));
    this.setFloorOffset(v3?.floor_offset ?? 0.0);
  }
  getView3dState() {
    const r = (v) => Number(v.toFixed(3));
    if (this._world?.isGlb) {
      const pivot = new THREE.Vector3(this._pos3d.x, this._pos3d.y + 1.25, this._pos3d.z);
      const phi = Math.PI / 2 - this._followPitch;
      const pos = pivot.clone().add(new THREE.Vector3().setFromSphericalCoords(this._followDist, phi, this._followYaw));
      return { cam_pos: [r(pos.x), r(pos.y), r(pos.z)], cam_target: [r(pivot.x), r(pivot.y), r(pivot.z)], floor_offset: r(this._floorOffset), model_scale: r(this._modelScale) };
    }
    return {
      cam_pos: [r(this._roomCamPos.x), r(this._roomCamPos.y), r(this._roomCamPos.z)],
      cam_target: [r(this._roomCamTarget.x), r(this._roomCamTarget.y), r(this._roomCamTarget.z)],
      floor_offset: r(this._floorOffset),
      model_scale: r(this._modelScale),
    };
  }
  resetView3d() { this._applyView3d(null); return this.getView3dState(); }
  pickWorldPoint(clientX, clientY, keepY = false) {
    if (!this.isModeB() || !this._camera || !this._canvas) return null;
    const rect = this._canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this._camera);
    const targets = this._world?.colliders?.length ? this._world.colliders : (this._world?.walkMeshes?.length ? this._world.walkMeshes : (this._world?.group ? [this._world.group] : []));
    let pt = null;
    if (targets.length) {
      const hits = ray.intersectObjects(targets, true).filter((h) => !h.object?.userData?.isInkOutline);
      const floorHit = hits.find((h) => {
        if (!h.face) return true;
        const n = h.face.normal.clone().transformDirection(h.object.matrixWorld);
        return Math.abs(n.y) > 0.55;
      });
      if (floorHit) pt = floorHit.point.clone();
    }
    if (!pt) {
      const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -this._pos3d.y);
      const hit = new THREE.Vector3();
      if (ray.ray.intersectPlane(plane, hit)) pt = hit;
    }
    if (!pt) return null;
    const yaw = Math.atan2(this._camera.position.x - pt.x, this._camera.position.z - pt.z);
    const r = (v) => Number(v.toFixed(3));
    return { pos: [r(pt.x), keepY ? r(pt.y) : 0.0, r(pt.z)], yaw: r(yaw) };
  }
  _emitProjectedPins() {
    if (!this._onPinsCb || !this.isModeB() || !this._camera) return;
    const pool = this._lifeAnchors3d.length ? this._lifeAnchors3d : this._anchors3d;
    const out = [];
    for (const a of pool) {
      const [x, y, z] = Array.isArray(a.pos) ? a.pos : [0, 0, 0];
      this._projVec.set(Number(x) || 0, (Number(y) || 0) + 0.35, Number(z) || 0).project(this._camera);
      const vis = this._projVec.z >= -1 && this._projVec.z <= 1 && Math.abs(this._projVec.x) <= 1.04 && Math.abs(this._projVec.y) <= 1.04;
      out.push({ id: a.id, xPct: (this._projVec.x * 0.5 + 0.5) * 100, yPct: (-this._projVec.y * 0.5 + 0.5) * 100, visible: vis });
    }
    this._onPinsCb(out);
  }
  triggerGreeting() { this._motion.triggerGreeting(1.6); }
  triggerReaction(durationMs = 3000) {
    const ms = Math.max(800, Math.min(4500, Number(durationMs) || 3000));
    const until = performance.now() + ms;
    this._gazeUserUntil = Math.max(this._gazeUserUntil, until);
    this._reactionUntil = Math.max(this._reactionUntil, until);
    if (this._motion.triggerReaction) this._motion.triggerReaction(ms / 1000);
  }
  registerMotionClip(state, clip) { this._motion.registerClip(state, clip); }
  playAnimationClip(stem) {
    const low = String(stem || "").trim().toLowerCase();
    if (low && this._disabledAnimations.has(low)) return false;
    return this._motion.playClipByStem ? this._motion.playClipByStem(stem) : false;
  }
  playGesture(gesture) {
    const low = String(gesture || "").trim().toLowerCase();
    if (low && this._disabledAnimations.has(low)) return false;
    return this._motion.playGesture ? this._motion.playGesture(gesture) : false;
  }
  async playGestureAsync(gesture) {
    const low = String(gesture || "").trim().toLowerCase();
    if (low && this._disabledAnimations.has(low)) return { ok: false, error: `${low} is disabled.` };
    if (this._motion.ensureAndPlayGesture) return this._motion.ensureAndPlayGesture(gesture, this._entityId, this._vrm);
    const ok = this.playGesture(gesture);
    return ok ? { ok: true, key: low } : { ok: false, error: `Could not play ${low}.` };
  }
  getViewMode() { return this._viewMode; }

  setViewMode(mode, opts = {}) {
    const next = String(mode || "room").toLowerCase() === "closeup" ? "closeup" : "room";
    this._viewMode = next;
    this._viewLocked = Boolean(opts.locked) && next === "closeup";
    if (next === "room") this._viewLocked = false;
    if (this._canvas?.parentElement) this._canvas.parentElement.dataset.view = next;
    this._idleSince = performance.now();
  }

  toggleViewMode() {
    const next = this._viewMode === "closeup" ? "room" : "closeup";
    this.setViewMode(next, { locked: next === "closeup" });
    return next;
  }

  setState(next) {
    const prev = this._state;
    this._state = String(next || "IDLE").toUpperCase();
    this._motion.setState(this._state);
    if (prev === "SPEAKING" && this._state !== "SPEAKING") {
      this._lastSpeakEndMs = performance.now();
      this._wasVoicedTurn = true;
    }
    if (this._state === "SPEAKING" || this._state === "LISTENING") {
      this._gazeUserUntil = performance.now() + GAZE_HOLD_MS;
    } else if (this._state === "THINKING") {
      this.setExpression("thinking", undefined, { react: false });
    } else if (this._state === "IDLE" && this._exprCanon === "thinking") {
      this.setExpression("soft_smile", undefined, { react: false });
    }
  }

  _clearWorld() {
    if (this._world) { disposeWorld(this._world); this._world = null; }
    this._worldKey = "";
    this._anchors3d = [];
  }

  async _syncWorld(life) {
    if (!this._scene || !this._renderer || !this._camera || this._disposed) return;
    this._lastLife = life;
    if (this.isPortrait()) {
      if (this._world || this._worldKey !== "portrait") {
        this._clearWorld();
        this._scene.fog = null; this._fogSlot = "";
        this.setEditMode(false); this._syncPointerEvents();
        this._renderer.setClearColor(0x000000, 0);
        this._camera.fov = 22; this._camera.updateProjectionMatrix();
        this._motion.setRoomMode(false);
        this._walking = false; this._snapped3d = false;
        this._worldKey = "portrait";
        if (this._vrm) this._vrm.scene.rotation.y = this._baseYaw;
      }
      return;
    }
    const mode = String(life.render_mode || "2d").toLowerCase();
    const glbUrl = life.glb_url || "";
    const wantKey = mode === "3d_glb" && glbUrl ? `glb:${glbUrl}` : (mode === "3d_starter" ? "starter" : "2d");
    this._lifeAnchors3d = Array.isArray(life.anchors_3d) ? life.anchors_3d : [];
    const vKey = life.view_3d ? JSON.stringify(life.view_3d) : "";
    if (wantKey === this._worldKey && this._renderMode === mode) {
      if (this.isModeB() && !this._drag && vKey !== this._view3dKey) {
        this._view3dKey = vKey;
        this._applyView3d(life.view_3d || null);
      }
      return;
    }
    this._view3dKey = vKey;
    const seq = ++this._worldSeq;
    this._renderMode = mode;
    this._worldKey = wantKey;
    if (wantKey === "2d") {
      this._clearWorld();
      this._scene.fog = null; this._fogSlot = "";
      this.setEditMode(false); this._syncPointerEvents();
      this._renderer.setClearColor(0x000000, 0);
      this._camera.fov = 24; this._camera.updateProjectionMatrix();
      this._motion.setRoomMode(false);
      this._walking = false; this._snapped3d = false;
      if (this._vrm) this._vrm.scene.rotation.y = this._baseYaw;
      return;
    }
    this._renderer.setClearColor(fogColorForSlot(this._timeSlot), 1);
    this._camera.fov = 38; this._camera.updateProjectionMatrix();
    this._motion.setRoomMode(true);
    let built = null;
    try {
      built = wantKey === "starter" ? buildStarterAnimeRoom() : await loadGlbToonWorld(glbUrl);
    } catch (err) {
      console.warn("[World3D] Fallback to starter room:", err);
      built = buildStarterAnimeRoom();
    }
    if (seq !== this._worldSeq || this._disposed) { disposeWorld(built); return; }
    if (this._world) disposeWorld(this._world);
    this._world = built;
    this._anchors3d = built.anchors3d || [];
    this._scene.add(built.group);
    this._fogSlot = this._timeSlot;
    this._scene.fog = built.isGlb ? new THREE.FogExp2(fogColorForSlot(this._timeSlot), built.fogDensity || 0.018) : null;
    this._applyView3d(life.view_3d || null);
    this._snapped3d = false;
    this._applyAnchor3d(this._anchorId, true);
    this._syncPointerEvents();
  }

  _resolveAnchor3d(anchorId) {
    const raw = String(anchorId || "").toLowerCase();
    const alias = ANCHOR_ALIAS[raw] || raw;
    const pool = this._lifeAnchors3d.length ? this._lifeAnchors3d : this._anchors3d;
    if (!pool.length) {
      const sp = this._world?.spawnPoint || [0, 0, 0];
      return { id: "center", pos: sp, yaw: 0.25, posture: "standing_window" };
    }
    return pool.find((a) => a.id === raw || a.id === alias || ANCHOR_ALIAS[a.id] === alias) || pool[0];
  }

  _applyAnchor3d(anchorId, snap = false) {
    if (!this.isModeB()) return;
    const a = this._resolveAnchor3d(anchorId);
    const [x, y, z] = Array.isArray(a.pos) ? a.pos : [0, 0, 0];
    this._dst3d.set(Number(x) || 0, Number(y) || 0, Number(z) || 0);
    this._dstYaw3d = Number(a.yaw) || 0;
    this._posture = String(a.posture || this._posture || "standing_window").toLowerCase();
    if (snap || !this._snapped3d) {
      this._pos3d.copy(this._dst3d);
      this._yaw3d = this._dstYaw3d;
      this._walking = false;
      this._snapped3d = true;
      this._motion.setPosture(this._posture);
    } else if (this._pos3d.distanceTo(this._dst3d) > 0.12) {
      this._walking = true;
      this._motion.setPosture("walk");
    } else {
      this._walking = false;
      this._motion.setPosture(this._posture);
    }
  }

  setLife(life) {
    if (!life || typeof life !== "object") return;
    const changedAnchor = Boolean(life.anchor_id && this._anchorId && life.anchor_id !== this._anchorId);
    if (changedAnchor) {
      this._viewLocked = false;
      this._viewMode = "room";
      if (this._canvas?.parentElement) this._canvas.parentElement.dataset.view = "room";
    }
    if (life.time_slot) this._timeSlot = String(life.time_slot);
    if (life.anchor_id) this._anchorId = String(life.anchor_id);
    if (life.anchor_x !== undefined) this._tx = Math.max(0.10, Math.min(0.85, Number(life.anchor_x) || 0.32));
    if (life.anchor_y !== undefined) this._ty = Math.max(0.20, Math.min(0.95, Number(life.anchor_y) || 0.72));
    if (life.anchor_scale !== undefined) this._tsc = Math.max(0.7, Math.min(1.4, Number(life.anchor_scale) || 1.0));
    if (life.posture) this._posture = String(life.posture).toLowerCase();
    if (life.render_mode !== undefined) this._syncWorld(life);
    if (this.isModeB()) this._applyAnchor3d(this._anchorId, !this._snapped3d);
    else if (life.posture) this._motion.setPosture(this._posture);
  }

  setAudioLevel(level) {
    const prev = this._mouthTarget;
    this._mouthTarget = Math.max(0, Math.min(1, Number(level) || 0));
    if (this._mouthTarget > 0.04) {
      this._idleSince = performance.now();
      this._wasVoicedTurn = true;
    } else if (prev > 0.04 && this._mouthTarget <= 0.04) {
      this._lastSpeakEndMs = performance.now();
    }
    if (this._mouthTarget === 0 && this._state !== "SPEAKING") this._visemes = [];
  }
  setVisemes(visemes) {
    this._visemes = Array.isArray(visemes) ? visemes.slice() : [];
    this._visemeStartMs = performance.now();
  }
  pushVisemes(visemes) {
    if (!Array.isArray(visemes) || !visemes.length) return;
    this._visemes = visemes.slice();
    this._visemeStartMs = performance.now();
  }
  setUserTyping(on) {
    this._userTyping = Boolean(on);
    if (this._motion.setUserTyping) this._motion.setUserTyping(this._userTyping);
  }

  cancelShowcase() {
    for (const id of this._showcaseTimers) clearTimeout(id);
    this._showcaseTimers = [];
  }

  playExpressionShowcase(expressions, stepMs = 1400) {
    this.cancelShowcase();
    const list = Array.isArray(expressions) ? expressions.filter(Boolean) : [];
    const step = Math.max(400, Number(stepMs) || 1400);
    list.forEach((expr, idx) => {
      if (idx === 0) {
        this.setExpression(expr, undefined, { react: true, showcase: true });
      } else {
        const tid = setTimeout(() => {
          if (!this._disposed) this.setExpression(expr, undefined, { react: true, showcase: true });
        }, idx * step);
        this._showcaseTimers.push(tid);
      }
    });
  }

  setExpression(name, spec, opts = {}) {
    if (!opts.showcase && !opts.decayed) this.cancelShowcase();
    let key = String(name || "soft_smile").toLowerCase();
    let canon = EXPR_ALIASES[key] || key;
    if (!opts.preview && this._disabledExpressions.has(canon)) {
      canon = this._disabledExpressions.has("soft_smile") ? "neutral" : "soft_smile";
      key = canon;
    }
    const entry = spec && typeof spec === "object"
      ? spec
      : (key === "smile"
          ? { blend: { happy: 0.62, relaxed: 0.25 }, head: { pitch: -0.01, yaw: 0, tilt: 0.05 }, eye: { x: 0, y: 0.01 }, head_tilt: 0.05 }
          : (this._expressions[key] || this._expressions[canon] || this._expressions.soft_smile || this._expressions.neutral || { blend: { relaxed: 0.52, happy: 0.20 }, head: { pitch: 0.01, yaw: 0, tilt: 0.04 }, eye: { x: 0, y: 0 }, head_tilt: 0.04 }));
    const blend = entry.blend && typeof entry.blend === "object" ? entry.blend : entry;
    this._exprName = key;
    this._exprCanon = canon;
    this._targetBlend = clampBlend(blend);
    const hd = entry.head && typeof entry.head === "object" ? entry.head : {};
    const tilt = typeof hd.tilt === "number" ? hd.tilt : (typeof entry.head_tilt === "number" ? entry.head_tilt : 0);
    this._exprHeadTarget = { pitch: Number(hd.pitch) || 0, yaw: Number(hd.yaw) || 0, tilt };
    this._targetTilt = tilt;
    const ey = entry.eye && typeof entry.eye === "object" ? entry.eye : {};
    this._exprEyeTarget = { x: Number(ey.x) || 0, y: Number(ey.y) || 0 };
    this._idleMouthTarget = entry.idleMouth && typeof entry.idleMouth === "object" ? clampBlend(entry.idleMouth) : {};
    this._bounceTarget = typeof entry.bounce === "number" ? Math.max(0, Math.min(0.08, entry.bounce)) : 0;
    this._exprSetAt = performance.now();
    this._softRelaxActive = Boolean(opts.softRelax);
    if (!opts.decayed) this._wasVoicedTurn = false;
    if (opts.react !== false && canon !== "thinking") this.triggerReaction(3000);
  }

  _setExprCompat(em, name, val) {
    const v = Math.max(0, Math.min(1, val));
    for (const c of getExprCompatNames(name)) {
      try { em.setValue(c, v); } catch (_e) {}
    }
  }

  _syncLoop() {
    if (document.hidden || this._disposed) {
      if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
      return;
    }
    if (!this._raf) {
      this._lastTs = performance.now();
      const tick = (now) => {
        if (document.hidden || this._disposed) { this._raf = null; return; }
        this._raf = requestAnimationFrame(tick);
        const activeCfg = this.isPortrait() ? (this._viewMode === "closeup" ? PORTRAIT_CLOSE_CAM : PORTRAIT_CAM) : (this._viewMode === "closeup" ? CLOSEUP_CAM : ROOM_CAM);
        const tgtZ = this._modelH * activeCfg.camZMul;
        const tgtX = this.isPortrait() ? computeStageCenterX() : this._tx;
        const moving = this._walking || Math.abs(tgtX - this._ax) > 0.004 || Math.abs(this._camZ - tgtZ) > 0.02;
        const active = this.isModeB() || this._viewMode === "closeup" || this._state === "SPEAKING" || this._state === "LISTENING" || this._mouthTarget > 0.02 || this._mouthCur > 0.02 || moving || now < this._reactionUntil;
        if (now - this._lastDraw < (active ? ACTIVE_FRAME_MS : IDLE_FRAME_MS)) return;
        const dt = Math.min(0.08, Math.max(0.001, (now - this._lastTs) / 1000));
        this._lastTs = now; this._lastDraw = now;
        this._update(dt);
        this._renderer.render(this._scene, this._camera);
      };
      this._raf = requestAnimationFrame(tick);
    }
  }

  _update(dt) {
    const vrm = this._vrm;
    if (!vrm) return;
    this._t += dt;
    const isClose = this._viewMode === "closeup";
    const sk = springK(isClose ? 5.2 : 3.4, dt);
    let worldX = 0;

    if (this.isModeB()) {
      if (this._world && typeof this._world.update === "function") this._world.update(dt, this._t, this._timeSlot);
      if (this._world?.isGlb && this._scene.fog && this._fogSlot !== this._timeSlot) {
        this._fogSlot = this._timeSlot;
        const fc = fogColorForSlot(this._timeSlot);
        this._scene.fog.color.setHex(fc);
        this._renderer.setClearColor(fc, 1);
      }
      if (this._walking) {
        const dx = this._dst3d.x - this._pos3d.x, dz = this._dst3d.z - this._pos3d.z;
        const dist = Math.hypot(dx, dz);
        const speed = this._world?.isGlb ? 1.25 : WALK_SPEED;
        if (dist <= speed * dt + 0.04) {
          this._pos3d.x = this._dst3d.x; this._pos3d.z = this._dst3d.z;
          this._walking = false;
          this._motion.setPosture(this._posture);
        } else {
          const dirX = dx / dist, dirZ = dz / dist;
          if (this._world?.isGlb && probeObstacle(this._world.colliders, this._pos3d, dirX, dirZ, 0.45)) {
            this._walking = false;
            this._motion.setPosture("standing_window");
          } else {
            this._pos3d.x += dirX * speed * dt;
            this._pos3d.z += dirZ * speed * dt;
            this._yaw3d = lerpAngle(this._yaw3d, Math.atan2(dirX, dirZ), springK(7.5, dt));
            if (this._world?.isGlb) {
              const gy = sampleGroundY(this._world.colliders, this._pos3d.x, this._pos3d.y, this._pos3d.z);
              if (gy !== null) this._pos3d.y = lerp(this._pos3d.y, gy, springK(10.0, dt));
            }
          }
        }
      } else {
        this._yaw3d = lerpAngle(this._yaw3d, this._dstYaw3d, springK(4.5, dt));
      }
      vrm.scene.scale.setScalar(this._normScale || 1.0);
      vrm.scene.position.set(this._pos3d.x, this._pos3d.y, this._pos3d.z);
      vrm.scene.rotation.y = this._baseYaw + this._yaw3d;
      worldX = this._pos3d.x;

      const seated = !this._walking && (this._posture === "at_desk" || this._posture === "seated_relaxed" || this._posture === "seated_alert" || this._posture === "seated_cozy");
      const headH = seated ? 0.96 : 1.32;
      let wantPos, wantLook;
      if (isClose) {
        const fx = Math.sin(this._dstYaw3d), fz = Math.cos(this._dstYaw3d);
        const rx = fz, rz = -fx;
        wantPos = new THREE.Vector3(this._pos3d.x + fx * 1.18 + rx * 0.14, this._pos3d.y + headH + 0.04, this._pos3d.z + fz * 1.18 + rz * 0.14);
        wantLook = new THREE.Vector3(this._pos3d.x + rx * 0.14, this._pos3d.y + headH - 0.05, this._pos3d.z + rz * 0.14);
      } else if (this._world?.isGlb) {
        const phi = Math.PI / 2 - this._followPitch;
        const armDir = new THREE.Vector3().setFromSphericalCoords(1, phi, this._followYaw);
        const right = new THREE.Vector3(Math.cos(this._followYaw), 0, -Math.sin(this._followYaw));
        const pivot = new THREE.Vector3(this._pos3d.x + right.x * computeWorldPivotBias(), this._pos3d.y + 1.25, this._pos3d.z + right.z * computeWorldPivotBias());
        let safeDist = this._followDist;
        if (this._world.colliders?.length) {
          this._camRay.set(pivot, armDir); this._camRay.far = this._followDist;
          const hit = this._camRay.intersectObjects(this._world.colliders, false)[0];
          this._camRay.far = Infinity;
          if (hit) safeDist = Math.max(1.1, hit.distance - 0.25);
        }
        wantPos = pivot.clone().addScaledVector(armDir, safeDist);
        wantLook = pivot;
      } else {
        wantPos = this._roomCamPos;
        wantLook = this._roomCamTarget;
      }
      this._camPos3d.lerp(wantPos, this._drag ? 1.0 : sk);
      this._camLook3d.lerp(wantLook, this._drag ? 1.0 : sk);
      this._camera.position.copy(this._camPos3d);
      this._camera.lookAt(this._camLook3d);
      this._emitProjectedPins();
      if (this._faceFill) {
        this._faceFill.position.set(this._pos3d.x + Math.sin(this._yaw3d) * 0.9, this._pos3d.y + headH + 0.15, this._pos3d.z + Math.cos(this._yaw3d) * 0.9);
        this._faceFill.intensity = lerp(this._faceFill.intensity, isClose ? 0.85 : 0.42, sk);
      }
    } else if (this.isPortrait()) {
      const hasClip = Boolean(this._motion.hasActiveClip && this._motion.hasActiveClip());
      const tier = resolvePortraitTier(this._viewMode, this._exprCanon, hasClip);
      const camCfg = PORTRAIT_DISTANCE_TIERS[tier] || PORTRAIT_CAM;
      const ak = springK(4.4, dt);
      const ck = springK(tier === "closeup" ? 4.8 : 3.2, dt);
      this._ax = lerp(this._ax, computeStageCenterX(), ak);
      this._camZ = lerp(this._camZ, (this._modelH * camCfg.camZMul) / this._userZoom, ck);
      // Gently lower camera focus when zoomed out (< 0.85) so full head-to-toe including shoes fits comfortably.
      const fullBodyBias = this._userZoom < 0.85 ? (0.85 - this._userZoom) * 0.42 : 0;
      const focusRatio = Math.max(0.50, camCfg.focusRatio - fullBodyBias);
      this._camY = lerp(this._camY, this._modelMinY + this._modelH * focusRatio, ck);
      const fovRad = THREE.MathUtils.degToRad(this._camera.fov);
      const visH = 2 * this._camZ * Math.tan(fovRad / 2);
      const visW = visH * this._camera.aspect;
      worldX = (this._ax - 0.5 + this._userOffsetX) * visW;
      const worldY = this._userOffsetY * visH;
      vrm.scene.position.set(worldX - this._modelCenterX, worldY, 0);
      vrm.scene.rotation.y = this._baseYaw;
      vrm.scene.scale.setScalar(this._normScale || 1.0);
      this._camera.position.set(0, this._camY, this._camZ);
      this._camera.lookAt(0, this._camY - (tier === "closeup" ? 0.02 : 0.03), 0);
      const vCfg = VISUAL_PRESETS[this._visualStyle] || VISUAL_PRESETS.anime;
      if (this._faceFill) {
        this._faceFill.position.set(worldX + 0.14, this._camY + 0.10, 1.35);
        this._faceFill.intensity = lerp(this._faceFill.intensity, tier === "closeup" ? vCfg.faceFillClose : vCfg.faceFill, ck);
      }
      if (this._rimLight) this._rimLight.intensity = lerp(this._rimLight.intensity, vCfg.rim, ck);
    } else {
      const camCfg = isClose ? CLOSEUP_CAM : ROOM_CAM;
      const ak = springK(4.2, dt);
      this._ax = lerp(this._ax, isClose ? 0.34 : this._tx, ak);
      this._ay = lerp(this._ay, this._ty, ak);
      this._asc = lerp(this._asc, this._tsc, ak);
      this._camZ = lerp(this._camZ, this._modelH * camCfg.camZMul, sk);
      this._camY = lerp(this._camY, this._modelMinY + this._modelH * camCfg.focusRatio, sk);
      const fovRad = THREE.MathUtils.degToRad(this._camera.fov);
      const visH = 2 * this._camZ * Math.tan(fovRad / 2);
      const visW = visH * this._camera.aspect;
      worldX = (this._ax - 0.5) * visW;
      const bottomDrop = isClose ? 0 : (this._camY - visH * 0.5) - this._modelH * 0.22;
      vrm.scene.position.set(worldX - this._modelCenterX, isClose ? 0 : Math.min(0, bottomDrop), 0);
      vrm.scene.rotation.y = this._baseYaw;
      vrm.scene.scale.setScalar((this._normScale || 1.0) * this._asc);
      this._camera.position.set(0, this._camY, this._camZ);
      this._camera.lookAt(0, this._camY - (isClose ? 0.02 : 0.03), 0);
      if (this._faceFill) {
        this._faceFill.position.set(worldX, this._camY + 0.08, 1.35);
        this._faceFill.intensity = lerp(this._faceFill.intensity, isClose ? 0.92 : 0.32, sk);
      }
      if (this._rimLight) this._rimLight.intensity = lerp(this._rimLight.intensity, 0.24, sk);
    }

    const nowMs = performance.now();
    const oneShotActive = Boolean(this._motion.isOneShotActive && this._motion.isOneShotActive());
    if (this._wasOneShotActive && !oneShotActive) this._lastGestureEndMs = nowMs;
    this._wasOneShotActive = oneShotActive;
    if (DECAY_MOODS.has(this._exprCanon) && this._state !== "SPEAKING" && this._mouthTarget < 0.05 && this._mouthCur < 0.05 && !oneShotActive) {
      const fastMouthRelax = MOUTH_OPEN_DECAY_MOODS.has(this._exprCanon);
      const baseRefMs = this._wasVoicedTurn ? this._lastSpeakEndMs : this._exprSetAt;
      const refMs = fastMouthRelax ? Math.max(baseRefMs, this._lastGestureEndMs) : baseRefMs;
      const relaxWaitMs = fastMouthRelax ? RELAX_MOUTH_OPEN_MS : (this._wasVoicedTurn ? RELAX_AFTER_SPEECH_MS : RELAX_AFTER_IDLE_MS);
      if (refMs > 0 && nowMs - refMs >= relaxWaitMs) {
        this.setExpression("soft_smile", undefined, { react: false, decayed: true, softRelax: fastMouthRelax });
      }
    }

    const lookAtUser = this._state !== "THINKING" && (isClose || this.isPortrait() || this._state === "LISTENING" || this._state === "SPEAKING" || this._userTyping || nowMs < this._gazeUserUntil);
    const hk = springK(6.8, dt);
    this._curTilt = lerp(this._curTilt, this._targetTilt, hk);
    this._exprHeadCur.pitch = lerp(this._exprHeadCur.pitch, this._exprHeadTarget.pitch, hk);
    this._exprHeadCur.yaw = lerp(this._exprHeadCur.yaw, this._exprHeadTarget.yaw, hk);
    this._exprHeadCur.tilt = lerp(this._exprHeadCur.tilt, this._exprHeadTarget.tilt, hk);
    this._bounceCur = lerp(this._bounceCur, this._bounceTarget, hk);
    const tiltGain = this._state === "SPEAKING" ? 1.15 : 1.0;
    if (this._motion.setHeadOffset) this._motion.setHeadOffset(this._exprHeadCur.pitch, this._exprHeadCur.yaw, this._exprHeadCur.tilt * tiltGain, this._bounceCur);
    else this._motion.setHeadTilt(this._curTilt * tiltGain);
    this._motion.setMouthLevel(this._mouthCur);
    if (this._motion.setCloseup) this._motion.setCloseup(isClose);
    if (this._motion.setLookAtUser) this._motion.setLookAtUser(lookAtUser);
    this._motion.update(vrm, dt);

    const eyk = springK(6.5, dt);
    this._exprEyeCur.x = lerp(this._exprEyeCur.x, this._exprEyeTarget.x, eyk);
    this._exprEyeCur.y = lerp(this._exprEyeCur.y, this._exprEyeTarget.y, eyk);
    const isDanceSpin = DANCE_CLIPS.has(this._motion.activeClipName?.() || "");
    this._lookWeight = lerp(this._lookWeight, isDanceSpin ? 0 : 1, springK(5.0, dt));
    if (this._lookObj && vrm.lookAt) {
      if (this._lookWeight > 0.08) {
        vrm.lookAt.target = this._lookObj;
        updateMicroGaze(this._gazeState, {
          mode: this._state,
          t: this._t,
          dt,
          lookAtUser,
          activityGaze: ACTIVITY_GAZE[this._anchorId] || { yaw: 0.30, pitch: -0.10 },
        });
        this._idleYaw = this._gazeState.idleYaw;
        this._idlePitch = this._gazeState.idlePitch;
        const gazeYaw = (this._idleYaw + this._exprEyeCur.x) * this._lookWeight;
        const gazePitch = (this._idlePitch + this._exprEyeCur.y) * this._lookWeight;
        if (this.isModeB()) {
          this._lookTarget.set(this._camera.position.x + gazeYaw, this._camera.position.y + gazePitch - 0.2, this._camera.position.z);
        } else {
          this._lookTarget.set(worldX + gazeYaw, this._camY + gazePitch, this._camZ + 0.5);
        }
        this._lookObj.position.lerp(this._lookTarget, springK(3.2, dt));
      } else {
        vrm.lookAt.target = null;
        if (typeof vrm.lookAt.reset === "function") vrm.lookAt.reset();
        else vrm.lookAt.applier?.applyYawPitch?.(0, 0);
      }
    }

    const em = vrm.expressionManager;
    if (em) {
      const rate = this._mouthTarget > this._mouthCur ? 0.62 : 0.30;
      this._mouthCur = lerp(this._mouthCur, this._mouthTarget, rate);
      if (this._mouthTarget === 0 && this._mouthCur < 0.02) this._mouthCur = 0;
      const m = this._mouthCur > 0 ? Math.pow(this._mouthCur, 0.65) : 0;
      const ek = springK(this._softRelaxActive ? 2.2 : 9.0, dt);
      const voicedBoost = this._state === "SPEAKING" ? VOICED_EXPR_BOOST : 1.0;
      for (const name of EXPR_KEYS) {
        let tgt = Number(this._targetBlend[name] || 0);
        // Voiced upper-face floor boost so spoken Kokoro turns stay expressive.
        if (voicedBoost > 1.0 && UPPER_FACE_BOOST_KEYS.has(name)) tgt = Math.min(1.0, tgt * voicedBoost);
        const vocalGain = this.isPortrait() ? 1.45 : 1.0;
        if (this._state === "THINKING" && name === "lookUp") tgt = Math.max(tgt, 0.28 + Math.sin(this._t * 1.1) * 0.06);
        if (m > 0.12 && name === "happy") tgt = Math.min(0.92, tgt + m * 0.14 * vocalGain);
        this._curBlend[name] = lerp(Number(this._curBlend[name] || 0), tgt, ek);
        this._setExprCompat(em, name, this._curBlend[name]);
      }
      const baseBlink = Number(this._targetBlend.blink || 0);
      const tgtBlinkL = Number(this._targetBlend.blinkLeft || 0);
      const tgtBlinkR = Number(this._targetBlend.blinkRight || 0);
      // Rank 1 override: suppress auto-blink during wink, eyes_closed, super_happy, sleepy, or eyelid > 0.35.
      const suppressAutoBlink = BLINK_SUPPRESS_MOODS.has(this._exprCanon) || baseBlink > 0.35 || tgtBlinkL > 0.25 || tgtBlinkR > 0.25;
      const pauseAutoBlink = this._exprCanon === "wink" || baseBlink > 0.5 || suppressAutoBlink;
      let blinkTarget = baseBlink;
      if (pauseAutoBlink) {
        this._blinkT = -1; this._doubleBlink = false;
      } else {
        if (this._t >= this._nextBlink && this._blinkT < 0) {
          this._blinkT = 0; this._doubleBlink = Math.random() < 0.22;
          this._nextBlink = this._t + 2.6 + Math.random() * 3.4;
        }
        if (this._blinkT >= 0) {
          this._blinkT += dt;
          const dur = this._doubleBlink ? 0.34 : 0.16;
          if (this._blinkT >= dur) { this._blinkT = -1; this._doubleBlink = false; }
          else if (!this._doubleBlink) blinkTarget = Math.max(blinkTarget, Math.sin((this._blinkT / 0.16) * Math.PI));
          else {
            const p = this._blinkT < 0.14 ? this._blinkT / 0.14 : (this._blinkT > 0.20 ? (this._blinkT - 0.20) / 0.14 : 0);
            blinkTarget = Math.max(blinkTarget, p > 0 ? Math.sin(Math.min(1, p) * Math.PI) : 0);
          }
        }
      }
      const bk = (this._blinkT >= 0 || this._exprCanon === "wink") ? 1.0 : ek;
      this._curBlink = lerp(this._curBlink, blinkTarget, bk);
      this._curBlinkLeft = lerp(this._curBlinkLeft, tgtBlinkL, ek);
      this._curBlinkRight = lerp(this._curBlinkRight, tgtBlinkR, ek);
      this._setExprCompat(em, "blink", this._curBlink);
      this._setExprCompat(em, "blinkLeft", this._curBlinkLeft);
      this._setExprCompat(em, "blinkRight", this._curBlinkRight);
      const visTargets = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
      const mouthOpen = this._mouthCur;
      if (this._visemes.length > 0 && (this._state === "SPEAKING" || m > 0.02)) {
        const elMs = nowMs - this._visemeStartMs;
        let activeV = null;
        for (let i = 0; i < this._visemes.length; i++) {
          if (Number(this._visemes[i].t) <= elMs) activeV = this._visemes[i];
          else break;
        }
        if (activeV && activeV.v && activeV.v !== "sil") {
          const w = Math.max(0, Math.min(1, Number(activeV.w) || 0.7));
          const energy = m > 0.04 ? (0.45 + m * 0.55) : 0.65;
          if (activeV.v in visTargets) visTargets[activeV.v] = Math.min(1, w * energy);
        }
      } else if (mouthOpen >= 0.05) {
        const active = m > 0.08;
        visTargets.aa = active ? m * (0.72 + 0.26 * Math.sin(this._t * 16.5)) : m * 0.5;
        visTargets.oh = active ? m * Math.max(0, Math.sin(this._t * 11.2 + 1.1)) * 0.52 : 0;
        visTargets.ih = active ? m * Math.max(0, Math.cos(this._t * 13.4)) * 0.38 : 0;
      } else {
        // Clamp idleMouth weights to 0 whenever mouthOpen >= 0.05 (handled above).
        for (const vn of VIS_KEYS) {
          visTargets[vn] = mouthOpen >= 0.05 ? 0 : Number(this._idleMouthTarget[vn] || 0);
        }
      }
      const vk = springK(mouthOpen >= 0.05 ? 18.0 : 8.5, dt);
      for (const vn of VIS_KEYS) {
        this._visemeCur[vn] = lerp(this._visemeCur[vn] || 0, visTargets[vn], vk);
        try { em.setValue(vn, this._visemeCur[vn]); } catch (_e) {}
      }
    }

    if (vrm.springBoneManager) {
      const fading = Boolean(this._motion.isCrossFading?.());
      const windX = fading ? 0 : Math.sin(this._t * 0.9) * 0.015;
      const windZ = fading ? 0 : Math.cos(this._t * 0.6) * 0.008;
      for (const j of vrm.springBoneManager.joints || []) {
        if (j?.settings?.gravityDir) j.settings.gravityDir.set(windX, -1, windZ).normalize();
      }
    }
    vrm.update(dt);
  }

  destroy() {
    this._disposed = true;
    this.cancelShowcase();
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
    this._renderMode = "2d"; this._editMode = false; this._pinMode = false; this._syncPointerEvents();
    window.removeEventListener("resize", this._onResize);
    document.removeEventListener("visibilitychange", this._onVis);
    if (this._motion && typeof this._motion.dispose === "function") this._motion.dispose();
    this._clearWorld();
    if (this._renderer) { this._renderer.dispose(); this._renderer = null; }
    this._scene = this._camera = this._vrm = this._faceFill = null;
  }
}
