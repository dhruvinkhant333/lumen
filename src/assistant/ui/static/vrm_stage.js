// Offline 2D-Anime MToon cel-shaded 3D .vrm stage (Mode A: 2D wallpaper, Mode B: ink-outlined 3D world).
// RTX 3050 6GB guardrails: pixelRatio<=1.5, 30/60 FPS, document.hidden pause, full world dispose.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { VRMMotionController } from "./vrm_motion.js";
import { PORTRAIT_DISTANCE_TIERS, computeStageCenterX, computeWorldPivotBias, resolvePortraitTier, updateMicroGaze } from "./vrm_camera.js";
import { buildStarterAnimeRoom, loadGlbToonWorld, disposeWorld, sampleGroundY, probeObstacle, fogColorForSlot } from "./world_3d.js";
import {
  EXPR_KEYS, VIS_KEYS, VRM0_MAP, BLINK_VRM0_ALIASES, EXPR_ALIASES,
  DECAY_MOODS, MOUTH_OPEN_DECAY_MOODS, BLINK_SUPPRESS_MOODS, UPPER_FACE_BOOST_KEYS,
  VOICED_EXPR_BOOST, RELAX_MOUTH_OPEN_MS, RELAX_AFTER_SPEECH_MS, RELAX_AFTER_IDLE_MS,
  getExprCompatNames, clampBlend, setExprCompat, resolveExpressionState,
  checkExpressionDecay, stepAutoBlink, computeVisemeTargets,
} from "./vrm_expressions.js";
import { VISUAL_STYLE_KEY, VISUAL_PRESETS, loadSavedVisualStyle, applyAnimeCelStyle, createLightRig, applyVisualStyle } from "./vrm_lighting.js";
import {
  PORTRAIT_VIEW_KEY, loadPortraitView, savePortraitView, syncStagePointerEvents,
  handleStagePtrDown, handleStagePtrMove, handleStagePtrUp, handleStageWheel,
  applyView3dState, getView3dStatePayload, pickWorldPointAt,
} from "./vrm_input.js";

export {
  EXPR_KEYS, VIS_KEYS, VRM0_MAP, BLINK_VRM0_ALIASES, EXPR_ALIASES,
  DECAY_MOODS, MOUTH_OPEN_DECAY_MOODS, BLINK_SUPPRESS_MOODS, UPPER_FACE_BOOST_KEYS,
  VOICED_EXPR_BOOST, RELAX_MOUTH_OPEN_MS, RELAX_AFTER_SPEECH_MS, RELAX_AFTER_IDLE_MS,
  getExprCompatNames, clampBlend,
  VISUAL_STYLE_KEY, VISUAL_PRESETS, applyAnimeCelStyle,
  PORTRAIT_VIEW_KEY,
};

const IDLE_FRAME_MS = 1000 / 30;
const ACTIVE_FRAME_MS = 1000 / 60;
const GAZE_HOLD_MS = 3200;
const WALK_SPEED = 1.1;
const DANCE_CLIPS = new Set(["dance", "hip_hop", "wave_dance", "samba", "uprock", "breakdance", "backflip", "run_flip"]);
const ROOM_CAM = { camZMul: 4.55, focusRatio: 0.64 };
const CLOSEUP_CAM = { camZMul: 0.90, focusRatio: 0.80 };
const PORTRAIT_CAM = { camZMul: 1.24, focusRatio: 0.83, xOffset: 0.33 };
const PORTRAIT_CLOSE_CAM = { camZMul: 0.96, focusRatio: 0.85, xOffset: 0.33 };
const ANCHOR_ALIAS = { study_desk: "desk", lounge_spot: "bed", lounge: "bed", couch: "bed", sofa: "bed" };
const ACTIVITY_GAZE = {
  desk: { yaw: 0.42, pitch: -0.22 }, window: { yaw: -0.58, pitch: 0.08 }, bed: { yaw: 0.25, pitch: -0.14 },
  workbench: { yaw: 0.45, pitch: -0.20 }, monitors: { yaw: -0.35, pitch: -0.05 }, whiteboard: { yaw: 0.30, pitch: 0.06 },
  bench: { yaw: -0.28, pitch: -0.12 }, railing: { yaw: 0.50, pitch: 0.02 },
};
const lerp = (a, b, t) => a + (b - a) * t;
const springK = (lambda, dt) => 1 - Math.exp(-lambda * dt);
function lerpAngle(a, b, t) {
  let d = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (d < -Math.PI) d += Math.PI * 2;
  return a + d * t;
}

export class VRMStage {
  constructor(canvas, opts = {}) {
    this._canvas = canvas;
    this._entityId = opts.entityId || "aria";
    this._vrmUrl = opts.vrmUrl || "/api/entities/aria/avatar";
    this._exprUrl = opts.exprUrl || "/api/entities/aria/expressions";
    this._renderer = this._scene = this._camera = this._vrm = this._raf = this._lookObj = null;
    this._ambientLight = this._hemiLight = this._keyLight = this._faceFill = this._rimLight = null;
    this._visualStyle = loadSavedVisualStyle();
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
    this._onPtrDown = (e) => handleStagePtrDown(this, e);
    this._onPtrMove = (e) => handleStagePtrMove(this, e);
    this._onPtrUp = (e) => handleStagePtrUp(this, e);
    this._onWheel = (e) => handleStageWheel(this, e);
    this._onDblClick = () => { if (this.isPortrait() && !this._pinMode) this.resetPortraitView(); };
    this._onCtx = (e) => { if (this.isModeB()) e.preventDefault(); };
  }

  _loadPortraitView() {
    const view = loadPortraitView();
    this._userOffsetX = view.x; this._userOffsetY = view.y; this._userZoom = view.zoom;
  }
  _savePortraitView() { savePortraitView(this._userOffsetX, this._userOffsetY, this._userZoom); }

  resetPortraitView() {
    this._userOffsetX = 0; this._userOffsetY = 0; this._userZoom = 1.0;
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

  previewExpression(name) { this.setExpression(name, undefined, { react: false, preview: true }); }

  setVisualStyle(styleName) {
    this._visualStyle = applyVisualStyle(
      this._renderer,
      { ambientLight: this._ambientLight, hemiLight: this._hemiLight, keyLight: this._keyLight, faceFill: this._faceFill, rimLight: this._rimLight },
      this._vrm?.scene,
      styleName,
    );
    return this._visualStyle;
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
    this._entityId = nextEntity; this._vrmUrl = baseUrl;
    this._loadVrmScene(nextVrm, gltf.scene);
    this._vrm = nextVrm; this._scene.add(nextVrm.scene);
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
    Object.assign(this, (() => {
      const rig = createLightRig(this._scene, this._visualStyle);
      return { _ambientLight: rig.ambientLight, _hemiLight: rig.hemiLight, _keyLight: rig.keyLight, _faceFill: rig.faceFill, _rimLight: rig.rimLight };
    })());

    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await new Promise((resolve, reject) => loader.load(this._vrmUrl, resolve, undefined, reject));
    if (this._disposed) return false;
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error("Loaded GLB did not contain VRM metadata.");
    this._loadVrmScene(vrm, gltf.scene);

    this._vrm = vrm; this._scene.add(vrm.scene);
    if (this._motion.setPortraitMode) this._motion.setPortraitMode(this.isPortrait());
    if (this.isPortrait()) {
      this._camera.fov = 22; this._camera.updateProjectionMatrix();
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
  _syncPointerEvents() { syncStagePointerEvents(this); }
  setEditMode(on) { this._editMode = Boolean(on) && this.isModeB(); this._drag = null; this._syncPointerEvents(); }
  setFloorOffset(val) {
    const n = Math.max(-2.0, Math.min(2.0, Number(val) || 0));
    this._floorOffset = n;
    if (this._world?.group) this._world.group.position.y = n;
  }
  _applyView3d(v3) { applyView3dState(this, v3); }
  getView3dState() { return getView3dStatePayload(this); }
  resetView3d() { this._applyView3d(null); return this.getView3dState(); }
  pickWorldPoint(clientX, clientY, keepY = false) { return pickWorldPointAt(this, clientX, clientY, keepY); }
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
  getProjectedBones() {
    if (!this._vrm?.humanoid || !this._camera || !this._canvas) return null;
    const rect = this._canvas.getBoundingClientRect();
    if (!rect || rect.width < 10 || rect.height < 10) return null;
    this._vrm.scene.updateMatrixWorld(true);
    const out = {};
    let headWorld = null;
    for (const name of ["head", "neck", "chest", "leftUpperArm", "rightUpperArm", "leftHand", "rightHand"]) {
      const node = this._vrm.humanoid.getNormalizedBoneNode?.(name);
      if (!node) continue;
      node.getWorldPosition(this._projVec);
      if (name === "head") headWorld = this._projVec.clone();
      this._projVec.project(this._camera);
      if (this._projVec.z < -1 || this._projVec.z > 1) continue;
      out[name] = {
        x: rect.left + (this._projVec.x * 0.5 + 0.5) * rect.width,
        y: rect.top + (-this._projVec.y * 0.5 + 0.5) * rect.height,
      };
    }
    if (headWorld) {
      this._projVec.set(headWorld.x, headWorld.y + 0.22, headWorld.z).project(this._camera);
      if (this._projVec.z >= -1 && this._projVec.z <= 1) {
        out.headTop = {
          x: rect.left + (this._projVec.x * 0.5 + 0.5) * rect.width,
          y: rect.top + (-this._projVec.y * 0.5 + 0.5) * rect.height,
        };
      }
    }
    return out;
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
    const ok = this._motion.playGesture ? this._motion.playGesture(gesture) : false;
    if (ok) this.triggerReaction(2800);
    return ok;
  }
  applySyncedBeat({ expression = null, blend = undefined, gesture = null, reactMs = 3200 } = {}) {
    let didGesture = false;
    if (expression) this.setExpression(expression, blend, { react: false });
    if (gesture) didGesture = Boolean(this.playGesture(gesture));
    if ((expression && String(expression).toLowerCase() !== "thinking") || didGesture) {
      this.triggerReaction(reactMs);
    }
    return didGesture;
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
    if (this._state === "SPEAKING" || this._state === "LISTENING") this._gazeUserUntil = performance.now() + GAZE_HOLD_MS;
    else if (this._state === "THINKING") this.setExpression("thinking", undefined, { react: false });
    else if (this._state === "IDLE" && this._exprCanon === "thinking") this.setExpression("soft_smile", undefined, { react: false });
  }

  _clearWorld() {
    if (this._world) { disposeWorld(this._world); this._world = null; }
    this._worldKey = ""; this._anchors3d = [];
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
        this._walking = false; this._snapped3d = false; this._worldKey = "portrait";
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
    this._renderMode = mode; this._worldKey = wantKey;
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
    this._world = built; this._anchors3d = built.anchors3d || [];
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
    if (!pool.length) return { id: "center", pos: this._world?.spawnPoint || [0, 0, 0], yaw: 0.25, posture: "standing_window" };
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
      this._pos3d.copy(this._dst3d); this._yaw3d = this._dstYaw3d;
      this._walking = false; this._snapped3d = true;
      this._motion.setPosture(this._posture);
    } else if (this._pos3d.distanceTo(this._dst3d) > 0.12) {
      this._walking = true; this._motion.setPosture("walk");
    } else {
      this._walking = false; this._motion.setPosture(this._posture);
    }
  }

  setLife(life) {
    if (!life || typeof life !== "object") return;
    if (life.anchor_id && this._anchorId && life.anchor_id !== this._anchorId) {
      this._viewLocked = false; this._viewMode = "room";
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
    if (this._mouthTarget > 0.04) { this._idleSince = performance.now(); this._wasVoicedTurn = true; }
    else if (prev > 0.04 && this._mouthTarget <= 0.04) this._lastSpeakEndMs = performance.now();
    if (this._mouthTarget === 0 && this._state !== "SPEAKING") this._visemes = [];
  }
  setVisemes(visemes) { this._visemes = Array.isArray(visemes) ? visemes.slice() : []; this._visemeStartMs = performance.now(); }
  pushVisemes(visemes) {
    if (!Array.isArray(visemes) || !visemes.length) return;
    this._visemes = visemes.slice(); this._visemeStartMs = performance.now();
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
      if (idx === 0) this.setExpression(expr, undefined, { react: true, showcase: true });
      else {
        const tid = setTimeout(() => { if (!this._disposed) this.setExpression(expr, undefined, { react: true, showcase: true }); }, idx * step);
        this._showcaseTimers.push(tid);
      }
    });
  }

  setExpression(name, spec, opts = {}) {
    if (!opts.showcase && !opts.decayed) this.cancelShowcase();
    const st = resolveExpressionState(name, spec, this._expressions, this._disabledExpressions, opts);
    this._exprName = st.key; this._exprCanon = st.canon;
    this._targetBlend = st.targetBlend;
    this._exprHeadTarget = st.headTarget; this._targetTilt = st.tilt;
    this._exprEyeTarget = st.eyeTarget;
    this._idleMouthTarget = st.idleMouthTarget;
    this._bounceTarget = st.bounceTarget;
    this._exprSetAt = performance.now();
    this._softRelaxActive = Boolean(opts.softRelax);
    if (!opts.decayed) this._wasVoicedTurn = false;
    if (opts.react !== false && st.canon !== "thinking") this.triggerReaction(3000);
  }

  _setExprCompat(em, name, val) { setExprCompat(em, name, val); }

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
        this._scene.fog.color.setHex(fc); this._renderer.setClearColor(fc, 1);
      }
      if (this._walking) {
        const dx = this._dst3d.x - this._pos3d.x, dz = this._dst3d.z - this._pos3d.z;
        const dist = Math.hypot(dx, dz);
        const speed = this._world?.isGlb ? 1.25 : WALK_SPEED;
        if (dist <= speed * dt + 0.04) {
          this._pos3d.x = this._dst3d.x; this._pos3d.z = this._dst3d.z;
          this._walking = false; this._motion.setPosture(this._posture);
        } else {
          const dirX = dx / dist, dirZ = dz / dist;
          if (this._world?.isGlb && probeObstacle(this._world.colliders, this._pos3d, dirX, dirZ, 0.45)) {
            this._walking = false; this._motion.setPosture("standing_window");
          } else {
            this._pos3d.x += dirX * speed * dt; this._pos3d.z += dirZ * speed * dt;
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
        wantPos = this._roomCamPos; wantLook = this._roomCamTarget;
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
      const ak = springK(4.4, dt), ck = springK(tier === "closeup" ? 4.8 : 3.2, dt);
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
      vrm.scene.position.set(worldX - this._modelCenterX, this._userOffsetY * visH, 0);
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
    checkExpressionDecay(this, nowMs, oneShotActive);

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
          mode: this._state, t: this._t, dt, lookAtUser,
          activityGaze: ACTIVITY_GAZE[this._anchorId] || { yaw: 0.30, pitch: -0.10 },
        });
        this._idleYaw = this._gazeState.idleYaw; this._idlePitch = this._gazeState.idlePitch;
        const gazeYaw = (this._idleYaw + this._exprEyeCur.x) * this._lookWeight;
        const gazePitch = (this._idlePitch + this._exprEyeCur.y) * this._lookWeight;
        if (this.isModeB()) this._lookTarget.set(this._camera.position.x + gazeYaw, this._camera.position.y + gazePitch - 0.2, this._camera.position.z);
        else this._lookTarget.set(worldX + gazeYaw, this._camY + gazePitch, this._camZ + 0.5);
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
        if (voicedBoost > 1.0 && UPPER_FACE_BOOST_KEYS.has(name)) tgt = Math.min(1.0, tgt * voicedBoost);
        const vocalGain = this.isPortrait() ? 1.45 : 1.0;
        if (this._state === "THINKING" && name === "lookUp") tgt = Math.max(tgt, 0.28 + Math.sin(this._t * 1.1) * 0.06);
        if (m > 0.12 && name === "happy") tgt = Math.min(0.92, tgt + m * 0.14 * vocalGain);
        this._curBlend[name] = lerp(Number(this._curBlend[name] || 0), tgt, ek);
        this._setExprCompat(em, name, this._curBlend[name]);
      }
      const { blinkTarget, tgtBlinkL, tgtBlinkR } = stepAutoBlink(this, dt);
      const bk = (this._blinkT >= 0 || this._exprCanon === "wink") ? 1.0 : ek;
      this._curBlink = lerp(this._curBlink, blinkTarget, bk);
      this._curBlinkLeft = lerp(this._curBlinkLeft, tgtBlinkL, ek);
      this._curBlinkRight = lerp(this._curBlinkRight, tgtBlinkR, ek);
      this._setExprCompat(em, "blink", this._curBlink);
      this._setExprCompat(em, "blinkLeft", this._curBlinkLeft);
      this._setExprCompat(em, "blinkRight", this._curBlinkRight);
      const visTargets = computeVisemeTargets(this, m, nowMs);
      const vk = springK(this._mouthCur >= 0.05 ? 18.0 : 8.5, dt);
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
