// Layered anime skeletal + .vrma mocap motion engine for VRM normalized humanoid bones.
// Arms strictly lowered: leftUpperArm.z=-drop, rightUpperArm.z=+drop (1.12..1.28 rad); Y-only elbow flex.

import * as THREE from "three";
import { VrmaClipManager, resolveGestureName } from "./vrm_vrma.js";

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const CROSSFADE_S = 0.35, THINK_DELAY_S = 1.8;
const FINGER_BONES = [
  "leftIndexProximal", "leftIndexIntermediate", "leftMiddleProximal", "leftMiddleIntermediate",
  "leftRingProximal", "leftRingIntermediate", "leftLittleProximal", "leftLittleIntermediate",
  "rightIndexProximal", "rightIndexIntermediate", "rightMiddleProximal", "rightMiddleIntermediate",
  "rightRingProximal", "rightRingIntermediate", "rightLittleProximal", "rightLittleIntermediate",
];
const POSTURE_BASES = {
  at_desk:         { spineX: 0.03,  armDrop: 1.18, armFwd: -0.08, elbowY: 0.24, shoulderDrop: 0.04, handZ: 0.05 },
  seated_relaxed:  { spineX: -0.02, armDrop: 1.22, armFwd: -0.05, elbowY: 0.18, shoulderDrop: 0.05, handZ: 0.04 },
  standing_window: { spineX: -0.01, armDrop: 1.24, armFwd: -0.04, elbowY: 0.12, shoulderDrop: 0.03, handZ: 0.03 },
  walk:            { spineX: 0.04,  armDrop: 1.26, armFwd: 0.00,  elbowY: 0.18, shoulderDrop: 0.03, handZ: 0.03 },
};
const POSTURE_ALIASES = {
  seated_alert: "at_desk", seated_focused: "at_desk", leaning_in: "at_desk", study_desk: "at_desk",
  seated_cozy: "seated_relaxed", soft_rest: "seated_relaxed", lounge_spot: "seated_relaxed",
  leaning_back: "standing_window", standing_relaxed: "standing_window",
  standing_focused: "standing_window", relaxed_upright: "standing_window",
};
const STATES = new Set(["idle", "listening", "thinking", "speaking", "greeting"]);
const normPosture = (raw) => { const k = String(raw || "at_desk").toLowerCase(); return POSTURE_BASES[k] ? k : (POSTURE_ALIASES[k] || "at_desk"); };
const setRot = (node, x, y, z, k, s = 1) => { if (!node) return; node.rotation.x = lerp(node.rotation.x, x * s, k); node.rotation.y = lerp(node.rotation.y, y, k); node.rotation.z = lerp(node.rotation.z, z * s, k); };

export class VRMMotionController {
  constructor() {
    this._t = 0; this._state = "idle"; this._posture = "at_desk";
    this._greetTimer = 0; this._reactTimer = 0; this._thinkElapsed = 0; this._headTilt = 0; this._headPitch = 0; this._headYaw = 0; this._exprBounce = 0; this._mouth = 0;
    this._closeup = false; this._lookAtUser = false; this._roomMode = false; this._portraitMode = false; this._typing = false;
    this._clips = new Map(); this._actions = new Map(); this._mixer = null; this._curAction = null; this._curKey = ""; this._manualClip = "";
    this._vrma = new VrmaClipManager(CROSSFADE_S);
    this._nextGlance = 2.6 + Math.random() * 2.4;
    this._glanceYaw = 0.22; this._glancePitch = -0.06; this._baseHipsY = null;
  }

  registerClip(state, clip, opts = {}) { const key = resolveGestureName(state); if (!key || !clip) return; this._clips.set(key, clip); this._vrma.registerClip(key, clip, opts); if (this._mixer) this._actions.set(key, this._mixer.clipAction(clip)); }
  hasCustomClip(state) { const k = resolveGestureName(state); return Boolean(this._clips.has(k) || this._vrma.hasClip(k)); }
  hasActiveClip() { return Boolean(this._vrma.hasActiveClip() || (this._curAction && this._curKey)); }
  activeClipName() { return this._vrma.activeName?.() || ""; }
  isOneShotActive() { return Boolean(this._vrma.isOneShotActive?.()); }
  isCrossFading() { return Boolean(this._vrma.isCrossFading?.()); }
  setDisabledClips(names) { this._vrma.setDisabledClips?.(names); for (const k of Array.from(this._clips.keys())) if (this._vrma.isDisabled?.(k)) this._clips.delete(k); if (this._curKey && this._vrma.isDisabled?.(this._curKey)) { this._curKey = this._vrma.activeName(); this._curAction = null; } }
  getClip(state) { const k = resolveGestureName(state); return this._clips.get(k) || this._vrma.getClip(k) || null; }
  playClipByStem(stem, opts = {}) {
    const key = resolveGestureName(stem);
    if (!key || (!this._clips.has(key) && !this._vrma.hasClip(key)) || !this._mixer) return false;
    if (this._vrma.play(key, { fadeDuration: CROSSFADE_S, ...opts })) { this._curKey = this._vrma.activeName(); this._curAction = this._vrma.getMixer()?.clipAction?.(this.getClip(key)) || null; return true; }
    const act = this._actions.get(key) || this._mixer.clipAction(this._clips.get(key));
    this._actions.set(key, act);
    if (this._curAction && this._curAction !== act) this._curAction.fadeOut(CROSSFADE_S);
    act.reset().fadeIn(CROSSFADE_S).play(); this._curAction = act; this._curKey = key;
    return true;
  }
  clearManualClip() { this._manualClip = ""; }
  playGesture(gesture) {
    const key = resolveGestureName(gesture); if (!key) return false; this._thinkElapsed = 0;
    if (key === "idle") { this._manualClip = ""; return this._vrma.hasClip("idle") ? this.playClipByStem("idle") : true; }
    if (this._vrma.hasClip(key)) { const ok = this.playClipByStem(key); if (ok) this._manualClip = this._vrma.isOneShotActive() ? "" : (this._vrma.activeName() || key); return ok; }
    if (key === "wave") { this.triggerGreeting(1.6); return false; } if (key === "nod" || key === "think") { this.triggerReaction(1.8); return false; } return false;
  }
  async ensureAndPlayGesture(gesture, entityId, vrm) { const res = await this._vrma.ensureClip(gesture, entityId, vrm); if (!res?.ok) return res; if (this._vrma.getClip(res.key)) this._clips.set(res.key, this._vrma.getClip(res.key)); return this.playGesture(res.key) ? { ok: true, key: res.key } : { ok: false, error: `Could not play ${gesture}.` }; }
  async loadVrmaClips(entityId, vrm) {
    if (!vrm?.scene || !entityId) return 0;
    this._mixer = this._vrma.attach(vrm) || this._mixer || new THREE.AnimationMixer(vrm.scene);
    // Delegates GLTFLoader + VRMAnimationLoaderPlugin/createVRMAnimationClip + fallback retargeting.
    const loaded = await this._vrma.loadForEntity(entityId, vrm);
    for (const [k, clip] of this._vrma._clips.entries()) this._clips.set(k, clip);
    return loaded;
  }
  dispose() {
    this._vrma.dispose();
    this._clips.clear(); this._actions.clear();
    this._mixer = null; this._curAction = null; this._curKey = ""; this._manualClip = ""; this._thinkElapsed = 0;
  }

  _pickClipKey(activeState) {
    if (this._vrma.isOneShotActive()) return this._vrma.activeName();
    if (this._manualClip && activeState === "idle" && this._vrma.hasClip(this._manualClip)) return this._manualClip;
    const seated = this._posture === "at_desk" || this._posture === "seated_relaxed";
    const cands = this._posture === "walk" ? ["walk"]
      : activeState === "greeting" ? ["wave", "greeting"]
      : activeState === "speaking" ? ["talk", "speaking"]
      : (activeState === "thinking" && this._thinkElapsed >= THINK_DELAY_S) ? ["think", "thinking"]
      : seated ? ["sit", "idle"] : ["idle"];
    return cands.find((k) => this._clips.has(k) || this._vrma.hasClip(k)) || "";
  }

  setState(next) { const s = String(next || "idle").toLowerCase(); if (s !== "thinking") this._thinkElapsed = 0; if (s === "speaking" || s === "listening" || s === "thinking") this._manualClip = ""; if (s === "greeting") this.triggerGreeting(); else this._state = STATES.has(s) ? s : "idle"; }
  setPosture(next) { this._posture = normPosture(next); }
  setRoomMode(on) { this._roomMode = Boolean(on); }
  setPortraitMode(on) { this._portraitMode = Boolean(on); }
  setHeadTilt(rad) { this._headTilt = clamp(Number(rad) || 0, -0.35, 0.35); }
  setHeadOffset(pitch = 0, yaw = 0, tilt = 0, bounce = 0) { this._headPitch = clamp(Number(pitch) || 0, -0.32, 0.32); this._headYaw = clamp(Number(yaw) || 0, -0.38, 0.38); this._headTilt = clamp(Number(tilt) || 0, -0.35, 0.35); this._exprBounce = clamp(Number(bounce) || 0, 0, 0.08); }
  setMouthLevel(level) { this._mouth = clamp(Number(level) || 0, 0, 1); }
  setCloseup(on) { this._closeup = Boolean(on); }
  setLookAtUser(on) { this._lookAtUser = Boolean(on); }
  setUserTyping(on) { this._typing = Boolean(on); }
  triggerGreeting(durationSec = 1.6) { this._greetTimer = Math.max(0.4, Number(durationSec) || 1.6); this._state = "greeting"; }
  triggerReaction(durationSec = 2.8) { this._reactTimer = Math.max(this._reactTimer, clamp(Number(durationSec) || 2.8, 0.8, 4.5)); }

  update(vrm, dt) {
    const h = vrm?.humanoid;
    if (!h) return;
    const step = clamp(Number(dt) || 0.016, 0.001, 0.08);
    this._t += step;
    if (this._greetTimer > 0 && (this._greetTimer -= step) <= 0) { this._greetTimer = 0; if (this._state === "greeting") this._state = "idle"; }
    if (this._reactTimer > 0) this._reactTimer = Math.max(0, this._reactTimer - step);
    const activeState = this._greetTimer > 0 ? "greeting" : this._state;
    this._thinkElapsed = activeState === "thinking" ? this._thinkElapsed + step : 0;
    const bone = (n) => h.getNormalizedBoneNode(n);
    const axis = vrm?.meta?.metaVersion === "0" ? -1 : 1;
    const head = bone("head");

    const clipKey = this._pickClipKey(activeState);
    if (clipKey && this._mixer) {
      if (!this._vrma.isOneShotActive() && clipKey !== this._curKey) this.playClipByStem(clipKey);
      this._vrma.update(step);
      this._curKey = this._vrma.activeName();
      if (this._vrma.hasActiveClip()) {
        // Let AnimationMixer own skeletal bones exclusively (no competing procedural head/chest jitter).
        return;
      }
    }
    if (this._curAction || this._vrma.hasActiveClip()) { this._vrma.releaseToProcedural(CROSSFADE_S); this._curAction = null; this._curKey = ""; }
    if (this.hasCustomClip(activeState) && (activeState !== "thinking" || this._thinkElapsed >= THINK_DELAY_S)) return;

    const base = POSTURE_BASES[this._posture] || POSTURE_BASES.at_desk;
    const t = this._t, breath = Math.sin(t * 1.55) + 0.3 * Math.sin(t * 0.78), sway = Math.sin(t * 0.52) + 0.38 * Math.sin(t * 0.29), k = clamp(step * 7.2, 0.06, 0.48);
    const hips = bone("hips"), spine = bone("spine"), chest = bone("chest");
    const lSh = bone("leftShoulder"), rSh = bone("rightShoulder"), lArm = bone("leftUpperArm"), rArm = bone("rightUpperArm");
    const lLow = bone("leftLowerArm"), rLow = bone("rightLowerArm"), lHand = bone("leftHand"), rHand = bone("rightHand");
    const lLeg = bone("leftUpperLeg"), rLeg = bone("rightUpperLeg"), lKnee = bone("leftLowerLeg"), rKnee = bone("rightLowerLeg");
    if (hips && this._baseHipsY === null) this._baseHipsY = hips.position.y;

    const reacting = this._reactTimer > 0, pGain = this._portraitMode ? 1.32 : 1.0;
    if (activeState === "idle" && !this._lookAtUser && !reacting) {
      if (t >= this._nextGlance) {
        const glanceUser = Math.random() < (this._portraitMode ? 0.52 : 0.22);
        this._nextGlance = t + (glanceUser ? 2.1 : 3.6 + Math.random() * 3.8);
        this._glanceYaw = glanceUser ? (Math.random() - 0.5) * 0.08 : (this._portraitMode ? (Math.random() - 0.5) * 0.16 : ((this._posture === "standing_window" ? -0.28 : 0.24) + (Math.random() - 0.5) * 0.16));
        this._glancePitch = glanceUser ? 0.01 : (this._portraitMode ? (Math.random() - 0.5) * 0.05 : ((this._posture === "at_desk" ? -0.10 : -0.02) + (Math.random() - 0.5) * 0.08));
      }
    } else {
      this._glanceYaw = lerp(this._glanceYaw, 0, k); this._glancePitch = lerp(this._glancePitch, 0, k);
    }

    let spineX = base.spineX + breath * (this._portraitMode ? 0.012 : 0.016), spineY = this._portraitMode ? 0 : sway * 0.026, spineZ = this._portraitMode ? 0 : sway * 0.018;
    let headX = this._glancePitch + this._headPitch + breath * (this._portraitMode ? 0.008 : 0.010), headY = this._glanceYaw + this._headYaw + (this._portraitMode ? 0 : sway * 0.0), headZ = this._portraitMode ? this._headTilt : (this._headTilt * pGain + Math.sin(t * 0.72) * 0.016);
    let lShZ = -(base.shoulderDrop + breath * 0.024), rShZ = base.shoulderDrop + breath * 0.024;
    let lArmX = base.armFwd - (this._portraitMode ? 0.09 + Math.sin(t * 0.75) * 0.025 : 0), lArmY = 0.0, lArmZ = -(base.armDrop + breath * 0.026);
    let rArmX = base.armFwd - (this._portraitMode ? 0.07 + Math.cos(t * 0.68) * 0.025 : 0), rArmY = 0.0, rArmZ = base.armDrop + breath * 0.026;
    let lElbow = base.elbowY + (this._portraitMode ? 0.18 : 0) + Math.sin(t * 0.88) * 0.06, rElbow = base.elbowY + (this._portraitMode ? 0.15 : 0) + Math.cos(t * 0.92) * 0.06;
    let lHandZ = -(base.handZ + Math.sin(t * 1.15) * 0.038), rHandZ = base.handZ + Math.cos(t * 1.05) * 0.038, hipBob = this._exprBounce > 0 ? Math.abs(Math.sin(t * 7.2)) * this._exprBounce : 0;

    if (activeState === "listening" || (this._typing && activeState === "idle")) {
      const lean = activeState === "listening" ? 0.068 : 0.052;
      spineX += lean; headX -= 0.032 - (activeState === "listening" ? Math.sin(t * 2.2) * 0.022 : 0); headZ += activeState === "listening" ? 0.088 : 0.064; lElbow += 0.12; rElbow += 0.12;
    } else if (activeState === "thinking") {
      const ponder = Math.sin(t * 1.15), drift = Math.cos(t * 0.78);
      spineX += 0.032 + breath * 0.014; headX -= 0.082 + ponder * 0.026; headY -= 0.092 + drift * 0.045; headZ += 0.135 + ponder * 0.028;
      lArmX = -0.14; rArmX = -0.18; lElbow = 0.28; rElbow = 0.42;
    } else if (activeState === "speaking") {
      const m = this._mouth, env = 0.55 + 0.45 * Math.sin(t * 1.85), cad = Math.sin(t * 4.2), cad2 = Math.cos(t * 2.9), nodBeat = Math.sin(t * 2.4) * 0.042, gain = (this._closeup || this._portraitMode) ? 1.35 : 1.0;
      const talk = Math.max(m, env * 0.62);
      spineX += 0.028 + talk * 0.036 + cad * 0.014; spineY += cad2 * 0.032; headX += m * 0.058 * gain * Math.sin(t * 5.8) + nodBeat; headZ += cad2 * 0.055 * gain * (0.4 + talk * 0.6);
      lArmZ = -(1.19 - talk * 0.065 * (0.5 + 0.5 * cad)); rArmZ = 1.19 - talk * 0.065 * (0.5 - 0.5 * cad);
      lArmX = clamp(lArmX - talk * 0.14 - Math.max(0, cad) * 0.05, -0.22, 0.06); rArmX = clamp(rArmX - talk * 0.16 - Math.max(0, -cad) * 0.05, -0.22, 0.06);
      lElbow = 0.26 + talk * 0.26 * (0.5 + 0.5 * cad); rElbow = 0.28 + talk * 0.26 * (0.5 - 0.5 * cad);
      lHandZ = -0.05 - talk * 0.062 * cad2; rHandZ = 0.05 + talk * 0.062 * cad;
    } else if (activeState === "greeting") {
      const nod = Math.sin(t * 5.2), wave = Math.sin(t * 7.8);
      spineX += 0.04; headZ += 0.10; headX += 0.05 * Math.max(0, nod);
      rArmX = -0.18; rArmZ = 1.12; rElbow = 0.38 + wave * 0.16; rHandZ = 0.04 + wave * 0.06;
    } else if (reacting) {
      const rPhase = Math.sin(this._reactTimer * 3.4);
      spineX += 0.038; headX += 0.055 * rPhase; headZ += 0.072; lElbow += 0.12; rElbow += 0.15 + 0.08 * Math.max(0, rPhase);
    }

    lArmZ = clamp(lArmZ, -1.28, -1.12); rArmZ = clamp(rArmZ, 1.12, 1.28);
    lArmX = clamp(lArmX, -0.22, 0.22); rArmX = clamp(rArmX, -0.22, 0.22);
    const lLowX = 0, lLowY = clamp(-lElbow, -0.55, -0.06), lLowZ = 0;
    const rLowX = 0, rLowY = clamp(rElbow, 0.06, 0.55), rLowZ = 0;
    lHandZ = clamp(lHandZ, -0.12, 0.12); rHandZ = clamp(rHandZ, -0.12, 0.12);

    if (this._posture === "walk") {
      const stride = Math.sin(t * 5.4); hipBob = Math.abs(stride) * 0.025;
      lArmX = clamp(stride * 0.22, -0.22, 0.22); rArmX = clamp(-stride * 0.22, -0.22, 0.22);
      setRot(lLeg, -stride * 0.42, 0, 0, k, axis); setRot(rLeg, stride * 0.42, 0, 0, k, axis);
      setRot(lKnee, Math.max(0, -Math.cos(t * 5.4)) * 0.55, 0, 0, k, axis); setRot(rKnee, Math.max(0, Math.cos(t * 5.4)) * 0.55, 0, 0, k, axis);
    } else if (this._roomMode && (this._posture === "at_desk" || this._posture === "seated_relaxed")) {
      const rlx = this._posture === "seated_relaxed"; hipBob = rlx ? -0.31 : -0.29;
      setRot(lLeg, rlx ? -1.42 : -1.48, rlx ? 0.06 : 0, 0, k, axis); setRot(rLeg, rlx ? -1.42 : -1.48, rlx ? -0.06 : 0, 0, k, axis);
      setRot(lKnee, rlx ? 1.32 : 1.48, 0, 0, k, axis); setRot(rKnee, rlx ? 1.32 : 1.48, 0, 0, k, axis);
    } else {
      setRot(lLeg, 0, 0, 0, k, axis); setRot(rLeg, 0, 0, 0, k, axis); setRot(lKnee, 0, 0, 0, k, axis); setRot(rKnee, 0, 0, 0, k, axis);
    }

    if (hips && this._baseHipsY !== null) { hips.position.y = lerp(hips.position.y, this._baseHipsY + hipBob, k); hips.rotation.y = lerp(hips.rotation.y, this._portraitMode ? 0 : sway * 0.022, k); }
    setRot(spine, spineX, spineY, spineZ, k, axis); setRot(chest, breath * 0.032, sway * 0.016, 0, k, axis); setRot(head, headX, headY, headZ, k, axis);
    setRot(lSh, 0, 0, clamp(lShZ, -0.08, 0.0), k, axis); setRot(rSh, 0, 0, clamp(rShZ, 0.0, 0.08), k, axis);
    setRot(lArm, lArmX, lArmY, lArmZ, k, axis); setRot(rArm, rArmX, rArmY, rArmZ, k, axis);
    setRot(lLow, lLowX, lLowY, lLowZ, k, axis); setRot(rLow, rLowX, rLowY, rLowZ, k, axis);
    setRot(lHand, 0, 0, lHandZ, k, axis); setRot(rHand, 0, 0, rHandZ, k, axis);
    for (const fn of FINGER_BONES) setRot(bone(fn), 0, 0, (fn[0] === "l" ? -1 : 1) * (fn.endsWith("Proximal") ? 0.16 : 0.22), k, axis);
  }
}
