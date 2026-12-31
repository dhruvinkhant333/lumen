// Offline .vrma loader, VRMC_vrm_animation fallback retargeter, and AnimationMixer cross-fade manager.

import * as THREE from "three";

export const DEFAULT_CROSSFADE_S = 0.35;
export const DANCE_FALLBACKS = ["dance", "hip_hop", "wave_dance", "samba"];
export const ONE_SHOT_GESTURES = new Set([
  "wave", "wave_both", "clap", "nod", "shake", "think",
  "laugh", "shrug", "bow", "salute", "surprised", "bashful",
  "facepalm", "happy", "dance", "hip_hop", "wave_dance", "samba",
  "uprock", "breakdance", "backflip", "run_flip",
]);
export const GESTURE_ALIASES = {
  idle: "idle", idle_loop: "idle", stand: "idle", breathing: "idle",
  happy_idle: "happy_idle",
  wave: "wave", waving: "wave", wave_hello: "wave", greet: "wave", greeting: "wave",
  wave_both: "wave_both", waving_both: "wave_both", double_wave: "wave_both",
  clap: "clap", clapping: "clap", applause: "clap", applaud: "clap",
  nod: "nod", nodding: "nod", yes: "nod",
  shake: "shake", shake_head: "shake", head_shake: "shake", shaking: "shake",
  think: "think", thinking: "think", ponder: "think",
  laugh: "laugh", laughing: "laugh", giggle: "laugh", chuckle: "laugh",
  shrug: "shrug", shrugging: "shrug",
  bow: "bow", bowing: "bow",
  salute: "salute", saluting: "salute",
  surprised: "surprised", shock: "surprised", shocked: "surprised",
  bashful: "bashful", shy: "bashful", blush: "bashful", blushing: "bashful", embarrassed: "bashful",
  facepalm: "facepalm", face_palm: "facepalm",
  happy: "happy", joy: "happy", joyful: "happy", excited: "happy",
  dance: "dance", dancing: "dance",
  hip_hop: "hip_hop", hiphop: "hip_hop",
  wave_dance: "wave_dance", wavedance: "wave_dance",
  samba: "samba", uprock: "uprock", breakdance: "breakdance",
  backflip: "backflip", run_flip: "run_flip", catwalk: "catwalk",
  arms_crossed: "arms_crossed", cross_arms: "arms_crossed", crossed_arms: "arms_crossed",
  weight_shift: "weight_shift", shift_weight: "weight_shift",
  sit: "sit", seated: "sit", desk: "sit",
  walk: "walk", walking: "walk",
  talk: "talk", talking: "talk", speaking: "talk",
};

export function resolveGestureName(raw) {
  const stem = String(raw || "").trim().toLowerCase().replace(/\.vrma$/i, "").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  if (!stem) return "";
  if (Object.prototype.hasOwnProperty.call(GESTURE_ALIASES, stem)) return GESTURE_ALIASES[stem];
  return stem;
}

function isSafeVrmaName(file) {
  return typeof file === "string" && /^[a-z0-9][a-z0-9_-]*\.vrma$/i.test(file) && !file.includes("..");
}

function trackProp(trackName) {
  const dot = String(trackName || "").lastIndexOf(".");
  return dot > 0 ? { node: trackName.slice(0, dot), prop: trackName.slice(dot + 1) } : null;
}

// Pure-JS VRMC_vrm_animation fallback retargeter onto vrm.humanoid normalized bones.
export function buildFallbackVrmaClip(gltf, vrm, clipName = "vrma") {
  const humanoid = vrm?.humanoid;
  const srcClip = Array.isArray(gltf?.animations) ? gltf.animations[0] : null;
  const ext = gltf?.parser?.json?.extensions?.VRMC_vrm_animation;
  const humanBones = ext?.humanoid?.humanBones;
  if (!humanoid || !srcClip || !humanBones || typeof humanBones !== "object") return null;

  const gltfNodes = gltf?.parser?.json?.nodes || [];
  const nameToBone = new Map();
  for (const [boneName, spec] of Object.entries(humanBones)) {
    const idx = Number(spec?.node);
    if (!Number.isInteger(idx) || idx < 0 || idx >= gltfNodes.length) continue;
    const nodeName = gltfNodes[idx]?.name;
    if (nodeName) nameToBone.set(nodeName, boneName);
  }
  if (!nameToBone.size) return null;

  const isVrm0 = vrm?.meta?.metaVersion === "0";
  const tracks = [];
  for (const tr of srcClip.tracks || []) {
    const parsed = trackProp(tr.name);
    if (!parsed) continue;
    const boneName = nameToBone.get(parsed.node);
    if (!boneName) continue;
    const targetNode = humanoid.getNormalizedBoneNode(boneName);
    if (!targetNode?.name) continue;
    if (parsed.prop === "quaternion" && tr.values?.length) {
      const vals = isVrm0 ? tr.values.map((v, i) => (i % 2 === 0 ? -v : v)) : tr.values.slice();
      const cloned = new THREE.QuaternionKeyframeTrack(`${targetNode.name}.quaternion`, tr.times.slice(), vals);
      tracks.push(cloned);
    } else if (parsed.prop === "position" && boneName === "hips" && tr.values?.length) {
      const vals = isVrm0 ? tr.values.map((v, i) => (i % 3 !== 1 ? -v : v)) : tr.values.slice();
      const cloned = new THREE.VectorKeyframeTrack(`${targetNode.name}.position`, tr.times.slice(), vals);
      tracks.push(cloned);
    }
  }
  if (!tracks.length) return null;
  return new THREE.AnimationClip(String(clipName || "vrma"), srcClip.duration || -1, tracks);
}

export class VrmaClipManager {
  constructor(fadeDurationS = DEFAULT_CROSSFADE_S) {
    this._fadeS = Math.max(0.15, Math.min(0.6, Number(fadeDurationS) || DEFAULT_CROSSFADE_S));
    this._mixer = null;
    this._root = null;
    this._clips = new Map();
    this._actions = new Map();
    this._loopFlags = new Map();
    this._curAction = null;
    this._curKey = "";
    this._preFading = false;
    this._fadingOut = [];
    this._disabled = new Set();
    this._entityId = "";
    this._vrm = null;
    this._oneShotFinishCb = null;
    this._onFinished = (ev) => this._handleFinished(ev);
  }

  isCrossFading() { return this._fadingOut.length > 0; }
  isDisabled(name) {
    const raw = String(name || "").trim().toLowerCase().replace(/\.vrma$/i, "").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
    const key = resolveGestureName(name);
    return Boolean((raw && this._disabled.has(raw)) || (key && this._disabled.has(key)));
  }

  setDisabledClips(names) {
    const next = new Set();
    for (const item of Array.isArray(names) ? names : []) {
      const raw = String(item || "").trim().toLowerCase().replace(/\.vrma$/i, "").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
      if (raw) next.add(raw);
    }
    this._disabled = next;
    for (const k of Array.from(this._clips.keys())) {
      if (this.isDisabled(k)) {
        const act = this._actions.get(k);
        if (act && act !== this._curAction) {
          try { act.stop?.(); } catch (_e) {}
        }
        this._clips.delete(k);
        this._actions.delete(k);
        this._loopFlags.delete(k);
      }
    }
    if (this._curKey && this.isDisabled(this._curKey)) {
      if (this._clips.has("idle") && !this.isDisabled("idle")) this.play("idle", { loop: true, fadeDuration: this._fadeS });
      else this.releaseToProcedural(this._fadeS);
    }
  }

  _resolvePlayableKey(name) {
    const key = resolveGestureName(name);
    if (!key || this.isDisabled(name) || this.isDisabled(key)) return "";
    if (this._clips.has(key)) return key;
    if (key === "dance") return DANCE_FALLBACKS.find((k) => !this.isDisabled(k) && this._clips.has(k)) || "";
    return "";
  }

  _untrackFading(act) {
    if (!act || !this._fadingOut.length) return;
    this._fadingOut = this._fadingOut.filter((entry) => entry.action !== act);
  }

  _ensureIdleBase() {
    if (!this._mixer || !this._clips.has("idle")) return null;
    const idleAct = this._actions.get("idle") || this._mixer.clipAction(this._clips.get("idle"));
    this._actions.set("idle", idleAct);
    idleAct.setLoop(THREE.LoopRepeat, Infinity);
    idleAct.clampWhenFinished = false;
    idleAct.enabled = true;
    return idleAct;
  }

  attach(vrm) {
    this._vrm = vrm || null;
    const nextRoot = vrm?.scene || null;
    if (this._root === nextRoot && this._mixer) return this._mixer;
    this.dispose();
    this._vrm = vrm || null;
    if (!nextRoot) return null;
    this._root = nextRoot;
    this._mixer = new THREE.AnimationMixer(nextRoot);
    this._mixer.addEventListener("finished", this._onFinished);
    return this._mixer;
  }

  getMixer() { return this._mixer; }
  hasClip(name) { return Boolean(this._resolvePlayableKey(name)); }
  getClip(name) { const k = this._resolvePlayableKey(name); return k ? (this._clips.get(k) || null) : null; }
  hasActiveClip() { return Boolean(this._curAction && this._curKey); }
  activeName() { return this._curKey; }
  isOneShotActive() { return Boolean(this._curKey && this._loopFlags.get(this._curKey) === false); }

  registerClip(name, clip, opts = {}) {
    const key = resolveGestureName(name);
    if (!key || !clip) return false;
    const loop = typeof opts.loop === "boolean" ? opts.loop : !ONE_SHOT_GESTURES.has(key);
    this._clips.set(key, clip);
    this._loopFlags.set(key, loop);
    if (this._mixer) {
      const act = this._mixer.clipAction(clip);
      act.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
      // Hold final frame on LoopOnce actions so finishing never snaps back to bind A-pose.
      act.clampWhenFinished = !loop;
      this._actions.set(key, act);
    }
    return true;
  }

  _handleFinished(ev) {
    if (!this._curAction || ev?.action !== this._curAction) return;
    if (this._preFading) return;
    const finishedKey = this._curKey;
    const cb = this._oneShotFinishCb;
    this._oneShotFinishCb = null;
    this._curAction.enabled = true;
    this._curAction.clampWhenFinished = true;
    if (finishedKey !== "idle" && this._clips.has("idle")) {
      this.play("idle", { loop: true, fadeDuration: this._fadeS });
    } else {
      this._fadingOut.push({ action: this._curAction, remaining: this._fadeS });
      this._curAction.fadeOut(this._fadeS);
      this._curAction = null;
      this._curKey = "";
    }
    if (typeof cb === "function") cb(finishedKey);
  }

  play(name, opts = {}) {
    const key = this._resolvePlayableKey(name);
    if (!key || !this._clips.has(key) || !this._mixer) return false;
    const fade = Math.max(0.1, Math.min(0.6, Number(opts.fadeDuration) || this._fadeS));
    const loop = typeof opts.loop === "boolean" ? opts.loop : (this._loopFlags.get(key) !== false);
    const act = this._actions.get(key) || this._mixer.clipAction(this._clips.get(key));
    this._actions.set(key, act);
    act.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
    act.clampWhenFinished = !loop;
    act.enabled = true;
    this._untrackFading(act);
    this._oneShotFinishCb = !loop && typeof opts.onFinish === "function" ? opts.onFinish : null;

    if (this._curAction === act && loop) return true;
    let prev = this._curAction;
    if (!prev && key !== "idle" && this._clips.has("idle")) {
      const baseIdle = this._ensureIdleBase();
      if (baseIdle && baseIdle !== act) {
        baseIdle.setEffectiveWeight?.(1);
        baseIdle.play();
        prev = baseIdle;
      }
    }
    this._preFading = false;
    act.time = 0;
    act.paused = false;
    act.setEffectiveTimeScale?.(1);
    act.reset().play();
    if (prev && prev !== act) {
      prev.enabled = true;
      prev.clampWhenFinished = !prev.loop || prev.loop === THREE.LoopOnce ? true : prev.clampWhenFinished;
      this._untrackFading(prev);
      if (typeof prev.crossFadeTo === "function") {
        prev.crossFadeTo(act, fade, false);
      } else {
        prev.fadeOut(fade);
        act.fadeIn(fade);
      }
      this._fadingOut.push({ action: prev, remaining: fade });
    } else if (typeof act.setEffectiveWeight === "function") {
      act.setEffectiveWeight(1);
    } else {
      act.fadeIn(fade);
    }
    this._curAction = act;
    this._curKey = key;
    return true;
  }

  releaseToProcedural(fadeDuration = this._fadeS) {
    if (!this._curAction) return;
    const fade = Math.max(0.1, Number(fadeDuration) || this._fadeS);
    const prev = this._curAction;
    prev.enabled = true;
    prev.clampWhenFinished = true;
    this._untrackFading(prev);
    this._fadingOut.push({ action: prev, remaining: fade });
    prev.fadeOut(fade);
    this._curAction = null;
    this._curKey = "";
    this._preFading = false;
    this._oneShotFinishCb = null;
  }

  update(dt) {
    if (!this._mixer) return;
    const step = Math.max(0, Number(dt) || 0);
    if (this._curAction || this._fadingOut.length) {
      this._mixer.update(step);
    }
    if (this._fadingOut.length) {
      const keep = [];
      for (const entry of this._fadingOut) {
        if (!entry || entry.action === this._curAction) continue;
        entry.remaining -= step;
        if (entry.remaining <= 0) {
          try { entry.action.stop?.(); } catch (_e) {}
        } else {
          keep.push(entry);
        }
      }
      this._fadingOut = keep;
    }
    if (this._curAction && this.isOneShotActive() && !this._preFading) {
      const dur = Number(this._curAction.getClip?.()?.duration || 0);
      const lead = Math.min(this._fadeS, dur > 0 ? dur * 0.35 : 0);
      if (dur > 0 && Number(this._curAction.time || 0) >= Math.max(0, dur - lead)) {
        this._preFading = true;
        const finishedKey = this._curKey;
        const cb = this._oneShotFinishCb;
        this._oneShotFinishCb = null;
        this._curAction.enabled = true;
        this._curAction.clampWhenFinished = true;
        if (finishedKey !== "idle" && this._clips.has("idle")) {
          this.play("idle", { loop: true, fadeDuration: this._fadeS });
        } else {
          this._fadingOut.push({ action: this._curAction, remaining: this._fadeS });
          this._curAction.fadeOut(this._fadeS);
          this._curAction = null;
          this._curKey = "";
        }
        if (typeof cb === "function") cb(finishedKey);
      }
    }
  }

  async _buildLoader() {
    const gMod = await import("three/addons/loaders/GLTFLoader.js");
    const GLTFLoader = gMod.GLTFLoader;
    let VRMAnimationLoaderPlugin = null;
    let createVRMAnimationClip = null;
    try {
      const aMod = await import("@pixiv/three-vrm-animation");
      VRMAnimationLoaderPlugin = aMod.VRMAnimationLoaderPlugin || null;
      createVRMAnimationClip = aMod.createVRMAnimationClip || null;
    } catch (_e) {
      VRMAnimationLoaderPlugin = null;
      createVRMAnimationClip = null;
    }
    const loader = new GLTFLoader();
    if (VRMAnimationLoaderPlugin) loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
    return { loader, createVRMAnimationClip };
  }

  async _loadClipFromUrl(loader, createVRMAnimationClip, url, vrm, fallbackName) {
    const gltf = await new Promise((resolve, reject) => loader.load(url, resolve, undefined, reject));
    const anim = gltf?.userData?.vrmAnimations?.[0];
    let clip = null;
    if (anim && createVRMAnimationClip) {
      clip = createVRMAnimationClip(anim, vrm);
    }
    if (!clip || !Array.isArray(clip.tracks) || !clip.tracks.length) {
      clip = buildFallbackVrmaClip(gltf, vrm, fallbackName);
    }
    if (!clip || !Array.isArray(clip.tracks) || !clip.tracks.length) {
      throw new Error(`No retargetable tracks in ${fallbackName}.vrma`);
    }
    return clip;
  }

  async ensureClip(name, entityId = this._entityId, vrm = this._vrm) {
    const key = resolveGestureName(name);
    if (!key) return { ok: false, error: "Invalid clip name." };
    if (this.isDisabled(name) || this.isDisabled(key)) return { ok: false, error: `${key} is disabled.` };
    if (this.hasClip(key)) return { ok: true, key: this._resolvePlayableKey(key) };
    const eid = entityId || this._entityId;
    const targetVrm = vrm || this._vrm;
    if (!eid || !targetVrm?.scene) return { ok: false, error: `Clip ${key} is not loaded.` };
    this.attach(targetVrm);
    try {
      const { loader, createVRMAnimationClip } = await this._buildLoader();
      const rawStem = String(name || key).trim().toLowerCase().replace(/\.vrma$/i, "").replace(/[^a-z0-9_-]+/g, "_");
      const url = `/api/entities/${encodeURIComponent(eid)}/animations/${encodeURIComponent(`${rawStem}.vrma`)}`;
      const clip = await this._loadClipFromUrl(loader, createVRMAnimationClip, url, targetVrm, key);
      const loop = !ONE_SHOT_GESTURES.has(key);
      this.registerClip(key, clip, { loop });
      return { ok: true, key };
    } catch (err) {
      return { ok: false, error: err?.message || `Failed to load ${key}.vrma` };
    }
  }

  async loadForEntity(entityId, vrm) {
    if (!vrm?.scene || !entityId) return 0;
    this._entityId = entityId;
    this.attach(vrm);
    let entries = [];
    try {
      const res = await fetch(`/api/entities/${encodeURIComponent(entityId)}/animations`, { cache: "no-store" });
      if (!res.ok) return 0;
      const data = await res.json();
      if (Array.isArray(data?.disabled_animations)) this.setDisabledClips(data.disabled_animations);
      if (Array.isArray(data?.clips) && data.clips.length) {
        entries = data.clips.filter((c) => c && isSafeVrmaName(c.filename) && !c.disabled && !this.isDisabled(c.stem || c.filename) && !this.isDisabled(c.canonical || ""));
      } else if (Array.isArray(data?.animations)) {
        entries = data.animations.filter((f) => isSafeVrmaName(f) && !this.isDisabled(f)).map((filename) => ({
          filename,
          stem: filename.slice(0, -5).toLowerCase(),
          canonical: resolveGestureName(filename),
          loop: !ONE_SHOT_GESTURES.has(resolveGestureName(filename)),
          url: `/api/entities/${encodeURIComponent(entityId)}/animations/${encodeURIComponent(filename)}`,
        }));
      }
    } catch (_e) {
      return 0;
    }
    if (!entries.length) return 0;

    let loader = null;
    let createVRMAnimationClip = null;
    try {
      const built = await this._buildLoader();
      loader = built.loader;
      createVRMAnimationClip = built.createVRMAnimationClip;
    } catch (_e) {
      return 0;
    }
    if (!loader) return 0;

    let loaded = 0;
    for (const item of entries) {
      try {
        const url = item.url || `/api/entities/${encodeURIComponent(entityId)}/animations/${encodeURIComponent(item.filename)}`;
        const clip = await this._loadClipFromUrl(loader, createVRMAnimationClip, url, vrm, item.canonical || item.stem);
        const stem = resolveGestureName(item.stem || item.filename);
        const canon = resolveGestureName(item.canonical || stem);
        const loop = typeof item.loop === "boolean" ? item.loop : !ONE_SHOT_GESTURES.has(canon);
        if (stem) this.registerClip(stem, clip, { loop });
        if (canon && canon !== stem && !this._clips.has(canon)) this.registerClip(canon, clip, { loop });
        loaded += 1;
      } catch (_e) {
        // Ignore malformed or unsupported individual .vrma clips so rendering stays safe.
      }
    }
    return loaded;
  }

  dispose() {
    if (this._mixer) {
      this._mixer.removeEventListener("finished", this._onFinished);
      try { this._mixer.stopAllAction(); } catch (_e) {}
      if (this._root) {
        try { this._mixer.uncacheRoot(this._root); } catch (_e) {}
      }
      for (const clip of this._clips.values()) {
        try { this._mixer.uncacheClip(clip); } catch (_e) {}
      }
    }
    this._clips.clear();
    this._actions.clear();
    this._loopFlags.clear();
    this._curAction = null;
    this._curKey = "";
    this._preFading = false;
    this._fadingOut = [];
    this._oneShotFinishCb = null;
    this._mixer = null;
    this._root = null;
  }
}
