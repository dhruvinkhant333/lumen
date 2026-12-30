// Offline .vrma loader, VRMC_vrm_animation fallback retargeter, and AnimationMixer cross-fade manager.

import * as THREE from "three";

export const DEFAULT_CROSSFADE_S = 0.30;
export const ONE_SHOT_GESTURES = new Set(["wave", "nod", "clap", "think"]);
export const GESTURE_ALIASES = {
  idle: "idle", idle_loop: "idle", stand: "idle", breathing: "idle",
  wave: "wave", waving: "wave", wave_hello: "wave", greet: "wave", greeting: "wave",
  nod: "nod", nodding: "nod", yes: "nod",
  clap: "clap", clapping: "clap", applause: "clap",
  think: "think", thinking: "think", ponder: "think",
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

  const tracks = [];
  for (const tr of srcClip.tracks || []) {
    const parsed = trackProp(tr.name);
    if (!parsed) continue;
    const boneName = nameToBone.get(parsed.node);
    if (!boneName) continue;
    const targetNode = humanoid.getNormalizedBoneNode(boneName);
    if (!targetNode?.name) continue;
    if (parsed.prop === "quaternion" && tr.values?.length) {
      const cloned = new THREE.QuaternionKeyframeTrack(`${targetNode.name}.quaternion`, tr.times.slice(), tr.values.slice());
      tracks.push(cloned);
    } else if (parsed.prop === "position" && boneName === "hips" && tr.values?.length) {
      const cloned = new THREE.VectorKeyframeTrack(`${targetNode.name}.position`, tr.times.slice(), tr.values.slice());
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
    this._oneShotFinishCb = null;
    this._onFinished = (ev) => this._handleFinished(ev);
  }

  attach(vrm) {
    const nextRoot = vrm?.scene || null;
    if (this._root === nextRoot && this._mixer) return this._mixer;
    this.dispose();
    if (!nextRoot) return null;
    this._root = nextRoot;
    this._mixer = new THREE.AnimationMixer(nextRoot);
    this._mixer.addEventListener("finished", this._onFinished);
    return this._mixer;
  }

  getMixer() { return this._mixer; }
  hasClip(name) { const k = resolveGestureName(name); return Boolean(k && this._clips.has(k)); }
  getClip(name) { const k = resolveGestureName(name); return k ? (this._clips.get(k) || null) : null; }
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
      act.clampWhenFinished = false;
      this._actions.set(key, act);
    }
    return true;
  }

  _handleFinished(ev) {
    if (!this._curAction || ev?.action !== this._curAction) return;
    const finishedKey = this._curKey;
    const cb = this._oneShotFinishCb;
    this._oneShotFinishCb = null;
    if (finishedKey !== "idle" && this._clips.has("idle")) {
      this.play("idle", { loop: true, fadeDuration: this._fadeS });
    } else {
      this._curAction.fadeOut(this._fadeS);
      this._curAction = null;
      this._curKey = "";
    }
    if (typeof cb === "function") cb(finishedKey);
  }

  play(name, opts = {}) {
    const key = resolveGestureName(name);
    if (!key || !this._clips.has(key) || !this._mixer) return false;
    const fade = Math.max(0.1, Math.min(0.6, Number(opts.fadeDuration) || this._fadeS));
    const loop = typeof opts.loop === "boolean" ? opts.loop : (this._loopFlags.get(key) !== false);
    const act = this._actions.get(key) || this._mixer.clipAction(this._clips.get(key));
    this._actions.set(key, act);
    act.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
    act.clampWhenFinished = false;
    this._oneShotFinishCb = !loop && typeof opts.onFinish === "function" ? opts.onFinish : null;

    if (this._curAction === act && loop) return true;
    const prev = this._curAction;
    act.reset().play();
    if (prev && prev !== act) {
      if (typeof prev.crossFadeTo === "function") {
        prev.crossFadeTo(act, fade, false);
      } else {
        prev.fadeOut(fade);
        act.fadeIn(fade);
      }
    } else {
      act.fadeIn(fade);
    }
    this._curAction = act;
    this._curKey = key;
    return true;
  }

  releaseToProcedural(fadeDuration = this._fadeS) {
    if (!this._curAction) return;
    this._curAction.fadeOut(Math.max(0.1, Number(fadeDuration) || this._fadeS));
    this._curAction = null;
    this._curKey = "";
    this._oneShotFinishCb = null;
  }

  update(dt) {
    if (this._mixer && this._curAction) {
      this._mixer.update(dt);
    }
  }

  async loadForEntity(entityId, vrm) {
    if (!vrm?.scene || !entityId) return 0;
    this.attach(vrm);
    let entries = [];
    try {
      const res = await fetch(`/api/entities/${encodeURIComponent(entityId)}/animations`, { cache: "no-store" });
      if (!res.ok) return 0;
      const data = await res.json();
      if (Array.isArray(data?.clips) && data.clips.length) {
        entries = data.clips.filter((c) => c && isSafeVrmaName(c.filename));
      } else if (Array.isArray(data?.animations)) {
        entries = data.animations.filter(isSafeVrmaName).map((filename) => ({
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

    let GLTFLoader = null;
    let VRMAnimationLoaderPlugin = null;
    let createVRMAnimationClip = null;
    try {
      const gMod = await import("three/addons/loaders/GLTFLoader.js");
      GLTFLoader = gMod.GLTFLoader;
    } catch (_e) {
      return 0;
    }
    try {
      const aMod = await import("@pixiv/three-vrm-animation");
      VRMAnimationLoaderPlugin = aMod.VRMAnimationLoaderPlugin || null;
      createVRMAnimationClip = aMod.createVRMAnimationClip || null;
    } catch (_e) {
      VRMAnimationLoaderPlugin = null;
      createVRMAnimationClip = null;
    }
    if (!GLTFLoader) return 0;

    const loader = new GLTFLoader();
    if (VRMAnimationLoaderPlugin) {
      loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
    }

    let loaded = 0;
    for (const item of entries) {
      try {
        const url = item.url || `/api/entities/${encodeURIComponent(entityId)}/animations/${encodeURIComponent(item.filename)}`;
        const gltf = await new Promise((resolve, reject) => loader.load(url, resolve, undefined, reject));
        const anim = gltf?.userData?.vrmAnimations?.[0];
        let clip = null;
        if (anim && createVRMAnimationClip) {
          clip = createVRMAnimationClip(anim, vrm);
        }
        if (!clip) {
          clip = buildFallbackVrmaClip(gltf, vrm, item.canonical || item.stem);
        }
        if (!clip) continue;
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
    this._oneShotFinishCb = null;
    this._mixer = null;
    this._root = null;
  }
}
