// VRM 0.x / 1.0 expression recipes, compat lookup, blink/wink guard, decay, and viseme helpers.

export const EXPR_KEYS = ["neutral", "happy", "angry", "sad", "relaxed", "surprised", "lookUp", "lookDown", "lookLeft", "lookRight"];
export const VIS_KEYS = ["aa", "ih", "ou", "ee", "oh"];
export const VRM0_MAP = { happy: "joy", sad: "sorrow", relaxed: "fun", angry: "angry", surprised: "surprised", neutral: "neutral" };
export const BLINK_VRM0_ALIASES = { blink: ["Blink"], blinkLeft: ["blink_l", "Blink_L"], blinkRight: ["blink_r", "Blink_R"] };

export function getExprCompatNames(name) {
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

export const EXPR_ALIASES = {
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

export const DECAY_MOODS = new Set(["happy", "super_happy", "surprised", "angry", "annoyed", "wink", "pout", "smug", "sad", "deadpan", "sleepy", "shy", "eyes_closed"]);
export const MOUTH_OPEN_DECAY_MOODS = new Set(["happy", "super_happy", "surprised"]);
export const BLINK_SUPPRESS_MOODS = new Set(["wink", "eyes_closed", "super_happy", "sleepy"]);
export const UPPER_FACE_BOOST_KEYS = new Set(["happy", "sad", "angry", "surprised", "relaxed"]);
export const VOICED_EXPR_BOOST = 1.18;
export const RELAX_MOUTH_OPEN_MS = 1500;
export const RELAX_AFTER_SPEECH_MS = 5000;
export const RELAX_AFTER_IDLE_MS = 7000;

export function clampBlend(rawBlend) {
  const out = {};
  for (const [k, v] of Object.entries(rawBlend || {})) {
    if (typeof v !== "number") continue;
    out[k] = Math.max(0, Math.min(1, v));
  }
  return out;
}

export function setExprCompat(em, name, val) {
  const v = Math.max(0, Math.min(1, val));
  for (const c of getExprCompatNames(name)) {
    try { em.setValue(c, v); } catch (_e) {}
  }
}

const DEFAULT_EXPR_ENTRY = {
  blend: { relaxed: 0.52, happy: 0.20 },
  head: { pitch: 0.01, yaw: 0, tilt: 0.04 },
  eye: { x: 0, y: 0 },
  head_tilt: 0.04,
};

const SMILE_EXPR_ENTRY = {
  blend: { happy: 0.62, relaxed: 0.25 },
  head: { pitch: -0.01, yaw: 0, tilt: 0.05 },
  eye: { x: 0, y: 0.01 },
  head_tilt: 0.05,
};

export function resolveExpressionState(name, spec, exprMap, disabledSet, opts = {}) {
  let key = String(name || "soft_smile").toLowerCase();
  let canon = EXPR_ALIASES[key] || key;
  if (!opts.preview && disabledSet && disabledSet.has(canon)) {
    canon = disabledSet.has("soft_smile") ? "neutral" : "soft_smile";
    key = canon;
  }
  const entry = spec && typeof spec === "object"
    ? spec
    : (key === "smile"
        ? SMILE_EXPR_ENTRY
        : (exprMap[key] || exprMap[canon] || exprMap.soft_smile || exprMap.neutral || DEFAULT_EXPR_ENTRY));
  const blend = entry.blend && typeof entry.blend === "object" ? entry.blend : entry;
  const hd = entry.head && typeof entry.head === "object" ? entry.head : {};
  const tilt = typeof hd.tilt === "number" ? hd.tilt : (typeof entry.head_tilt === "number" ? entry.head_tilt : 0);
  const ey = entry.eye && typeof entry.eye === "object" ? entry.eye : {};
  return {
    key,
    canon,
    targetBlend: clampBlend(blend),
    headTarget: { pitch: Number(hd.pitch) || 0, yaw: Number(hd.yaw) || 0, tilt },
    tilt,
    eyeTarget: { x: Number(ey.x) || 0, y: Number(ey.y) || 0 },
    idleMouthTarget: entry.idleMouth && typeof entry.idleMouth === "object" ? clampBlend(entry.idleMouth) : {},
    bounceTarget: typeof entry.bounce === "number" ? Math.max(0, Math.min(0.08, entry.bounce)) : 0,
  };
}

export function checkExpressionDecay(stage, nowMs, oneShotActive) {
  if (stage._wasOneShotActive && !oneShotActive) stage._lastGestureEndMs = nowMs;
  stage._wasOneShotActive = oneShotActive;
  if (DECAY_MOODS.has(stage._exprCanon) && stage._state !== "SPEAKING" && stage._mouthTarget < 0.05 && stage._mouthCur < 0.05 && !oneShotActive) {
    const fastMouthRelax = MOUTH_OPEN_DECAY_MOODS.has(stage._exprCanon);
    const baseRefMs = stage._wasVoicedTurn ? stage._lastSpeakEndMs : stage._exprSetAt;
    const refMs = fastMouthRelax ? Math.max(baseRefMs, stage._lastGestureEndMs) : baseRefMs;
    const relaxWaitMs = fastMouthRelax ? RELAX_MOUTH_OPEN_MS : (stage._wasVoicedTurn ? RELAX_AFTER_SPEECH_MS : RELAX_AFTER_IDLE_MS);
    if (refMs > 0 && nowMs - refMs >= relaxWaitMs) {
      stage.setExpression("soft_smile", undefined, { react: false, decayed: true, softRelax: fastMouthRelax });
    }
  }
}

export function stepAutoBlink(stage, dt) {
  const baseBlink = Number(stage._targetBlend.blink || 0);
  const tgtBlinkL = Number(stage._targetBlend.blinkLeft || 0);
  const tgtBlinkR = Number(stage._targetBlend.blinkRight || 0);
  // Rank 1 override: suppress auto-blink during wink, eyes_closed, super_happy, sleepy, or eyelid > 0.35.
  const suppressAutoBlink = BLINK_SUPPRESS_MOODS.has(stage._exprCanon) || baseBlink > 0.35 || tgtBlinkL > 0.25 || tgtBlinkR > 0.25;
  const pauseAutoBlink = stage._exprCanon === "wink" || baseBlink > 0.5 || suppressAutoBlink;
  let blinkTarget = baseBlink;
  if (pauseAutoBlink) {
    stage._blinkT = -1; stage._doubleBlink = false;
  } else {
    if (stage._t >= stage._nextBlink && stage._blinkT < 0) {
      stage._blinkT = 0; stage._doubleBlink = Math.random() < 0.22;
      stage._nextBlink = stage._t + 2.6 + Math.random() * 3.4;
    }
    if (stage._blinkT >= 0) {
      stage._blinkT += dt;
      const dur = stage._doubleBlink ? 0.34 : 0.16;
      if (stage._blinkT >= dur) { stage._blinkT = -1; stage._doubleBlink = false; }
      else if (!stage._doubleBlink) blinkTarget = Math.max(blinkTarget, Math.sin((stage._blinkT / 0.16) * Math.PI));
      else {
        const p = stage._blinkT < 0.14 ? stage._blinkT / 0.14 : (stage._blinkT > 0.20 ? (stage._blinkT - 0.20) / 0.14 : 0);
        blinkTarget = Math.max(blinkTarget, p > 0 ? Math.sin(Math.min(1, p) * Math.PI) : 0);
      }
    }
  }
  return { blinkTarget, tgtBlinkL, tgtBlinkR };
}

export function computeVisemeTargets(stage, m, nowMs) {
  const visTargets = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
  const mouthOpen = stage._mouthCur;
  if (stage._visemes.length > 0 && (stage._state === "SPEAKING" || m > 0.02)) {
    const elMs = nowMs - stage._visemeStartMs;
    let activeV = null;
    for (let i = 0; i < stage._visemes.length; i++) {
      if (Number(stage._visemes[i].t) <= elMs) activeV = stage._visemes[i];
      else break;
    }
    if (activeV && activeV.v && activeV.v !== "sil") {
      const w = Math.max(0, Math.min(1, Number(activeV.w) || 0.7));
      const energy = m > 0.04 ? (0.45 + m * 0.55) : 0.65;
      if (activeV.v in visTargets) visTargets[activeV.v] = Math.min(1, w * energy);
    }
  } else if (mouthOpen >= 0.05) {
    const active = m > 0.08;
    visTargets.aa = active ? m * (0.72 + 0.26 * Math.sin(stage._t * 16.5)) : m * 0.5;
    visTargets.oh = active ? m * Math.max(0, Math.sin(stage._t * 11.2 + 1.1)) * 0.52 : 0;
    visTargets.ih = active ? m * Math.max(0, Math.cos(stage._t * 13.4)) * 0.38 : 0;
  } else {
    // Clamp idleMouth weights to 0 whenever mouthOpen >= 0.05 (handled above).
    for (const vn of VIS_KEYS) {
      visTargets[vn] = mouthOpen >= 0.05 ? 0 : Number(stage._idleMouthTarget[vn] || 0);
    }
  }
  return visTargets;
}
