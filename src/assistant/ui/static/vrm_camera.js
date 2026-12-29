// Dynamic Portrait/World camera centering, distance tiers, and 4-state micro-gaze helpers.
// Pure ES module (zero external URLs, zero DOM mutations, RTX 3050 friendly).

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const springK = (lambda, dt) => 1 - Math.exp(-lambda * dt);

// Base portrait distance is 1.24 * modelH (chest-up at fov=22).
// Dynamic tiers scale around medium (0.88) -> closeup (0.72) & wide (1.10).
export const PORTRAIT_DISTANCE_TIERS = {
  closeup: { z: 0.72, camZMul: Number((1.24 * (0.72 / 0.88)).toFixed(3)), focusRatio: 0.85 },
  medium:  { z: 0.88, camZMul: 1.24, focusRatio: 0.83 },
  wide:    { z: 1.10, camZMul: Number((1.24 * (1.10 / 0.88)).toFixed(3)), focusRatio: 0.79 },
};

const CLOSEUP_MOODS = new Set(["wink", "shy", "warm_care"]);
const WIDE_MOODS = new Set(["super_happy"]);

/** Resolve conversation-driven Portrait distance tier without jarring jumps. */
export function resolvePortraitTier(viewMode, exprCanon, hasActiveClip = false) {
  const vm = String(viewMode || "room").toLowerCase();
  const mood = String(exprCanon || "soft_smile").toLowerCase();
  if (vm === "closeup") return "closeup";
  if (hasActiveClip || WIDE_MOODS.has(mood)) return "wide";
  if (CLOSEUP_MOODS.has(mood)) return "closeup";
  return "medium";
}

/** Return horizontal screen fraction [0..1] centering Aria in the unobstructed middle stage. */
export function computeStageCenterX() {
  if (typeof window === "undefined" || typeof document === "undefined") return 0.5;
  const vw = Math.max(1, window.innerWidth || 1);
  const shell = document.getElementById("app-shell");
  if (shell && shell.classList.contains("clean-view")) return 0.5;

  let leftEdge = 0;
  let rightEdge = vw;
  const chatPanel = document.getElementById("chat-panel");
  if (chatPanel && !chatPanel.classList.contains("hidden")) {
    const r = chatPanel.getBoundingClientRect();
    if (r.width > 0 && r.left > vw * 0.4) rightEdge = Math.min(rightEdge, r.left);
  }
  const drawer = document.getElementById("glass-drawer");
  const rail = document.getElementById("left-rail");
  if (drawer && !drawer.classList.contains("hidden")) {
    const r = drawer.getBoundingClientRect();
    if (r.width > 0 && r.right < rightEdge - 140) leftEdge = Math.max(leftEdge, r.right);
  } else if (rail && !rail.classList.contains("hidden")) {
    const r = rail.getBoundingClientRect();
    if (r.width > 0 && r.right < rightEdge - 140) leftEdge = Math.max(leftEdge, r.right);
  }
  const midPx = (leftEdge + rightEdge) * 0.5;
  return clamp(midPx / vw, 0.34, 0.58);
}

/** Subtle horizontal pivot bias for Mode B 3D world framing matching the open stage center. */
export function computeWorldPivotBias() {
  return clamp((0.5 - computeStageCenterX()) * 1.15, -0.26, 0.30);
}

/**
 * Compute smooth, non-NPC 4-state micro-gaze offsets (idle, listening, thinking, speaking).
 * Mutates `state` fields (`idleYaw`, `idlePitch`, `nextLook`, `saccadeT`, `saccadeX`, `saccadeY`).
 */
export function updateMicroGaze(state, opts) {
  const { mode, t, dt, lookAtUser, activityGaze } = opts;
  if (mode === "THINKING") {
    // Brief natural upward-corner gaze while pondering.
    const k = springK(4.2, dt);
    state.idleYaw = lerp(state.idleYaw, -0.32 + Math.sin(t * 0.9) * 0.09, k);
    state.idlePitch = lerp(state.idlePitch, 0.21 + Math.cos(t * 0.7) * 0.045, k);
    return;
  }
  if (mode === "LISTENING") {
    // Gentle attentive eye focus with tiny organic nod cadence.
    const k = springK(6.0, dt);
    const nod = Math.sin(t * 2.1) * 0.025;
    state.idleYaw = lerp(state.idleYaw, Math.sin(t * 0.65) * 0.025, k);
    state.idlePitch = lerp(state.idlePitch, 0.015 + nod, k);
    return;
  }
  if (mode === "SPEAKING" || lookAtUser) {
    if (t >= state.saccadeT) {
      state.saccadeT = t + (mode === "SPEAKING" ? 1.4 + Math.random() * 1.4 : 2.1 + Math.random() * 2.2);
      const span = mode === "SPEAKING" ? 0.08 : 0.05;
      state.saccadeX = (Math.random() - 0.5) * span;
      state.saccadeY = 0.015 + (Math.random() - 0.5) * 0.035;
    }
    const dartX = state.saccadeX + (mode === "SPEAKING" ? Math.sin(t * 1.9) * 0.026 : 0);
    const dartY = state.saccadeY + (mode === "SPEAKING" ? Math.cos(t * 2.4) * 0.018 : 0);
    const k = springK(7.2, dt);
    state.idleYaw = lerp(state.idleYaw, dartX, k);
    state.idlePitch = lerp(state.idlePitch, dartY, k);
    return;
  }
  // Idle: occasional soft eye drift away and back every ~4-8s (breaks fixed dead-ahead stare).
  if (t >= state.nextLook) {
    const returnHome = Math.random() < 0.42;
    state.nextLook = t + (returnHome ? 4.0 + Math.random() * 3.8 : 4.2 + Math.random() * 3.8);
    if (returnHome) {
      state.idleYawTarget = (Math.random() - 0.5) * 0.08;
      state.idlePitchTarget = 0.01 + (Math.random() - 0.5) * 0.04;
    } else {
      const act = activityGaze || { yaw: 0.30, pitch: -0.10 };
      state.idleYawTarget = act.yaw + (Math.random() - 0.5) * 0.24;
      state.idlePitchTarget = act.pitch + (Math.random() - 0.5) * 0.12;
    }
  }
  const k = springK(2.8, dt);
  state.idleYaw = lerp(state.idleYaw, state.idleYawTarget ?? 0, k);
  state.idlePitch = lerp(state.idlePitch, state.idlePitchTarget ?? 0, k);
}
