// Slice 2: Living Stage mode, zero-VRAM bone-projected touch zones, cached micro-voices, and Emote strip.
// Pure ES module (zero raw HTML injection, zero external URLs, VRM 0.x & 1.0 parity).

export const STAGE_STORAGE_KEY = "companion_stage_mode_vn";
export const TAP_MAX_DIST_PX = 6;
export const TAP_MAX_DURATION_MS = 300;
export const TAP_COOLDOWN_MS = 1200;
export const RAPID_POKE_WINDOW_MS = 3500;
export const RAPID_POKE_THRESHOLD = 3;
export const AFK_RETURN_MS = 5 * 60 * 1000;
export const SUBTITLE_FADE_MS = 4500;

export const EMOTES = [
  { id: "wave",  label: "Wave",  gesture: "wave",  expression: "happy",       cue: "hey"  },
  { id: "cheer", label: "Cheer", gesture: "clap",  expression: "super_happy", cue: "yay"  },
  { id: "laugh", label: "Laugh", gesture: "laugh", expression: "super_happy", cue: "hehe" },
  { id: "shy",   label: "Shy",   gesture: "bashful", expression: "shy",       cue: "hmm"  },
  { id: "tease", label: "Tease", gesture: "nod",   expression: "smug",        cue: "ooh"  },
  { id: "shrug", label: "Shrug", gesture: "shrug", expression: "confused",    cue: "hmph" },
];

/**
 * Pure zoom-scaled 2D screen-space bone hit-test (zero raycast cost, VRM 0.x & 1.0 parity).
 * Returns "head" | "cheek" | "hand" | "body" | null.
 */
export function classifyTapZone(x, y, bones) {
  if (!bones || !bones.head) return null;
  const head = bones.head;
  const neck = bones.neck || { x: head.x, y: head.y + 52 };
  const headTop = bones.headTop || { x: head.x, y: head.y - Math.max(40, Math.abs(neck.y - head.y) * 1.15) };
  const headPx = Math.max(42, Math.min(340, Math.abs(neck.y - headTop.y)));
  const dx = Math.abs(x - head.x);
  const eyeLineY = head.y - 0.15 * headPx;
  const crownTopY = headTop.y - 0.15 * headPx;

  // 1) Head Pat (Crown/Hair): upper band from eye-line up to headTop.
  if (y >= crownTopY && y < eyeLineY && dx <= 0.55 * headPx) {
    return "head";
  }
  // 2) Cheek/Face Poke: lower face band from eye-line down to neck.
  if (y >= eyeLineY && y <= neck.y && dx <= 0.48 * headPx) {
    return "cheek";
  }
  // 3) Hand taps.
  const handR = Math.max(30, 0.34 * headPx);
  for (const hKey of ["leftHand", "rightHand"]) {
    const h = bones[hKey];
    if (h && Math.hypot(x - h.x, y - h.y) <= handR) return "hand";
  }
  // 4) Torso / upper arms (counts cleanly toward rapid-poke escalation).
  const bodyR = Math.max(38, 0.52 * headPx);
  for (const bKey of ["chest", "leftUpperArm", "rightUpperArm"]) {
    const b = bones[bKey];
    if (b && Math.hypot(x - b.x, y - b.y) <= bodyR) return "body";
  }
  return null;
}

/**
 * Track tap timestamps and report whether rapid-poke escalation triggered (3+ taps in 3.5s).
 */
export function evaluatePokeEscalation(history, nowMs, windowMs = RAPID_POKE_WINDOW_MS, threshold = RAPID_POKE_THRESHOLD) {
  const fresh = (Array.isArray(history) ? history : []).filter((ts) => nowMs - ts <= windowMs);
  fresh.push(nowMs);
  return { escalated: fresh.length >= threshold, history: fresh };
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (typeof text === "string") el.textContent = text;
  return el;
}

export function initStageLife(opts = {}) {
  const {
    shell,
    stageBtn,
    pttBtn,
    presence,
    onSendChat,
    isStageBlocked,
    isMuted,
  } = opts;
  if (!shell || !presence) return null;

  let stageActive = false;
  let emoteOpen = false;
  let typeOpen = false;
  let lastTapAt = 0;
  let pokeHistory = [];
  let hiddenAt = 0;
  let subtitleTimer = null;
  let ptrDown = null;
  const sfxCache = new Map();
  let audioCtx = null;
  let headToggle = false;
  let cheekToggle = false;

  // Build Living Stage DOM (strictly createElement / textContent).
  const subtitlePill = makeEl("div", "vn-subtitle-pill glass-panel liquid-glass hidden");
  subtitlePill.id = "vn-subtitle-pill";
  subtitlePill.setAttribute("role", "status");
  subtitlePill.setAttribute("aria-live", "polite");
  const subtitleSpeaker = makeEl("span", "vn-subtitle-speaker", "Aria");
  const subtitleText = makeEl("span", "vn-subtitle-text", "");
  subtitlePill.append(subtitleSpeaker, subtitleText);

  const emoteStrip = makeEl("div", "emote-strip glass-panel liquid-glass hidden");
  emoteStrip.id = "emote-strip";
  emoteStrip.setAttribute("role", "toolbar");
  emoteStrip.setAttribute("aria-label", "Quick emotes");
  for (const em of EMOTES) {
    const b = makeEl("button", "emote-btn", em.label);
    b.type = "button";
    b.dataset.emote = em.id;
    b.setAttribute("title", `${em.label} (${em.gesture})`);
    b.addEventListener("click", () => fireEmote(em));
    emoteStrip.appendChild(b);
  }

  const miniForm = makeEl("form", "stage-mini-form glass-panel liquid-glass hidden");
  miniForm.id = "stage-mini-form";
  miniForm.setAttribute("autocomplete", "off");
  const miniInput = makeEl("input", "stage-mini-input");
  miniInput.id = "stage-mini-input";
  miniInput.type = "text";
  miniInput.placeholder = "Say something to Aria...";
  miniInput.setAttribute("aria-label", "Quick message");
  const miniSend = makeEl("button", "send-btn", "Send");
  miniSend.type = "submit";
  miniForm.append(miniInput, miniSend);

  const dock = makeEl("nav", "stage-dock glass-panel liquid-glass hidden");
  dock.id = "stage-dock";
  dock.setAttribute("aria-label", "Living Stage controls");
  const dockMic = makeEl("button", "stage-dock-btn", "Mic");
  dockMic.id = "stage-mic-btn";
  dockMic.type = "button";
  dockMic.setAttribute("aria-pressed", "false");
  const dockEmotes = makeEl("button", "stage-dock-btn", "Emotes");
  dockEmotes.id = "stage-emotes-btn";
  dockEmotes.type = "button";
  dockEmotes.setAttribute("aria-expanded", "false");
  dockEmotes.setAttribute("title", "Toggle Emote Strip (Alt+E)");
  const dockType = makeEl("button", "stage-dock-btn", "Type");
  dockType.id = "stage-type-btn";
  dockType.type = "button";
  dockType.setAttribute("aria-expanded", "false");
  const dockExit = makeEl("button", "stage-dock-btn stage-exit-btn", "Exit Stage");
  dockExit.id = "stage-exit-btn";
  dockExit.type = "button";
  dock.append(dockMic, dockEmotes, dockType, dockExit);

  shell.append(subtitlePill, emoteStrip, miniForm, dock);

  function loadStoredStage() {
    try { return localStorage.getItem(STAGE_STORAGE_KEY) === "1"; } catch (_e) { return false; }
  }
  function saveStoredStage(on) {
    try { localStorage.setItem(STAGE_STORAGE_KEY, on ? "1" : "0"); } catch (_e) {}
  }

  function isSoundMuted() {
    if (typeof isMuted === "function" && isMuted()) return true;
    try { return localStorage.getItem("companion_muted") === "1"; } catch (_e) { return false; }
  }

  function playSoftChime(kind = "emote") {
    if (isSoundMuted()) return false;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (typeof Ctx !== "function") return false;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended" && typeof audioCtx.resume === "function") {
        audioCtx.resume().catch(() => {});
      }
      const patterns = {
        head:  [{ f: 523.25, t: 0.0, d: 0.14, g: 0.055 }, { f: 659.25, t: 0.065, d: 0.17, g: 0.05 }],
        cheek: [{ f: 783.99, t: 0.0, d: 0.12, g: 0.045 }, { f: 698.46, t: 0.055, d: 0.14, g: 0.04 }],
        poke:  [{ f: 293.66, t: 0.0, d: 0.10, g: 0.05 },  { f: 261.63, t: 0.07, d: 0.13, g: 0.045 }],
        emote: [{ f: 440.0,  t: 0.0, d: 0.13, g: 0.035 }],
      };
      const notes = patterns[kind] || patterns.emote;
      const t0 = audioCtx.currentTime;
      for (const n of notes) {
        const osc = audioCtx.createOscillator();
        const tri = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        tri.type = "triangle";
        osc.frequency.setValueAtTime(n.f, t0 + n.t);
        tri.frequency.setValueAtTime(n.f, t0 + n.t);
        const triGain = audioCtx.createGain();
        triGain.gain.setValueAtTime(0.28, t0 + n.t);
        gain.gain.setValueAtTime(0.0001, t0 + n.t);
        gain.gain.linearRampToValueAtTime(Math.min(0.08, n.g), t0 + n.t + 0.014);
        gain.gain.exponentialRampToValueAtTime(0.0001, t0 + n.t + n.d);
        osc.connect(gain);
        tri.connect(triGain);
        triGain.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(t0 + n.t);
        tri.start(t0 + n.t);
        osc.stop(t0 + n.t + n.d + 0.02);
        tri.stop(t0 + n.t + n.d + 0.02);
      }
      return true;
    } catch (_e) {
      return false;
    }
  }

  async function playMicroVoice(cue, { mode = "touch", chime = "emote" } = {}) {
    if (isSoundMuted()) return;
    if (!cue) {
      if (mode === "touch") playSoftChime(chime);
      return;
    }
    const entId = typeof presence.getEntityId === "function" ? presence.getEntityId() : "aria";
    const key = `${entId}:${cue}`;
    try {
      let entry = sfxCache.get(key);
      if (entry === undefined) {
        const res = await fetch(`/api/entities/${encodeURIComponent(entId)}/micro-voice/${encodeURIComponent(cue)}`);
        if (res.status === 204 || !res.ok) {
          entry = null;
          if (res.status === 204) sfxCache.set(key, null);
        } else {
          const source = String(res.headers?.get?.("X-Micro-Voice-Source") || "tts").toLowerCase();
          const blob = await res.blob();
          entry = (blob && blob.size > 0) ? { url: URL.createObjectURL(blob), source } : null;
          if (entry) sfxCache.set(key, entry);
        }
      }
      if (entry && entry.source === "custom") {
        if (typeof Audio === "function") {
          const audio = new Audio(entry.url);
          audio.volume = 0.72;
          await audio.play().catch(() => {});
        }
        return;
      }
      if (mode === "touch") {
        playSoftChime(chime);
        return;
      }
      // Emote strip: soft chime + gentle Kokoro clip (0.55), or chime-only fallback if unavailable.
      playSoftChime("emote");
      if (entry && entry.url && typeof Audio === "function") {
        const audio = new Audio(entry.url);
        audio.volume = 0.55;
        await audio.play().catch(() => {});
      }
    } catch (_e) {
      playSoftChime(chime);
    }
  }

  function applyReaction({ gesture, expression, cue, silent = false, mode = "touch", chime = "emote" }) {
    if (expression && typeof presence.setExpression === "function") {
      presence.setExpression(expression, null, { react: true });
    }
    if (gesture && typeof presence.playGesture === "function") {
      presence.playGesture(gesture);
    }
    if (!silent) {
      playMicroVoice(cue, { mode, chime });
    }
  }

  function fireEmote(em) {
    if (!em) return;
    applyReaction({ gesture: em.gesture, expression: em.expression, cue: em.cue, mode: "emote", chime: "emote" });
    showSubtitle(`${em.label}!`, { holdMs: 2200 });
  }

  function hideSubtitle() {
    if (subtitleTimer) { clearTimeout(subtitleTimer); subtitleTimer = null; }
    subtitlePill.classList.remove("visible");
    subtitlePill.classList.add("hidden");
  }

  function showSubtitle(text, optsSub = {}) {
    const clean = String(text || "").trim();
    if (!clean) return;
    if (optsSub.speaker) subtitleSpeaker.textContent = String(optsSub.speaker);
    subtitleText.textContent = clean;
    if (stageActive) {
      subtitlePill.classList.remove("hidden");
      subtitlePill.classList.add("visible");
    }
    if (subtitleTimer) { clearTimeout(subtitleTimer); subtitleTimer = null; }
    if (optsSub.persist) return;
    const ms = Math.max(1200, Number(optsSub.holdMs) || SUBTITLE_FADE_MS);
    subtitleTimer = setTimeout(() => {
      subtitleTimer = null;
      subtitlePill.classList.remove("visible");
      subtitlePill.classList.add("hidden");
    }, ms);
  }

  function setEmoteOpen(open) {
    emoteOpen = Boolean(open);
    emoteStrip.classList.toggle("hidden", !emoteOpen);
    shell.classList.toggle("has-emote-open", emoteOpen);
    dockEmotes.classList.toggle("active", emoteOpen);
    dockEmotes.setAttribute("aria-expanded", String(emoteOpen));
  }

  function setTypeOpen(open) {
    typeOpen = Boolean(open);
    miniForm.classList.toggle("hidden", !typeOpen);
    shell.classList.toggle("has-mini-open", typeOpen);
    dockType.classList.toggle("active", typeOpen);
    dockType.setAttribute("aria-expanded", String(typeOpen));
    if (typeOpen) setTimeout(() => miniInput.focus(), 20);
  }

  function spawnTapRipple(clientX, clientY) {
    const ring = makeEl("span", "stage-tap-ripple");
    ring.style.left = `${Math.round(clientX)}px`;
    ring.style.top = `${Math.round(clientY)}px`;
    shell.appendChild(ring);
    setTimeout(() => { try { ring.remove(); } catch (_e) {} }, 460);
  }

  function setStageMode(on, { persist = true } = {}) {
    stageActive = Boolean(on);
    shell.classList.toggle("stage-mode", stageActive);
    dock.classList.toggle("hidden", !stageActive);
    if (!stageActive) {
      setEmoteOpen(false);
      setTypeOpen(false);
      subtitlePill.classList.add("hidden");
      subtitlePill.classList.remove("visible");
    }
    if (stageBtn) {
      stageBtn.classList.toggle("active", stageActive);
      stageBtn.setAttribute("aria-pressed", String(stageActive));
    }
    if (persist) saveStoredStage(stageActive);
    if (presence._vrm && typeof presence._vrm._onResize === "function") {
      try { presence._vrm._onResize(); } catch (_e) {}
    }
    window.dispatchEvent(new Event("resize"));
  }

  function syncMicState(listening) {
    dockMic.classList.toggle("listening", Boolean(listening));
    dockMic.setAttribute("aria-pressed", String(Boolean(listening)));
    dockMic.textContent = listening ? "Listening…" : "Mic";
  }

  function handleZoneTap(zone) {
    const now = Date.now();
    const esc = evaluatePokeEscalation(pokeHistory, now);
    pokeHistory = esc.history;
    if (esc.escalated) {
      pokeHistory = [];
      lastTapAt = now;
      const expr = Math.random() < 0.5 ? "deadpan" : "angry";
      applyReaction({ gesture: "arms_crossed", expression: expr, cue: "hmph", mode: "touch", chime: "poke" });
      showSubtitle("Hmph!", { holdMs: 2200 });
      return { zone, escalated: true, gesture: "arms_crossed", expression: expr };
    }
    if (now - lastTapAt < TAP_COOLDOWN_MS) return null;
    lastTapAt = now;
    if (zone === "head") {
      headToggle = !headToggle;
      const reaction = headToggle
        ? { gesture: "nod", expression: "happy", cue: "hehe", mode: "touch", chime: "head" }
        : { gesture: "bashful", expression: "shy", cue: "hmm", mode: "touch", chime: "head" };
      applyReaction(reaction);
      return { zone, escalated: false, ...reaction };
    }
    if (zone === "cheek") {
      cheekToggle = !cheekToggle;
      const reaction = cheekToggle
        ? { gesture: "shake", expression: "pout", cue: "hmph", mode: "touch", chime: "cheek" }
        : { gesture: "shake", expression: "surprised", cue: "ooh", mode: "touch", chime: "cheek" };
      applyReaction(reaction);
      return { zone, escalated: false, ...reaction };
    }
    if (zone === "hand") {
      applyReaction({ gesture: "wave", expression: "happy", cue: "nice", mode: "touch", chime: "head" });
      return { zone, escalated: false, gesture: "wave", expression: "happy" };
    }
    if (zone === "body") {
      applyReaction({ gesture: "nod", expression: "soft_smile", cue: "hey", mode: "touch", chime: "emote" });
      return { zone, escalated: false, gesture: "nod", expression: "soft_smile" };
    }
    return null;
  }

  const onPtrDown = (e) => {
    if (e.button !== 0) return;
    if (typeof isStageBlocked === "function" && isStageBlocked()) return;
    const target = e.target;
    if (!target || !target.classList || !target.classList.contains("aria-vrm-canvas")) return;
    ptrDown = { x: e.clientX, y: e.clientY, t: Date.now() };
  };
  const onPtrUp = (e) => {
    const start = ptrDown;
    ptrDown = null;
    if (!start || e.button !== 0) return;
    const dist = Math.hypot(e.clientX - start.x, e.clientY - start.y);
    const dur = Date.now() - start.t;
    if (dist >= TAP_MAX_DIST_PX || dur >= TAP_MAX_DURATION_MS) return;
    const bones = typeof presence.getProjectedBones === "function" ? presence.getProjectedBones() : null;
    const zone = classifyTapZone(e.clientX, e.clientY, bones);
    if (zone) {
      spawnTapRipple(e.clientX, e.clientY);
      handleZoneTap(zone);
    }
  };

  const onAfkLeave = () => { if (!hiddenAt) hiddenAt = Date.now(); };
  const onAfkReturn = () => {
    if (!hiddenAt) return;
    const awayMs = Date.now() - hiddenAt;
    hiddenAt = 0;
    if (awayMs >= AFK_RETURN_MS) {
      applyReaction({ gesture: "wave", expression: "soft_smile", cue: null, silent: true });
    }
  };
  const onVisChange = () => { if (document.hidden) onAfkLeave(); else onAfkReturn(); };

  const onKeyDown = (e) => {
    if (e.key === "Escape" && typeOpen) {
      e.preventDefault();
      setTypeOpen(false);
      return;
    }
    if (!e.altKey || e.ctrlKey || e.metaKey) return;
    const k = String(e.key || "").toLowerCase();
    if (k === "s") {
      e.preventDefault();
      setStageMode(!stageActive);
    } else if (k === "e") {
      e.preventDefault();
      setEmoteOpen(!emoteOpen);
    }
  };

  if (stageBtn) stageBtn.addEventListener("click", () => setStageMode(!stageActive));
  dockExit.addEventListener("click", () => setStageMode(false));
  dockEmotes.addEventListener("click", () => setEmoteOpen(!emoteOpen));
  dockType.addEventListener("click", () => setTypeOpen(!typeOpen));
  dockMic.addEventListener("click", () => { if (pttBtn) pttBtn.click(); });
  miniForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = miniInput.value.trim();
    if (!msg) return;
    miniInput.value = "";
    miniInput.focus();
    if (typeof onSendChat === "function") onSendChat(msg);
  });

  document.addEventListener("pointerdown", onPtrDown);
  document.addEventListener("pointerup", onPtrUp);
  document.addEventListener("visibilitychange", onVisChange);
  window.addEventListener("blur", onAfkLeave);
  window.addEventListener("focus", onAfkReturn);
  document.addEventListener("keydown", onKeyDown);

  if (loadStoredStage()) setStageMode(true, { persist: false });

  return {
    setStageMode,
    isStageMode: () => stageActive,
    setEmoteOpen,
    setTypeOpen,
    showSubtitle,
    hideSubtitle,
    playSoftChime,
    syncMicState,
    fireEmote: (id) => fireEmote(EMOTES.find((e) => e.id === id)),
    handleZoneTap,
    setSpeakerName: (nm) => { if (nm) subtitleSpeaker.textContent = String(nm); },
    destroy() {
      hideSubtitle();
      document.removeEventListener("pointerdown", onPtrDown);
      document.removeEventListener("pointerup", onPtrUp);
      document.removeEventListener("visibilitychange", onVisChange);
      window.removeEventListener("blur", onAfkLeave);
      window.removeEventListener("focus", onAfkReturn);
      document.removeEventListener("keydown", onKeyDown);
      for (const item of sfxCache.values()) { if (item && item.url) URL.revokeObjectURL(item.url); }
      sfxCache.clear();
      if (audioCtx && typeof audioCtx.close === "function") { audioCtx.close().catch(() => {}); audioCtx = null; }
      subtitlePill.remove();
      emoteStrip.remove();
      miniForm.remove();
      dock.remove();
    },
  };
}
