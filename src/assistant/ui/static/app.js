import { AriaPresence } from "/static/presence.js";
import { createSettingsController } from "/static/settings.js";
import { createUtilityPanels } from "/static/utility_panels.js";
import { createHybridVision } from "/static/hybrid_vision.js";
import { initStageLife } from "/static/stage_life.js";

const TOKEN = document.querySelector('meta[name="companion-token"]')?.getAttribute("content") || "";
const STATE_LABELS = {
  IDLE: "Ready",
  LISTENING: "Listening...",
  THINKING: "Thinking...",
  SPEAKING: "Speaking...",
  EXECUTING: "Working...",
  WAITING_APPROVAL: "Approval needed",
};

const appShell = document.getElementById("app-shell");
const roomStage = document.getElementById("room-stage");
const lifeSubtitle = document.getElementById("life-subtitle");
const brandDot = document.getElementById("brand-dot");
const brandName = document.getElementById("brand-name");
const entityQuickBar = document.getElementById("entity-quick-bar");
const statePill = document.getElementById("state-pill");
const cleanViewBtn = document.getElementById("clean-view-btn");
const stageModeBtn = document.getElementById("stage-mode-btn");
const restoreUiBtn = document.getElementById("restore-ui-btn");
const healthPill = document.getElementById("health-pill");
const monitorCard = document.getElementById("monitor-card");
const monitorClose = document.getElementById("monitor-close");
const hubOpenBtn = document.getElementById("hub-open-btn");
const hubModalBackdrop = document.getElementById("hub-modal-backdrop");
const hubModal = document.getElementById("hub-modal");
const hubClose = document.getElementById("hub-close");
const drawerTitle = document.getElementById("drawer-title");
const memSavedPane = document.getElementById("mem-saved-pane");
const tabLearned = document.getElementById("tab-learned");
const remBadge = document.getElementById("rem-badge");

const feed = document.getElementById("chat-feed");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const modelChip = document.getElementById("model-chip");
const kbChip = document.getElementById("kb-chip");
const voiceEngine = document.getElementById("voice-engine");
const stageInfo = document.getElementById("stage-info");
const voiceStatus = document.getElementById("voice-status");
const pttBtn = document.getElementById("ptt-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const reindexBtn = document.getElementById("reindex-btn");

const memAddToggle = document.getElementById("mem-add-toggle");
const memAddForm = document.getElementById("mem-add-form");
const memAddCat = document.getElementById("mem-add-cat");
const memAddInput = document.getElementById("mem-add-input");
const memRefresh = document.getElementById("mem-refresh");
const memoryList = document.getElementById("memory-list");

const reflectBtn = document.getElementById("reflect-btn");
const reflectStatus = document.getElementById("reflect-status");
const learnedList = document.getElementById("learned-list");
const remRefresh = document.getElementById("rem-refresh");
const kbRefresh = document.getElementById("kb-refresh");
const auditRefresh = document.getElementById("audit-refresh");
const reminderList = document.getElementById("reminder-list");

const approvalOverlay = document.getElementById("approval-overlay");
const confirmCard = document.getElementById("confirm-modal");
const confirmTool = document.getElementById("confirm-tool");
const confirmPreview = document.getElementById("confirm-preview");
const confirmOnce = document.getElementById("confirm-once");
const confirmSession = document.getElementById("confirm-session");
const confirmAlways = document.getElementById("confirm-always");
const confirmDeny = document.getElementById("confirm-deny");
const btnStopTurn = document.getElementById("btn-stop-turn");

AriaPresence.init(roomStage);

let thinkMode = "auto";
try {
  const st = localStorage.getItem("companion_think_mode");
  if (st === "auto" || st === "on" || st === "off") thinkMode = st;
} catch (_e) {}
let isListening = false;
let voiceBargeInEnabled = false;
let voiceBargeInMode = "headphone";
let voiceSpeakerAecExperimental = false;
let currentState = "IDLE";
let inFlightCount = 0;
let activeConfirmId = null;
let prevConfirmFocus = null;
let lastPendingConfirm = null;
let activeStreamCtrl = null;
let pollTimer = null;
let appliedServerUi = false;
let openDrawerTab = "knowledge";
let memSubTab = "saved";
let hubOpen = false;

function headers() {
  return { "Content-Type": "application/json", "X-Companion-Token": TOKEN };
}

function activeLang() {
  return "en";
}

function applyEntitiesHud(entities, speakerId) {
  if (!Array.isArray(entities) || !entities.length) return;
  const active = entities.find((e) => e.id === speakerId) || entities[0];
  if (active) {
    brandName.textContent = active.name;
    document.title = active.name;
    if (brandDot) brandDot.dataset.accent = active.theme_preset?.accent || "amber";
  }
  if (!entityQuickBar) return;
  entityQuickBar.textContent = "";
  if (entities.length <= 1) {
    entityQuickBar.classList.add("hidden");
    return;
  }
  entityQuickBar.classList.remove("hidden");
  for (const e of entities) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `ent-dot-btn${e.id === speakerId ? " active" : ""}`;
    b.textContent = e.name;
    b.title = e.kind === "pet" ? `Bring ${e.name} through a portal` : `Switch to ${e.name}`;
    b.addEventListener("click", () => settingsCtrl.summonEntity(e.id, e.kind === "pet" ? "portal" : "switch"));
    entityQuickBar.appendChild(b);
  }
}

const settingsCtrl = createSettingsController({
  appShell,
  headers,
  applyTheme: (t) => applyTheme(t),
  presence: AriaPresence,
  onWorldChange: (payload) => {
    AriaPresence.setWorld(payload);
    if (payload?.life) applyLifeSnapshot(payload.life);
    if (payload?.entities) applyEntitiesHud(payload.entities, payload.active_speaker);
  },
});
AriaPresence.onInteract((anchorId) => settingsCtrl.interactAnchor(anchorId));
const utilityPanels = createUtilityPanels({ runConfirmedAction, onMemoriesChanged: () => loadMemories() });

function applyTheme(theme) {
  const clean = theme === "warm" ? "warm" : "midnight";
  document.documentElement.dataset.theme = clean;
  AriaPresence.setTheme(clean);
  settingsCtrl.syncThemeButtons(clean);
  try { localStorage.setItem("companion_theme", clean); } catch (_e) {}
}

function isTurnActive() {
  if (currentState === "SPEAKING" || currentState === "THINKING" || currentState === "EXECUTING") return true;
  return Boolean(activeStreamCtrl || (inFlightCount > 0 && !activeConfirmId && currentState !== "WAITING_APPROVAL"));
}

function syncStopButton() {
  if (!btnStopTurn) return;
  btnStopTurn.classList.toggle("hidden", !isTurnActive());
}

function buildMicConstraints() {
  if (voiceSpeakerAecExperimental && voiceBargeInMode === "speaker_experimental") {
    return {
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    };
  }
  return { audio: true };
}

async function requestBrowserMicStream() {
  if (!navigator?.mediaDevices?.getUserMedia) return null;
  return navigator.mediaDevices.getUserMedia(buildMicConstraints());
}

function handleBargeInEvent(data) {
  clearBeatTimers();
  if (activeRevealCancel) activeRevealCancel();
  AriaPresence.setVisemes([]);
  AriaPresence.setAudioLevel(0);
  setUIState("LISTENING");
  if (voiceStatus) {
    const mode = data?.mode === "speaker_experimental" ? "AEC" : "VAD";
    voiceStatus.textContent = `interrupted (${mode})`;
  }
}

async function stopActiveTurn() {
  const ctrl = activeStreamCtrl;
  activeStreamCtrl = null;
  if (ctrl) ctrl.abort();
  clearBeatTimers();
  if (activeRevealCancel) activeRevealCancel();
  AriaPresence.setVisemes([]);
  AriaPresence.setAudioLevel(0);
  sendBtn.disabled = false;
  setUIState("IDLE");
  await fetch("/api/voice/cancel", { method: "POST", headers: headers(), body: JSON.stringify({}) }).catch(() => {});
  pollStatus();
}

function setUIState(st) {
  const clean = st || "IDLE";
  currentState = clean;
  statePill.dataset.state = clean;
  statePill.textContent = STATE_LABELS[clean] || clean;
  AriaPresence.setState(clean);
  syncStopButton();
}

function applyLifeSnapshot(life) {
  if (!life) return;
  AriaPresence.setLife(life);
  if (AriaPresence.isPortrait && AriaPresence.isPortrait()) {
    lifeSubtitle.textContent = "Portrait";
    lifeSubtitle.title = [life.local_time, "Portrait Focus"].filter(Boolean).join(" · ");
    return;
  }
  const act = life.activity ? life.activity.charAt(0).toUpperCase() + life.activity.slice(1) : "";
  lifeSubtitle.textContent = life.place_label || "World";
  lifeSubtitle.title = [life.local_time, life.place_label, act].filter(Boolean).join(" · ");
}

function setCleanView(on) {
  appShell.classList.toggle("clean-view", Boolean(on));
  if (on) closeDrawer();
}

function toggleMonitorCard(force) {
  if (!monitorCard) return;
  const shouldHide = typeof force === "boolean" ? !force : !monitorCard.classList.contains("hidden");
  monitorCard.classList.toggle("hidden", shouldHide);
  healthPill?.setAttribute("aria-expanded", String(!shouldHide));
  if (!shouldHide) utilityPanels.refreshHealth();
}

function closeDrawer() {
  hubOpen = false;
  hubModalBackdrop?.classList.add("hidden");
  hubModal?.classList.add("hidden");
  hubOpenBtn?.classList.remove("active");
  hubOpenBtn?.setAttribute("aria-expanded", "false");
  if (AriaPresence.setEditMode) AriaPresence.setEditMode(false);
}

function openHubModal(tab) {
  hubOpen = true;
  hubModalBackdrop?.classList.remove("hidden");
  hubModal?.classList.remove("hidden");
  hubOpenBtn?.classList.add("active");
  hubOpenBtn?.setAttribute("aria-expanded", "true");
  switchDrawerTab(tab || openDrawerTab || "knowledge");
}

function toggleHubModal() {
  if (hubOpen) closeDrawer();
  else openHubModal();
}

const DRAWER_TITLES = {
  knowledge: "Knowledge & Folders",
  memory: "Memory",
  reminders: "Reminders",
  audit: "Audit Log",
  settings: "Settings",
};

function syncMemoryHeaderActions() {
  const inMemory = openDrawerTab === "memory";
  memAddToggle.classList.toggle("hidden", !inMemory || memSubTab !== "saved");
  memRefresh.classList.toggle("hidden", !inMemory || memSubTab !== "saved");
  reflectBtn.classList.toggle("hidden", !inMemory || memSubTab !== "learned");
}

function switchMemorySubTab(sub, shouldLoad = true) {
  memSubTab = sub === "learned" ? "learned" : "saved";
  document.querySelectorAll("[data-mem-sub]").forEach((b) => {
    const active = b.dataset.memSub === memSubTab;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  memSavedPane?.classList.toggle("hidden", memSubTab !== "saved");
  tabLearned?.classList.toggle("hidden", memSubTab !== "learned");
  syncMemoryHeaderActions();
  if (shouldLoad) {
    if (memSubTab === "learned") loadLearning();
    else { loadMemories(); utilityPanels.loadMemoryProposals(); }
  }
}

function switchDrawerTab(tab) {
  const next = DRAWER_TITLES[tab] ? tab : "knowledge";
  openDrawerTab = next;
  drawerTitle.textContent = DRAWER_TITLES[next] || "Hub";
  document.querySelectorAll("[data-drawer-tab]").forEach((b) => {
    const active = b.dataset.drawerTab === next;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  syncMemoryHeaderActions();
  remRefresh.classList.toggle("hidden", next !== "reminders");
  kbRefresh.classList.toggle("hidden", next !== "knowledge");
  auditRefresh.classList.toggle("hidden", next !== "audit");
  for (const name of ["knowledge", "memory", "reminders", "audit", "settings"]) {
    document.getElementById(`tab-${name}`)?.classList.toggle("hidden", name !== next);
  }
  if (next === "knowledge") utilityPanels.loadKbRoots();
  else if (next === "memory") switchMemorySubTab(memSubTab, true);
  else if (next === "reminders") loadReminders();
  else if (next === "audit") utilityPanels.loadAudit();
  else if (next === "settings") { settingsCtrl.loadWorld(); settingsCtrl.loadAssistantSettings(); }
}

function renderFormattedText(target, rawText) {
  target.textContent = "";
  const parts = String(rawText || "").split(/(```[\s\S]*?```)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("```") && part.endsWith("```") && part.length >= 6) {
      const inner = part.slice(3, -3).replace(/^[a-zA-Z0-9_-]*\n/, "");
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = inner;
      pre.appendChild(code);
      target.appendChild(pre);
    } else {
      const tokens = part.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*[^*\s]\*|\*[^*\s]\*)/g);
      for (const tok of tokens) {
        if (!tok) continue;
        if (tok.startsWith("`") && tok.endsWith("`") && tok.length >= 2) {
          const c = document.createElement("code");
          c.textContent = tok.slice(1, -1);
          target.appendChild(c);
        } else if (tok.startsWith("**") && tok.endsWith("**") && tok.length >= 4) {
          const b = document.createElement("strong");
          b.textContent = tok.slice(2, -2);
          target.appendChild(b);
        } else if (tok.startsWith("*") && tok.endsWith("*") && !tok.startsWith("**") && tok.length >= 3) {
          const em = document.createElement("em");
          em.textContent = tok.slice(1, -1);
          target.appendChild(em);
        } else {
          target.appendChild(document.createTextNode(tok));
        }
      }
    }
  }
}

let activeBeatTimers = [];
let activeEditClose = null;

function closeActiveEditBox() {
  if (activeEditClose) {
    const fn = activeEditClose;
    activeEditClose = null;
    fn();
  }
}

function clearBeatTimers() {
  for (const id of activeBeatTimers) clearTimeout(id);
  activeBeatTimers = [];
  if (AriaPresence?._vrm?.cancelShowcase) AriaPresence._vrm.cancelShowcase();
}

function scheduleExpressionShowcase(expressions, stepMs = 1400) {
  clearBeatTimers();
  const list = Array.isArray(expressions) ? expressions.filter(Boolean) : [];
  if (!list.length) return;
  if (AriaPresence?._vrm?.playExpressionShowcase) {
    AriaPresence._vrm.playExpressionShowcase(list, stepMs);
    return;
  }
  const step = Math.max(400, Number(stepMs) || 1400);
  list.forEach((expr, idx) => {
    if (idx === 0) AriaPresence.setExpression(expr, undefined, { react: true });
    else activeBeatTimers.push(setTimeout(() => AriaPresence.setExpression(expr, undefined, { react: true }), idx * step));
  });
}

function scheduleSilentBeats(beats) {
  clearBeatTimers();
  if (!Array.isArray(beats) || !beats.length) return;
  for (const b of beats) {
    if (!b || !b.expression) continue;
    const delay = Math.max(0, Number(b.time_ms) || 0);
    if (delay === 0) {
      AriaPresence.setExpression(b.expression, b.blend, { react: false });
    } else {
      const tid = setTimeout(() => {
        AriaPresence.setExpression(b.expression, b.blend, { react: false });
      }, delay);
      activeBeatTimers.push(tid);
    }
  }
}

async function submitStyleFeedback(payload) {
  const res = await fetch("/api/feedback", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({ ok: false }));
  return { ok: res.ok && Boolean(data.ok), data };
}

const ACTION_SVG_PATHS = {
  upvote: ["M7 10v12", "M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"],
  downvote: ["M17 14V2", "M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"],
  edit: ["M12 20h9", "M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"],
  copy: ["M9 9h11a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2Z", "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"],
  check: ["M20 6 9 17l-5-5"],
};

function makeActionIcon(name) {
  const ns = ["http", "://www.w3.org/2000/svg"].join("");
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "15");
  svg.setAttribute("height", "15");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.75");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ACTION_SVG_PATHS[name] || []) {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", d);
    svg.appendChild(p);
  }
  return svg;
}

function makeActionBtn(action, label, title) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-action-btn";
  btn.dataset.action = action;
  btn.setAttribute("aria-label", label);
  btn.title = title;
  btn.appendChild(makeActionIcon(action));
  return btn;
}

async function copyTextSafe(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_e) {}
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return Boolean(ok);
  } catch (_e) {
    return false;
  }
}

function attachBubbleFeedback(bubble, meta) {
  if (!bubble?.wrap || !bubble.body || !meta?.userText || !meta?.replyText) return;
  const old = bubble.wrap.querySelector(".msg-actions");
  if (old) old.remove();
  const bar = document.createElement("div");
  bar.className = "msg-actions";
  const upBtn = makeActionBtn("upvote", "Good reply", "Save as good reply");
  const downBtn = makeActionBtn("downvote", "Poor reply", "Mark reply for improvement");
  const editBtn = makeActionBtn("edit", "Edit ideal reply", "Edit reply to teach Aria your style");
  const copyBtn = makeActionBtn("copy", "Copy reply", "Copy reply");
  const status = document.createElement("span");
  status.className = "fb-status";
  let statusTimer = null;
  let copyTimer = null;
  const showStatus = (msg) => {
    clearTimeout(statusTimer);
    status.textContent = msg;
    bar.classList.add("has-status");
    statusTimer = setTimeout(() => { status.textContent = ""; bar.classList.remove("has-status"); }, 1800);
  };
  const syncActiveBar = () => {
    bar.classList.toggle("has-active", upBtn.classList.contains("is-active") || downBtn.classList.contains("is-active"));
  };
  upBtn.addEventListener("click", async () => {
    upBtn.disabled = true;
    let out = { ok: false };
    try {
      out = await submitStyleFeedback({
        action: "upvote", user_text: meta.userText, assistant_reply: meta.replyText,
        lang: meta.lang || activeLang(), vibe: meta.vibe || "",
      });
    } catch (_e) { out = { ok: false }; }
    upBtn.disabled = false;
    if (out.ok) {
      upBtn.classList.add("is-active");
      downBtn.classList.remove("is-active");
      syncActiveBar();
      showStatus("Saved");
    } else {
      showStatus("Failed");
    }
  });
  downBtn.addEventListener("click", async () => {
    downBtn.disabled = true;
    let out = { ok: false };
    try {
      out = await submitStyleFeedback({
        action: "downvote", user_text: meta.userText, assistant_reply: meta.replyText,
        lang: meta.lang || activeLang(), vibe: meta.vibe || "",
      });
    } catch (_e) { out = { ok: false }; }
    downBtn.disabled = false;
    if (out.ok) {
      downBtn.classList.add("is-active");
      upBtn.classList.remove("is-active");
      syncActiveBar();
      showStatus("Noted");
    } else {
      showStatus("Failed");
    }
  });
  copyBtn.addEventListener("click", async () => {
    const ok = await copyTextSafe(meta.replyText);
    if (!ok) { showStatus("Copy failed"); return; }
    clearTimeout(copyTimer);
    copyBtn.textContent = "";
    copyBtn.appendChild(makeActionIcon("check"));
    copyBtn.classList.add("is-active");
    copyTimer = setTimeout(() => {
      copyBtn.textContent = "";
      copyBtn.appendChild(makeActionIcon("copy"));
      copyBtn.classList.remove("is-active");
    }, 1400);
  });
  editBtn.addEventListener("click", () => {
    if (bar.classList.contains("editing")) {
      closeActiveEditBox();
      return;
    }
    closeActiveEditBox();
    bar.classList.add("editing");
    const box = document.createElement("div");
    box.className = "feedback-edit-box";
    const ta = document.createElement("textarea");
    ta.value = meta.replyText;
    const acts = document.createElement("div");
    acts.className = "feedback-edit-actions";
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "fb-btn";
    cancelBtn.textContent = "Cancel";
    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "fb-btn";
    saveBtn.textContent = "Save";
    const closeBox = () => {
      box.remove();
      bar.classList.remove("editing");
      if (activeEditClose === closeBox) activeEditClose = null;
    };
    activeEditClose = closeBox;
    cancelBtn.addEventListener("click", closeBox);
    saveBtn.addEventListener("click", async () => {
      const edited = ta.value.trim();
      if (!edited) {
        closeBox();
        return;
      }
      saveBtn.disabled = true;
      cancelBtn.disabled = true;
      let out = { ok: false };
      try {
        out = await submitStyleFeedback({
          action: "edit", user_text: meta.userText, assistant_reply: meta.replyText,
          edited_reply: edited, lang: meta.lang || activeLang(), vibe: meta.vibe || "",
        });
      } catch (_err) {
        out = { ok: false };
      } finally {
        saveBtn.disabled = false;
        cancelBtn.disabled = false;
      }
      if (out.ok) {
        meta.replyText = edited;
        renderFormattedText(bubble.body, edited);
        upBtn.classList.add("is-active");
        downBtn.classList.remove("is-active");
        syncActiveBar();
        closeBox();
        showStatus("Saved");
      } else {
        showStatus(out.data?.error || "Save failed");
      }
    });
    acts.append(cancelBtn, saveBtn);
    box.append(ta, acts);
    bubble.wrap.appendChild(box);
    ta.focus();
  });
  bar.append(upBtn, downBtn, editBtn, copyBtn, status);
  bubble.wrap.appendChild(bar);
}

function addBubble(role, text = "") {
  const w = feed.querySelector(".welcome-card");
  if (w) w.remove();
  const wrap = document.createElement("div");
  wrap.className = `bubble ${role}`;
  const body = document.createElement("div");
  body.className = "bubble-body";
  renderFormattedText(body, text);
  wrap.appendChild(body);
  feed.appendChild(wrap);
  feed.scrollTop = feed.scrollHeight;
  return { wrap, body };
}

function showWelcome() {
  feed.textContent = "";
  const w = document.createElement("div");
  w.className = "welcome-card";
  const t = document.createElement("p");
  t.className = "welcome-title";
  t.textContent = "Ready when you are.";
  const s = document.createElement("p");
  s.className = "welcome-sub";
  s.textContent = "Local-first chat, grounded project search, living memory, and voice — all on your machine.";
  w.append(t, s);
  feed.appendChild(w);
}

function attachKbChips(wrap, hits) {
  if (!hits || !hits.length) return;
  const details = document.createElement("details");
  details.className = "kb-details";
  const summary = document.createElement("summary");
  summary.textContent = `[KB] ${hits.length} source hit${hits.length === 1 ? "" : "s"}`;
  const list = document.createElement("ul");
  list.className = "kb-list";
  for (const h of hits) {
    const li = document.createElement("li");
    li.textContent = h;
    list.appendChild(li);
  }
  details.append(summary, list);
  wrap.appendChild(details);
  feed.scrollTop = feed.scrollHeight;
}

function isConfirmVisible() {
  return Boolean(
    confirmCard && !confirmCard.classList.contains("hidden")
    && (!approvalOverlay || !approvalOverlay.classList.contains("hidden"))
  );
}

function syncApprovalPill() {
  if (!statePill) return;
  const pending = Boolean(activeConfirmId);
  statePill.classList.toggle("clickable", pending);
  if (pending) {
    statePill.setAttribute("role", "button");
    statePill.setAttribute("tabindex", "0");
    statePill.title = "Focus pending approval";
  } else {
    statePill.removeAttribute("role");
    statePill.removeAttribute("tabindex");
    statePill.removeAttribute("title");
  }
}

function restoreConfirmFocus() {
  const target = prevConfirmFocus;
  prevConfirmFocus = null;
  if (target && target.isConnected && typeof target.focus === "function") {
    try { target.focus({ preventScroll: true }); } catch (_e) { target.focus(); }
  }
}

function focusConfirmOverlay() {
  if (!activeConfirmId) return;
  if (lastPendingConfirm) showConfirm(lastPendingConfirm);
  if (confirmOnce && typeof confirmOnce.focus === "function") {
    try { confirmOnce.focus({ preventScroll: true }); } catch (_e) { confirmOnce.focus(); }
  }
}

function showConfirm(pending) {
  if (!pending) {
    const wasOpen = Boolean(activeConfirmId || isConfirmVisible());
    activeConfirmId = null;
    lastPendingConfirm = null;
    approvalOverlay?.classList.add("hidden");
    confirmCard.classList.add("hidden");
    syncApprovalPill();
    syncStopButton();
    if (wasOpen) restoreConfirmFocus();
    return;
  }
  const isNew = activeConfirmId !== pending.id || !isConfirmVisible();
  if (isNew && document.activeElement && !confirmCard.contains(document.activeElement)) {
    prevConfirmFocus = document.activeElement;
  }
  activeConfirmId = pending.id;
  lastPendingConfirm = pending;
  confirmTool.textContent = pending.tool || "confirm_write";
  confirmPreview.textContent = pending.summary || pending.preview || "";
  approvalOverlay?.classList.remove("hidden");
  confirmCard.classList.remove("hidden");
  syncApprovalPill();
  setUIState("WAITING_APPROVAL");
  if (isNew && confirmOnce && typeof confirmOnce.focus === "function") {
    try { confirmOnce.focus({ preventScroll: true }); } catch (_e) { confirmOnce.focus(); }
  }
}

async function resolveConfirm(decision) {
  if (!activeConfirmId) return;
  const id = activeConfirmId;
  const dec = typeof decision === "string" ? decision : (decision ? "once" : "deny");
  activeConfirmId = null;
  lastPendingConfirm = null;
  approvalOverlay?.classList.add("hidden");
  confirmCard.classList.add("hidden");
  syncApprovalPill();
  syncStopButton();
  restoreConfirmFocus();
  try {
    await fetch("/api/confirm", { method: "POST", headers: headers(), body: JSON.stringify({ id, decision: dec, approved: dec !== "deny" }) });
  } finally {
    pollStatus();
  }
}

async function runConfirmedAction(url, method, body) {
  inFlightCount += 1;
  schedulePoll();
  setTimeout(pollStatus, 80);
  try {
    const opts = { method, headers: headers() };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
    return { ok: Boolean(res.ok && data.ok), data };
  } catch (err) {
    return { ok: false, data: { error: err.message } };
  } finally {
    inFlightCount = Math.max(0, inFlightCount - 1);
    await pollStatus();
    schedulePoll();
  }
}

async function loadScenes() {
  try {
    const res = await fetch("/api/scenes", { cache: "no-store" });
    if (res.ok) AriaPresence.setCustomScenes((await res.json()).scenes || []);
  } catch (_e) {}
}

async function loadLife() {
  try {
    const res = await fetch("/api/life", { cache: "no-store" });
    if (res.ok) applyLifeSnapshot(await res.json());
  } catch (_e) {}
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history", { cache: "no-store" });
    if (!res.ok) return;
    const msgs = (await res.json()).messages || [];
    if (!msgs.length) return;
    feed.textContent = "";
    let lastUserText = "";
    for (const m of msgs) {
      const role = m.role === "user" ? "user" : "assistant";
      const content = m.content || "";
      const b = addBubble(role, content);
      if (role === "user") lastUserText = content;
      else if (lastUserText && content) attachBubbleFeedback(b, { userText: lastUserText, replyText: content, lang: activeLang(), vibe: "" });
    }
  } catch (_e) {}
}

async function loadMemories() {
  try {
    const res = await fetch("/api/memories", { cache: "no-store" });
    if (!res.ok) return;
    const rows = (await res.json()).memories || [];
    memoryList.textContent = "";
    if (!rows.length) {
      const e = document.createElement("div");
      e.className = "empty-note";
      e.textContent = "No saved memories yet.";
      memoryList.appendChild(e);
      return;
    }
    const groups = new Map();
    for (const r of rows) {
      const cat = r.category || "general";
      if (!groups.has(cat)) groups.set(cat, []);
      groups.get(cat).push(r);
    }
    for (const [cat, items] of groups.entries()) {
      const sec = document.createElement("div");
      sec.dataset.memCat = cat;
      const label = document.createElement("div");
      label.className = "group-label";
      label.textContent = cat;
      sec.appendChild(label);
      for (const item of items) {
        const card = document.createElement("div");
        card.className = "item-card";
        const row = document.createElement("div");
        row.className = "item-row";
        const text = document.createElement("span");
        text.className = "item-text";
        text.textContent = item.content;
        const del = document.createElement("button");
        del.type = "button";
        del.className = "item-del-btn";
        del.title = "Delete memory";
        del.setAttribute("aria-label", "Delete memory");
        del.textContent = "×";
        del.addEventListener("click", async () => {
          const out = await runConfirmedAction(`/api/memories/${item.id}`, "DELETE");
          if (out.ok) loadMemories();
        });
        row.append(text, del);
        card.appendChild(row);
        sec.appendChild(card);
      }
      memoryList.appendChild(sec);
    }
    utilityPanels.applyMemoryFilter();
  } catch (_e) {}
}

async function loadLearning() {
  try {
    const res = await fetch("/api/learning", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const lessons = data.lessons || [];
    const episodes = data.episodes || [];
    learnedList.textContent = "";
    if (!lessons.length && !episodes.length) {
      const e = document.createElement("div");
      e.className = "empty-note";
      e.textContent = "No learned lessons or episodes yet.";
      learnedList.appendChild(e);
      return;
    }
    if (lessons.length) {
      const lbl = document.createElement("div");
      lbl.className = "group-label";
      lbl.textContent = "Active Lessons";
      learnedList.appendChild(lbl);
      for (const l of lessons) {
        const card = document.createElement("div");
        card.className = "item-card";
        const row = document.createElement("div");
        row.className = "item-row";
        const txt = document.createElement("span");
        txt.className = "item-text";
        txt.textContent = l.lesson;
        const forget = document.createElement("button");
        forget.type = "button";
        forget.className = "hud-btn";
        forget.textContent = "Forget";
        forget.addEventListener("click", async () => {
          const out = await runConfirmedAction(`/api/learning/lessons/${l.id}`, "DELETE");
          if (out.ok) loadLearning();
        });
        row.append(txt, forget);
        const meta = document.createElement("div");
        meta.className = "item-meta mono";
        const tChip = document.createElement("span");
        tChip.className = "tag-chip";
        tChip.textContent = l.topic_key;
        const cChip = document.createElement("span");
        cChip.className = "tag-chip";
        cChip.textContent = `${Math.round(Number(l.confidence || 0) * 100)}%`;
        meta.append(tChip, cChip);
        if (l.when_tags) {
          const wChip = document.createElement("span");
          wChip.className = "tag-chip";
          wChip.textContent = l.when_tags;
          meta.appendChild(wChip);
        }
        card.append(row, meta);
        learnedList.appendChild(card);
      }
    }
    if (episodes.length) {
      const lbl = document.createElement("div");
      lbl.className = "group-label";
      lbl.textContent = "Recent Episodes";
      learnedList.appendChild(lbl);
      for (const ep of episodes) {
        const card = document.createElement("div");
        card.className = "item-card";
        const txt = document.createElement("div");
        txt.className = "item-text";
        txt.textContent = ep.summary;
        const meta = document.createElement("div");
        meta.className = "item-meta mono";
        meta.textContent = [ep.mood, ep.topics].filter(Boolean).join(" · ") || ep.session_id;
        card.append(txt, meta);
        learnedList.appendChild(card);
      }
    }
  } catch (_e) {}
}

async function loadReminders() {
  try {
    const res = await fetch("/api/reminders", { cache: "no-store" });
    if (!res.ok) return;
    const rows = (await res.json()).reminders || [];
    reminderList.textContent = "";
    if (!rows.length) {
      const e = document.createElement("div");
      e.className = "empty-note";
      e.textContent = "No pending reminders.";
      reminderList.appendChild(e);
      return;
    }
    for (const r of rows) {
      const card = document.createElement("div");
      card.className = "item-card";
      const txt = document.createElement("div");
      txt.className = "item-text";
      txt.textContent = r.label;
      const meta = document.createElement("div");
      meta.className = "item-meta mono";
      meta.textContent = `#${r.id} · ${String(r.due_at || "").replace("T", " ").slice(0, 16)} UTC`;
      card.append(txt, meta);
      reminderList.appendChild(card);
    }
  } catch (_e) {}
}

function renderMemoryHint(category, content) {
  const chip = document.createElement("div");
  chip.className = "memory-hint-chip";
  const label = document.createElement("span");
  label.textContent = "Remember: ";
  const text = document.createElement("span");
  text.className = "memory-hint-text";
  text.textContent = `"${content}"`;
  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "hint-btn save";
  saveBtn.textContent = "Save";
  const dismissBtn = document.createElement("button");
  dismissBtn.type = "button";
  dismissBtn.className = "hint-btn";
  dismissBtn.textContent = "Dismiss";
  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = dismissBtn.disabled = true;
    const out = await runConfirmedAction("/api/memories", "POST", { category, content });
    if (out.ok) { chip.remove(); loadMemories(); }
    else { saveBtn.disabled = dismissBtn.disabled = false; }
  });
  dismissBtn.addEventListener("click", () => chip.remove());
  chip.append(label, text, saveBtn, dismissBtn);
  feed.appendChild(chip);
  feed.scrollTop = feed.scrollHeight;
}

function renderEscalationHint(data, fallbackPrompt, anchorWrap) {
  const prompt = String(data?.prompt || fallbackPrompt || "").trim();
  if (!prompt) return;
  const reasons = Array.isArray(data?.reasons) ? data.reasons.filter(Boolean) : [];
  const score = typeof data?.score === "number" ? data.score.toFixed(2) : "";
  const tooltip = [
    reasons.length ? `Signals: ${reasons.join(", ")}` : "Complex prompt detected",
    score ? `Score: ${score}` : "",
    "Opens redacted preview before sending anything.",
  ].filter(Boolean).join(" · ");

  const chip = document.createElement("div");
  chip.className = "escalation-hint-chip";
  chip.title = tooltip;
  const escalateBtn = document.createElement("button");
  escalateBtn.type = "button";
  escalateBtn.className = "hint-btn escalation-btn";
  escalateBtn.textContent = "Complex task · Escalate to Cloud (Preview)";
  escalateBtn.title = tooltip;
  escalateBtn.addEventListener("click", () => {
    hybridVision.openCloudPreview(prompt);
  });
  const dismissBtn = document.createElement("button");
  dismissBtn.type = "button";
  dismissBtn.className = "hint-btn escalation-dismiss";
  dismissBtn.textContent = "×";
  dismissBtn.setAttribute("aria-label", "Dismiss escalation suggestion");
  dismissBtn.title = "Dismiss";
  dismissBtn.addEventListener("click", () => chip.remove());
  chip.append(escalateBtn, dismissBtn);
  if (anchorWrap && anchorWrap.parentNode === feed) anchorWrap.insertAdjacentElement("afterend", chip);
  else feed.appendChild(chip);
  feed.scrollTop = feed.scrollHeight;
}

async function consumeSSE(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";
    for (const blk of blocks) {
      let ev = "message";
      let dataRaw = "";
      for (const line of blk.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
      }
      if (!dataRaw) continue;
      let data = {};
      try { data = JSON.parse(dataRaw); } catch (_e) { continue; }
      onEvent(ev, data);
    }
  }
}

function schedulePoll() {
  clearTimeout(pollTimer);
  const fast = inFlightCount > 0 || isListening || Boolean(activeConfirmId);
  pollTimer = setTimeout(async () => {
    await pollStatus();
    schedulePoll();
  }, fast ? 400 : 2000);
}

function joinSegmentText(prev, next) {
  const p = String(prev || "");
  const n = String(next || "");
  if (!p) return n.trimStart();
  if (!n) return p;
  if (/\s$/.test(p) || /^\s|^[,.;:!?\)\]]/.test(n)) return `${p}${n}`;
  return `${p} ${n}`;
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const s = await res.json();
    if (s.persona?.name) {
      brandName.textContent = s.persona.name;
      document.title = s.persona.name;
      if (stageLife) stageLife.setSpeakerName(s.persona.name);
    }
    if (modelChip) modelChip.textContent = s.model || "—";
    if (kbChip) kbChip.textContent = `KB ${s.kb_count ?? 0}`;
    const infoKbEl = document.getElementById("info-kb");
    if (infoKbEl) infoKbEl.textContent = `KB ${s.kb_count ?? 0}`;
    const rc = Number(s.reminder_count || 0);
    remBadge.textContent = String(rc);
    remBadge.classList.toggle("hidden", rc <= 0);
    if (voiceStatus) voiceStatus.textContent = s.voice?.ready ? "" : "no mic";
    if (s.voice) {
      voiceBargeInEnabled = Boolean(s.voice.barge_in_enabled);
      voiceBargeInMode = s.voice.barge_in_mode === "speaker_experimental" ? "speaker_experimental" : "headphone";
      voiceSpeakerAecExperimental = Boolean(s.voice.speaker_aec_experimental);
    }
    if (voiceEngine) voiceEngine.textContent = s.voice?.provider || "piper";
    if (stageInfo) stageInfo.textContent = s.voice?.rate || `${Number(s.voice?.length_scale || 1.0).toFixed(1)}x`;
    if (s.life) applyLifeSnapshot(s.life);
    if (s.entities) applyEntitiesHud(s.entities, s.active_speaker);
    if (!appliedServerUi && s.ui) {
      appliedServerUi = true;
      let saved = null;
      try { saved = localStorage.getItem("companion_theme"); } catch (_e) {}
      if (!saved && s.ui.theme) applyTheme(s.ui.theme);
      if (s.ui.stage_mode) {
        settingsCtrl.syncStageMode(s.ui.stage_mode);
        if (s.life) applyLifeSnapshot(s.life);
      }
    }
    if (s.features && typeof s.features.worlds_3d === "boolean") {
      settingsCtrl.setWorldsEnabled(s.features.worlds_3d);
    }
    setUIState(s.state);
    const pending = s.pending_confirmation || s.pending || null;
    if (pending) showConfirm(pending);
    else if (activeConfirmId) showConfirm(null);
  } catch (_e) {}
}

async function sendChat(message, opts = {}) {
  if (!message || inFlightCount > 0) return;
  closeActiveEditBox();
  clearBeatTimers();
  if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
  inFlightCount += 1;
  sendBtn.disabled = true;
  schedulePoll();
  addBubble("user", message);
  const assistant = addBubble("assistant", "");
  let fullText = "";
  let isReplay = false;
  let voicePending = false;
  let audioStarted = false;
  let revealed = false;
  let turnLang = activeLang();
  let turnVibe = "";
  let streamedText = "";
  const lang = "en";
  const reqBody = { message, think_mode: thinkMode, lang, language: lang };
  const studyMode = typeof opts.studyMode === "string" ? opts.studyMode : hybridVision.getStudyMode();
  reqBody.study_mode = studyMode || "off";
  if (opts.routeMode === "cloud" && opts.approvedPreview === true) {
    reqBody.route_mode = "cloud";
    reqBody.approved_preview = true;
  }
  const ctrl = new AbortController();
  activeStreamCtrl = ctrl;
  syncStopButton();
  try {
    const res = await fetch("/api/chat", {
      method: "POST", headers: headers(),
      signal: ctrl.signal,
      body: JSON.stringify(reqBody),
    });
    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      assistant.wrap.className = "bubble error";
      assistant.body.textContent = errData.error || `HTTP ${res.status}`;
      return;
    }
    await consumeSSE(res, (ev, data) => {
      if (ev === "state") setUIState(data.state);
      else if (ev === "camera") AriaPresence.setViewMode(data.mode, { locked: Boolean(data.locked ?? (data.mode === "closeup")) });
      else if (ev === "voice_pending") {
        voicePending = true;
        if (typeof AriaPresence.armAudioSync === "function" && data.voiced !== false) {
          AriaPresence.armAudioSync(900);
        }
        if (data.lang) turnLang = data.lang;
        if (data.vibe) turnVibe = data.vibe;
        if (!fullText) assistant.body.textContent = "Thinking...";
      } else if (ev === "expression") {
        clearBeatTimers();
        const isUrgentExpr = Boolean(data.explicit) || String(data.name || "").toLowerCase() === "thinking";
        if (typeof AriaPresence.queueOrApplyExpression === "function") {
          AriaPresence.queueOrApplyExpression(data.name, data.blend, { immediate: isUrgentExpr, reactMs: 3200 });
        } else {
          AriaPresence.setExpression(data.name, data.blend);
          if (!isUrgentExpr) AriaPresence.triggerReaction(3200);
        }
      } else if (ev === "expression_showcase") {
        scheduleExpressionShowcase(data.expressions || [], data.step_ms || 1400);
      } else if (ev === "expression_beats") {
        if (!voicePending) scheduleSilentBeats(data.beats || []);
      } else if (ev === "gesture") {
        if (data.gesture) {
          const isImmediate = data.explicit !== false;
          if (typeof AriaPresence.queueOrApplyGesture === "function") {
            AriaPresence.queueOrApplyGesture(data.gesture, { immediate: isImmediate });
          } else {
            if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
            AriaPresence.playGesture(data.gesture);
          }
        }
      } else if (ev === "mouth") AriaPresence.setAudioLevel(data.level);
      else if (ev === "audio_start") {
        clearBeatTimers();
        if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "audio_start" });
        const finalTxt = (typeof data.text === "string" && data.text) ? data.text : fullText;
        if (data.stream && finalTxt) streamedText = finalTxt;
        else if (finalTxt) fullText = finalTxt;
        if (stageLife && finalTxt) stageLife.showSubtitle(finalTxt, { persist: true });
        voicePending = false;
        audioStarted = true;
        setUIState("SPEAKING");
        if (data.expression) AriaPresence.setExpression(data.expression, undefined, { react: false });
        if (Array.isArray(data.visemes)) AriaPresence.setVisemes(data.visemes);
        if (!isReplay && !revealed && finalTxt) {
          revealed = true;
          if (settingsCtrl.isVoiceSyncEnabled()) revealSyncedText(assistant.body, finalTxt, data);
          else {
            renderFormattedText(assistant.body, finalTxt);
            feed.scrollTop = feed.scrollHeight;
          }
        }
      } else if (ev === "audio_segment") {
        if (data.expression) AriaPresence.setExpression(data.expression, undefined, { react: false });
        if (Array.isArray(data.visemes)) AriaPresence.pushVisemes(data.visemes);
        const segTxt = (typeof data.text === "string") ? data.text.trim() : "";
        if (segTxt && data.index !== 0) {
          streamedText = joinSegmentText(streamedText, segTxt);
          if (activeRevealCancel) activeRevealCancel();
          renderFormattedText(assistant.body, streamedText);
          feed.scrollTop = feed.scrollHeight;
          if (Array.isArray(data.expression_beats) && data.expression_beats.length) {
            scheduleSilentBeats(data.expression_beats);
          }
        }
      } else if (ev === "audio_end" || ev === "audio_error") {
        if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: ev });
        AriaPresence.setVisemes([]);
        AriaPresence.setAudioLevel(0);
        if (activeRevealCancel) activeRevealCancel();
        if (voicePending && fullText && !revealed) {
          voicePending = false;
          revealed = true;
          renderFormattedText(assistant.body, fullText);
          feed.scrollTop = feed.scrollHeight;
        }
        if (isReplay && ev === "audio_end") assistant.wrap.remove();
        else if (isReplay && ev === "audio_error") {
          assistant.wrap.className = "bubble error";
          assistant.body.textContent = data.message || "Could not play audio.";
        }
      } else if (ev === "barge_in") {
        if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
        handleBargeInEvent(data);
      }
      else if (ev === "kb") attachKbChips(assistant.wrap, data.hits || []);
      else if (ev === "thinking") {
        if (data.notice) assistant.body.textContent = data.notice;
        else if (!fullText) assistant.body.textContent = "Thinking...";
      } else if (ev === "world") {
        AriaPresence.setWorld(data);
        settingsCtrl.renderWorld(data);
        if (data.life) applyLifeSnapshot(data.life);
        if (data.entities) applyEntitiesHud(data.entities, data.active_speaker);
      } else if (ev === "token") {
        if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
        if (data.replay) {
          isReplay = true;
          assistant.body.textContent = "Speaking...";
          return;
        }
        fullText += data.text || "";
        if (voicePending && !audioStarted) {
          if (assistant.body.textContent !== "Thinking...") assistant.body.textContent = "Thinking...";
          return;
        }
        if (!revealed) {
          renderFormattedText(assistant.body, fullText);
          feed.scrollTop = feed.scrollHeight;
        }
      } else if (ev === "tool") {
        assistant.body.textContent = data.status === "running"
          ? `Running ${data.name || data.tool}...`
          : `${data.name || data.tool} (${data.status})\n${data.output || ""}`;
        feed.scrollTop = feed.scrollHeight;
      } else if (ev === "confirm") showConfirm(data);
      else if (ev === "memory_hint" && data.content) renderMemoryHint(data.category || "personal", data.content);
      else if (ev === "escalation_hint") renderEscalationHint(data, message, assistant.wrap);
      else if (ev === "error") {
        assistant.wrap.className = "bubble error";
        assistant.body.textContent = data.message || "Error.";
      } else if (ev === "done") {
        if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
        if (data.lang) turnLang = data.lang;
        if (data.vibe) turnVibe = data.vibe;
        if (data.cancelled) {
          if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
          AriaPresence.setVisemes([]);
          AriaPresence.setAudioLevel(0);
          if (activeRevealCancel) activeRevealCancel();
          const partial = fullText || data.reply || streamedText || "";
          if (partial) renderFormattedText(assistant.body, partial);
          else if (assistant.body.textContent === "Thinking..." || !assistant.body.textContent) assistant.body.textContent = "Stopped.";
        } else if (isReplay && assistant.wrap.isConnected) assistant.wrap.remove();
        else {
          if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "done" });
          const serverReply = (typeof data.reply === "string" && data.reply.trim()) ? data.reply.trim() : "";
          const finalReply = serverReply || fullText || streamedText || "";
          if (voicePending && finalReply && !revealed) {
            voicePending = false;
            revealed = true;
            renderFormattedText(assistant.body, finalReply);
            feed.scrollTop = feed.scrollHeight;
          } else if (finalReply && (serverReply && serverReply !== (fullText || streamedText).trim() || (streamedText && assistant.body.textContent !== finalReply))) {
            renderFormattedText(assistant.body, finalReply);
            feed.scrollTop = feed.scrollHeight;
          } else if (!fullText && !streamedText && assistant.body.textContent === "Thinking...") {
            renderFormattedText(assistant.body, data.reply || "(empty reply)");
          }
          if (finalReply && !assistant.wrap.classList.contains("error")) {
            if (stageLife) stageLife.showSubtitle(finalReply);
            attachBubbleFeedback(assistant, { userText: data.user_text || message, replyText: finalReply, lang: turnLang, vibe: turnVibe });
          }
        }
        if (activeConfirmId) showConfirm(null);
      }
    });
    if (hubOpen && openDrawerTab === "memory" && memSubTab === "saved") loadMemories();
    if (hubOpen && openDrawerTab === "reminders") loadReminders();
  } catch (err) {
    if (err?.name === "AbortError") {
      if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
      AriaPresence.setVisemes([]);
      AriaPresence.setAudioLevel(0);
      if (activeRevealCancel) activeRevealCancel();
      const partial = fullText || streamedText || "";
      if (partial) renderFormattedText(assistant.body, partial);
      else assistant.body.textContent = "Stopped.";
    } else {
      assistant.wrap.className = "bubble error";
      assistant.body.textContent = `Request failed: ${err.message}`;
    }
  } finally {
    if (activeStreamCtrl === ctrl) activeStreamCtrl = null;
    inFlightCount = Math.max(0, inFlightCount - 1);
    sendBtn.disabled = false;
    syncStopButton();
    pollStatus();
    schedulePoll();
  }
}

let activeRevealCancel = null;

function revealSyncedText(target, fullText, meta, onDone) {
  if (activeRevealCancel) activeRevealCancel();
  const text = String(fullText || "");
  if (!text) { target.textContent = ""; if (onDone) onDone(); return; }
  const cues = Array.isArray(meta?.cues) && meta.cues.length ? meta.cues : null;
  const beats = Array.isArray(meta?.expression_beats) && meta.expression_beats.length ? meta.expression_beats : null;
  const durMs = Number(meta?.duration_ms) || 0;
  const cps = Math.max(8, Number(meta?.chars_per_sec) || 15);
  const LEAD_MS = 40;
  const t0 = performance.now();
  let cancelled = false;
  let rafId = 0;
  let cueIdx = 0;
  let beatIdx = 0;
  let lastCharEnd = 0;
  const finishNow = () => {
    if (cancelled) return;
    cancelled = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    renderFormattedText(target, text);
    feed.scrollTop = feed.scrollHeight;
    if (activeRevealCancel === finishNow) activeRevealCancel = null;
    if (onDone) onDone();
  };
  activeRevealCancel = finishNow;
  target.textContent = "";
  const step = () => {
    if (cancelled) return;
    const elapsed = performance.now() - t0 + LEAD_MS;
    if (beats) {
      while (beatIdx < beats.length && Number(beats[beatIdx]?.time_ms || 0) <= elapsed) {
        const b = beats[beatIdx];
        if (b?.expression) AriaPresence.setExpression(b.expression, b.blend, { react: false });
        beatIdx += 1;
      }
    }
    let targetCharEnd = lastCharEnd;
    if (cues) {
      while (cueIdx < cues.length && Number(cues[cueIdx].start_ms) <= elapsed) {
        const end = Math.min(text.length, Math.max(0, Number(cues[cueIdx].char_end) || 0));
        if (end > targetCharEnd) targetCharEnd = end;
        cueIdx += 1;
      }
      if (targetCharEnd > lastCharEnd) {
        lastCharEnd = targetCharEnd;
        renderFormattedText(target, text.slice(0, lastCharEnd));
        feed.scrollTop = feed.scrollHeight;
      }
      if (lastCharEnd >= text.length || (cueIdx >= cues.length && durMs > 0 && elapsed >= durMs)) {
        finishNow();
        return;
      }
    } else {
      const totalMs = durMs > 0 ? durMs : Math.max(120, (text.length / cps) * 1000);
      const frac = Math.min(1, Math.max(0, elapsed / totalMs));
      const idx = Math.min(text.length, Math.ceil(frac * text.length));
      if (idx > lastCharEnd) {
        lastCharEnd = idx;
        renderFormattedText(target, text.slice(0, lastCharEnd));
        feed.scrollTop = feed.scrollHeight;
      }
      if (lastCharEnd >= text.length) {
        finishNow();
        return;
      }
    }
    rafId = requestAnimationFrame(step);
  };
  rafId = requestAnimationFrame(step);
}

async function stopVoiceStream() {
  closeActiveEditBox();
  clearBeatTimers();
  if (typeof AriaPresence.armAudioSync === "function") AriaPresence.armAudioSync(900);
  inFlightCount += 1;
  schedulePoll();
  let assistant = null;
  let fullText = "";
  let lastTranscript = "";
  const syncText = settingsCtrl.isVoiceSyncEnabled();
  let voicePending = syncText;
  let audioStarted = !syncText;
  let revealed = false;
  let streamedText = "";
  let syncTimer = null;
  const flushInstant = () => {
    clearTimeout(syncTimer);
    if (activeRevealCancel) activeRevealCancel();
    voicePending = false;
    if (!audioStarted) audioStarted = true;
    revealed = true;
    const best = fullText || streamedText;
    if (assistant && best) { renderFormattedText(assistant.body, best); feed.scrollTop = feed.scrollHeight; }
  };
  const startSynced = (meta) => {
    clearTimeout(syncTimer);
    if (revealed) return;
    const finalTxt = (typeof meta?.text === "string" && meta.text) ? meta.text : fullText;
    if (meta?.stream && finalTxt) streamedText = finalTxt;
    else if (finalTxt) fullText = finalTxt;
    voicePending = false;
    audioStarted = true;
    revealed = true;
    setUIState("SPEAKING");
    if (assistant && finalTxt) {
      if (syncText) revealSyncedText(assistant.body, finalTxt, meta);
      else { renderFormattedText(assistant.body, finalTxt); feed.scrollTop = feed.scrollHeight; }
    }
  };
  const ctrl = new AbortController();
  activeStreamCtrl = ctrl;
  syncStopButton();
  try {
    const lang = "en";
    const res = await fetch("/api/voice/stop", { method: "POST", headers: headers(), signal: ctrl.signal, body: JSON.stringify({ lang, language: lang }) });
    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      addBubble("error", errData.error || `HTTP ${res.status}`);
      return;
    }
    await consumeSSE(res, (ev, data) => {
      if (ev === "state") setUIState(data.state);
      else if (ev === "camera") AriaPresence.setViewMode(data.mode, { locked: Boolean(data.locked ?? (data.mode === "closeup")) });
      else if (ev === "expression") {
        clearBeatTimers();
        const isUrgentExpr = Boolean(data.explicit) || String(data.name || "").toLowerCase() === "thinking";
        if (typeof AriaPresence.queueOrApplyExpression === "function") {
          AriaPresence.queueOrApplyExpression(data.name, data.blend, { immediate: isUrgentExpr, reactMs: 3200 });
        } else {
          AriaPresence.setExpression(data.name, data.blend);
          if (!isUrgentExpr) AriaPresence.triggerReaction(3200);
        }
      }
      else if (ev === "expression_showcase") {
        scheduleExpressionShowcase(data.expressions || [], data.step_ms || 1400);
      }
      else if (ev === "gesture") {
        if (data.gesture) {
          const isImmediate = data.explicit !== false;
          if (typeof AriaPresence.queueOrApplyGesture === "function") {
            AriaPresence.queueOrApplyGesture(data.gesture, { immediate: isImmediate });
          } else {
            if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
            AriaPresence.playGesture(data.gesture);
          }
        }
      }
      else if (ev === "mouth") AriaPresence.setAudioLevel(data.level);
      else if (ev === "transcript") {
        lastTranscript = data.text || "";
        addBubble("user", lastTranscript);
        assistant = addBubble("assistant", "Thinking...");
      } else if (ev === "kb" && assistant) attachKbChips(assistant.wrap, data.hits || []);
      else if (ev === "memory_hint" && data.content) renderMemoryHint(data.category || "personal", data.content);
      else if (ev === "audio_start") {
        if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "audio_start" });
        if (data.expression) AriaPresence.setExpression(data.expression, undefined, { react: false });
        if (Array.isArray(data.visemes)) AriaPresence.setVisemes(data.visemes);
        startSynced(data);
      }
      else if (ev === "audio_segment") {
        if (data.expression) AriaPresence.setExpression(data.expression, undefined, { react: false });
        if (Array.isArray(data.visemes)) AriaPresence.pushVisemes(data.visemes);
        const segTxt = (typeof data.text === "string") ? data.text.trim() : "";
        if (segTxt && data.index !== 0 && assistant) {
          streamedText = joinSegmentText(streamedText, segTxt);
          if (activeRevealCancel) activeRevealCancel();
          renderFormattedText(assistant.body, streamedText);
          feed.scrollTop = feed.scrollHeight;
          if (Array.isArray(data.expression_beats) && data.expression_beats.length) {
            scheduleSilentBeats(data.expression_beats);
          }
        }
      }
      else if (ev === "audio_end") { if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "audio_end" }); AriaPresence.setVisemes([]); AriaPresence.setAudioLevel(0); flushInstant(); }
      else if (ev === "audio_error") { if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "audio_error" }); AriaPresence.setVisemes([]); AriaPresence.setAudioLevel(0); flushInstant(); }
      else if (ev === "barge_in") { if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync(); handleBargeInEvent(data); }
      else if (ev === "tool" && assistant) {
        assistant.body.textContent = data.status === "running"
          ? `Running ${data.name || data.tool}...`
          : `${data.name || data.tool} (${data.status})\n${data.output || ""}`;
      } else if (ev === "world") {
        AriaPresence.setWorld(data);
        settingsCtrl.renderWorld(data);
        if (data.life) applyLifeSnapshot(data.life);
        if (data.entities) applyEntitiesHud(data.entities, data.active_speaker);
      } else if (ev === "token") {
        if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
        if (!assistant) assistant = addBubble("assistant", "");
        fullText += data.text || "";
        if (!voicePending && audioStarted && !revealed) {
          renderFormattedText(assistant.body, fullText);
          feed.scrollTop = feed.scrollHeight;
        } else if (voicePending && !audioStarted && !syncTimer) {
          syncTimer = setTimeout(flushInstant, 10000);
        }
      } else if (ev === "error") {
        flushInstant();
        const target = assistant || addBubble("error", "");
        target.wrap.className = "bubble error";
        target.body.textContent = data.message || "Voice error.";
      } else if (ev === "done") {
        if (typeof AriaPresence.cancelThinkingTimer === "function") AriaPresence.cancelThinkingTimer();
        AriaPresence.setAudioLevel(0);
        if (data.cancelled) {
          if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
          AriaPresence.setVisemes([]);
          if (activeRevealCancel) activeRevealCancel();
          const partial = fullText || data.reply || streamedText || "";
          if (assistant) renderFormattedText(assistant.body, partial || "Stopped.");
        } else {
          if (typeof AriaPresence.flushAudioSync === "function") AriaPresence.flushAudioSync({ reason: "done" });
          const serverVReply = (typeof data.reply === "string" && data.reply.trim()) ? data.reply.trim() : "";
          if (!revealed && fullText) flushInstant();
          if (assistant && serverVReply && serverVReply !== fullText.trim() && assistant.body.textContent !== serverVReply) {
            renderFormattedText(assistant.body, serverVReply);
            feed.scrollTop = feed.scrollHeight;
          } else if (assistant && !fullText && assistant.body.textContent === "Thinking...") {
            renderFormattedText(assistant.body, data.reply || "(empty reply)");
          }
          const finalVReply = serverVReply || fullText || "";
          if (assistant && finalVReply && (data.transcript || lastTranscript) && !assistant.wrap.classList.contains("error")) {
            if (stageLife) stageLife.showSubtitle(finalVReply);
            attachBubbleFeedback(assistant, {
              userText: data.transcript || lastTranscript,
              replyText: finalVReply,
              lang: data.lang || activeLang(),
              vibe: data.vibe || "",
            });
          }
        }
        if (hubOpen && openDrawerTab === "memory" && memSubTab === "saved") loadMemories();
      }
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      if (typeof AriaPresence.cancelAudioSync === "function") AriaPresence.cancelAudioSync();
      AriaPresence.setVisemes([]);
      AriaPresence.setAudioLevel(0);
      if (activeRevealCancel) activeRevealCancel();
      if (assistant && !(fullText || streamedText)) assistant.body.textContent = "Stopped.";
    } else {
      flushInstant();
      addBubble("error", `Voice stop error: ${err.message}`);
    }
  } finally {
    if (activeStreamCtrl === ctrl) activeStreamCtrl = null;
    clearTimeout(syncTimer);
    inFlightCount = Math.max(0, inFlightCount - 1);
    syncStopButton();
    pollStatus();
    schedulePoll();
  }
}

// Event bindings
confirmOnce?.addEventListener("click", () => resolveConfirm("once"));
confirmSession?.addEventListener("click", () => resolveConfirm("session"));
confirmAlways?.addEventListener("click", () => resolveConfirm("always"));
confirmDeny?.addEventListener("click", () => resolveConfirm("deny"));
statePill?.addEventListener("click", () => { if (activeConfirmId) focusConfirmOverlay(); });
statePill?.addEventListener("keydown", (ev) => {
  if (activeConfirmId && (ev.key === "Enter" || ev.key === " ")) {
    ev.preventDefault();
    focusConfirmOverlay();
  }
});
btnStopTurn?.addEventListener("click", () => stopActiveTurn());
cleanViewBtn.addEventListener("click", () => setCleanView(true));
restoreUiBtn.addEventListener("click", () => setCleanView(false));
hubClose?.addEventListener("click", closeDrawer);
hubOpenBtn?.addEventListener("click", toggleHubModal);
hubModalBackdrop?.addEventListener("click", (ev) => { if (ev.target === hubModalBackdrop) closeDrawer(); });
healthPill?.addEventListener("click", () => toggleMonitorCard());
monitorClose?.addEventListener("click", () => toggleMonitorCard(false));
document.querySelectorAll("[data-drawer-tab]").forEach((b) => b.addEventListener("click", () => switchDrawerTab(b.dataset.drawerTab)));
document.querySelectorAll("[data-mem-sub]").forEach((b) => b.addEventListener("click", () => switchMemorySubTab(b.dataset.memSub, true)));
document.addEventListener("keydown", (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    toggleHubModal();
    return;
  }
  if (ev.key === "Escape") {
    if (isConfirmVisible()) {
      ev.preventDefault();
      resolveConfirm("deny");
      return;
    }
    const entOpen = !document.getElementById("entities-modal-backdrop")?.classList.contains("hidden");
    const appsOpen = !document.getElementById("apps-modal-backdrop")?.classList.contains("hidden");
    const pinOpen = !document.getElementById("pin-hint")?.classList.contains("hidden");
    if (entOpen || appsOpen || pinOpen) return;
    if (hubOpen) {
      ev.preventDefault();
      closeDrawer();
      return;
    }
    if (hybridVision.handleEscape()) {
      ev.preventDefault();
      return;
    }
    if (isTurnActive()) {
      ev.preventDefault();
      stopActiveTurn();
    }
  }
});
const hybridVision = createHybridVision({ input, headers, addBubble, renderFormattedText, sendChat, setUIState });
hybridVision.bind();

// Milestone 18B: Resizable chat dock (--chat-width persisted in localStorage) + expand toggle.
(function bindChatResize() {
  const panel = document.getElementById("chat-panel");
  const handle = document.getElementById("chat-resize-handle");
  const expandBtn = document.getElementById("btn-chat-expand");
  if (!panel) return;
  const KEY = "companion.chatWidth";
  const MIN_W = 300;
  const maxWidth = () => Math.min(760, Math.round(window.innerWidth * 0.62));
  const clampW = (px) => Math.max(MIN_W, Math.min(maxWidth(), Math.round(px)));
  let curW = 352;
  let compactW = 352;
  let expanded = false;
  const syncBtn = () => {
    if (!expandBtn) return;
    expandBtn.textContent = expanded ? "⤡" : "⤢";
    expandBtn.title = expanded ? "Restore chat width" : "Expand chat panel";
    expandBtn.setAttribute("aria-pressed", String(expanded));
  };
  const applyW = (px, save = false) => {
    curW = clampW(px);
    const val = `${curW}px`;
    document.documentElement.style.setProperty("--chat-width", val);
    document.documentElement.style.setProperty("--chat-w", val);
    expanded = curW >= Math.min(640, maxWidth() - 12);
    syncBtn();
    if (save) { try { localStorage.setItem(KEY, String(curW)); } catch (_e) {} }
  };
  try {
    const saved = Number(localStorage.getItem(KEY));
    if (Number.isFinite(saved) && saved >= MIN_W) { compactW = saved; applyW(saved, false); }
  } catch (_e) {}
  window.addEventListener("resize", () => { if (document.documentElement.style.getPropertyValue("--chat-width")) applyW(curW, false); });
  handle?.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    handle.setPointerCapture(ev.pointerId);
    panel.classList.add("resizing");
    const onMove = (e) => applyW(window.innerWidth - 16 - e.clientX, false);
    const onUp = (e) => {
      panel.classList.remove("resizing");
      handle.releasePointerCapture?.(e.pointerId);
      handle.removeEventListener("pointermove", onMove);
      handle.removeEventListener("pointerup", onUp);
      handle.removeEventListener("pointercancel", onUp);
      if (!expanded) compactW = curW;
      applyW(curW, true);
    };
    handle.addEventListener("pointermove", onMove);
    handle.addEventListener("pointerup", onUp);
    handle.addEventListener("pointercancel", onUp);
  });
  expandBtn?.addEventListener("click", () => {
    if (!expanded) { compactW = curW; applyW(maxWidth(), true); }
    else applyW(Math.min(compactW, 420) || 352, true);
  });
})();

settingsCtrl.bind();
document.querySelectorAll("[data-think]").forEach((x) => x.classList.toggle("active", x.dataset.think === thinkMode));
document.querySelectorAll("[data-think]").forEach((b) => b.addEventListener("click", () => {
  thinkMode = b.dataset.think;
  try { localStorage.setItem("companion_think_mode", thinkMode); } catch (_e) {}
  document.querySelectorAll("[data-think]").forEach((x) => x.classList.toggle("active", x === b));
}));

memRefresh.addEventListener("click", loadMemories);
remRefresh.addEventListener("click", loadReminders);
memAddToggle.addEventListener("click", () => {
  const hidden = memAddForm.classList.toggle("hidden");
  memAddToggle.setAttribute("aria-expanded", String(!hidden));
  if (!hidden) memAddInput.focus();
});
memAddForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = memAddInput.value.trim();
  if (!content) return;
  const out = await runConfirmedAction("/api/memories", "POST", { category: memAddCat.value, content });
  if (out.ok) { memAddInput.value = ""; memAddForm.classList.add("hidden"); memAddToggle.setAttribute("aria-expanded", "false"); loadMemories(); }
});
reflectBtn.addEventListener("click", async () => {
  reflectBtn.disabled = true;
  reflectStatus.classList.remove("hidden");
  reflectStatus.textContent = "Reflecting on current session...";
  try {
    const res = await fetch("/api/learn/reflect", { method: "POST", headers: headers(), body: JSON.stringify({}) });
    const data = await res.json();
    reflectStatus.textContent = data.status === "ok"
      ? `Saved ${(data.lessons_saved || []).length} lesson(s).`
      : `Skipped (${data.reason || "error"}).`;
    await loadLearning();
  } catch (err) {
    reflectStatus.textContent = `Reflection failed: ${err.message}`;
  } finally {
    reflectBtn.disabled = false;
  }
});
newChatBtn.addEventListener("click", async () => {
  if (inFlightCount > 0) return;
  try {
    const res = await fetch("/api/session/new", { method: "POST", headers: headers(), body: JSON.stringify({}) });
    if (res.ok) {
      showWelcome();
      AriaPresence.triggerGreeting();
      setTimeout(() => { if (hubOpen && openDrawerTab === "memory" && memSubTab === "learned") loadLearning(); }, 1800);
    }
  } catch (_e) {}
});
reindexBtn.addEventListener("click", async () => {
  reindexBtn.disabled = true;
  const msg = addBubble("assistant", "Waiting for approval to re-index project knowledge...");
  const out = await runConfirmedAction("/api/index", "POST", {});
  msg.body.textContent = out.ok ? String(out.data.result || "Indexed.") : `Cancelled (${out.data.status || "denied"}): ${out.data.error || "Not approved."}`;
  reindexBtn.disabled = false;
});
roomStage.addEventListener("dblclick", () => AriaPresence.toggleViewMode());
pttBtn.addEventListener("click", async () => {
  closeActiveEditBox();
  clearBeatTimers();
  if (activeRevealCancel) activeRevealCancel();
  if (!isListening) {
    try {
      if (currentState === "SPEAKING") {
        AriaPresence.setAudioLevel(0);
        await fetch("/api/voice/interrupt", { method: "POST", headers: headers(), body: JSON.stringify({}) }).catch(() => {});
      }
      const lang = activeLang();
      const res = await fetch("/api/voice/start", { method: "POST", headers: headers(), body: JSON.stringify({ lang, language: lang }) });
      const data = await res.json();
      if (!res.ok) { addBubble("error", data.error || "Could not start recording."); return; }
      isListening = true;
      pttBtn.classList.add("listening");
      pttBtn.setAttribute("aria-pressed", "true");
      if (stageLife) stageLife.syncMicState(true);
      setUIState("LISTENING");
      schedulePoll();
    } catch (err) {
      addBubble("error", `Voice start error: ${err.message}`);
    }
  } else {
    isListening = false;
    pttBtn.classList.remove("listening");
    pttBtn.setAttribute("aria-pressed", "false");
    if (stageLife) stageLife.syncMicState(false);
    setUIState("THINKING");
    await stopVoiceStream();
  }
});

form.addEventListener("submit", (e) => {
  e.preventDefault();
  closeActiveEditBox();
  clearBeatTimers();
  if (activeRevealCancel) activeRevealCancel();
  const msg = input.value.trim();
  if (!msg) return;
  input.value = "";
  input.style.height = "auto";
  const mode = hybridVision.getRouteMode();
  if (mode === "cloud") hybridVision.openCloudPreview(msg);
  else if (mode === "handoff") hybridVision.buildHandoffPack(msg);
  else sendChat(msg);
});
let typingTimer = null;
const _signalTyping = (on) => {
  clearTimeout(typingTimer);
  AriaPresence.setUserTyping(Boolean(on));
  if (on) typingTimer = setTimeout(() => AriaPresence.setUserTyping(false), 1800);
};
input.addEventListener("focus", () => _signalTyping(true));
input.addEventListener("blur", () => _signalTyping(false));
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); _signalTyping(false); form.requestSubmit(); } });
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = `${Math.min(120, input.scrollHeight)}px`; _signalTyping(Boolean(input.value.trim())); });

const stageLife = initStageLife({
  shell: appShell,
  stageBtn: stageModeBtn,
  pttBtn,
  presence: AriaPresence,
  onSendChat: (msg) => sendChat(msg),
  isStageBlocked: () => Boolean(
    document.querySelector(".room-stage.pin-mode")
    || appShell.classList.contains("clean-view")
  ),
});

let savedTheme = "midnight";
try { savedTheme = localStorage.getItem("companion_theme") || "midnight"; } catch (_e) {}
applyTheme(savedTheme);
settingsCtrl.loadGlassSettings();
loadScenes();
settingsCtrl.loadWorld();
loadLife();
setInterval(loadLife, 60000);
loadHistory();
pollStatus().then(schedulePoll);
