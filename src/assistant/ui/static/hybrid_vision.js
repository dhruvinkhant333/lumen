/** Milestone 18B: Minimal Screen Vision (2.5s delay), Mode popover (Local/Cloud/Handoff), Preview-Before-Send, Handoff Pack. */

const DEFAULT_VISION_PROMPT = "Describe what is on my screen and help me with it.";
const DEFAULT_DELAY_MS = 2500;
const MODE_LABELS = { local: "Local", cloud: "Cloud", handoff: "Handoff" };
const STUDY_LABELS = { off: "", explore: "Explore", quiz: "Quiz", debug: "Debug" };

export function createHybridVision({ input, headers, addBubble, renderFormattedText, sendChat, setUIState } = {}) {
  const $ = (id) => document.getElementById(id);
  const routeBtns = Array.from(document.querySelectorAll("[data-route-mode]"));
  const studyBtns = Array.from(document.querySelectorAll("[data-study-mode]"));
  const toolsWrap = $("chat-tools-wrap"), toolsBtn = $("btn-chat-tools"), popover = $("chat-tools-popover");
  const screenBtn = $("btn-screen-vision"), packBtn = $("btn-handoff-pack"), statusEl = $("vision-status");
  const backdrop = $("hybrid-preview-backdrop"), modalTitle = $("hybrid-preview-title"), modalClose = $("hybrid-preview-close");
  const destEl = $("hybrid-preview-dest"), noteEl = $("hybrid-preview-note"), redactionsEl = $("hybrid-preview-redactions");
  const tokensEl = $("hybrid-preview-tokens"), bytesEl = $("hybrid-preview-bytes"), payloadEl = $("hybrid-preview-payload");
  const approveBtn = $("hybrid-preview-approve"), copyBtn = $("hybrid-preview-copy"), cancelBtn = $("hybrid-preview-cancel");

  let routeMode = "local", studyMode = "off", pendingCloudMsg = "", modalMode = "cloud";
  let visionBusy = false, packBusy = false, lastPackContent = "", countdownTimers = [];
  const getRouteMode = () => routeMode, getStudyMode = () => studyMode;
  const isPopoverOpen = () => Boolean(popover && !popover.classList.contains("hidden"));
  const isModalOpen = () => Boolean(backdrop && !backdrop.classList.contains("hidden"));
  const closePopover = () => { popover?.classList.add("hidden"); toolsBtn?.setAttribute("aria-expanded", "false"); };
  const togglePopover = () => { if (popover) toolsBtn?.setAttribute("aria-expanded", String(popover.classList.toggle("hidden") === false)); };
  function updateToolsLabel() {
    if (!toolsBtn) return;
    const m = MODE_LABELS[routeMode], s = STUDY_LABELS[studyMode];
    toolsBtn.textContent = s ? `${m} · ${s} ▾` : `Mode: ${m} ▾`;
    toolsBtn.classList.toggle("study-active", Boolean(s));
  }
  function setRouteMode(mode) {
    routeMode = (mode === "cloud" || mode === "handoff") ? mode : "local";
    for (const btn of routeBtns) {
      const active = btn.dataset.routeMode === routeMode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
      btn.setAttribute("aria-checked", String(active));
    }
    updateToolsLabel();
  }
  function setStudyMode(mode) {
    studyMode = (mode === "explore" || mode === "quiz" || mode === "debug") ? mode : "off";
    for (const btn of studyBtns) {
      const active = btn.dataset.studyMode === studyMode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    updateToolsLabel();
  }

  function setStatus(text) {
    if (!statusEl) return;
    statusEl.textContent = text || "";
    statusEl.classList.toggle("hidden", !text);
  }

  function clearCountdowns() {
    for (const tid of countdownTimers) clearTimeout(tid);
    countdownTimers = [];
  }

  function closeModal() {
    backdrop?.classList.add("hidden");
    pendingCloudMsg = "";
    if (payloadEl) payloadEl.textContent = "";
    if (noteEl) { noteEl.textContent = ""; noteEl.classList.add("hidden"); }
  }

  function handleEscape() {
    if (isPopoverOpen()) { closePopover(); return true; }
    if (isModalOpen()) { closeModal(); return true; }
    return false;
  }

  function openCloudModal(data, message) {
    modalMode = "cloud";
    pendingCloudMsg = message;
    const configured = Boolean(data.cloud_configured);
    if (modalTitle) modalTitle.textContent = "Preview Before Send (Cloud)";
    if (destEl) destEl.textContent = configured ? `Destination: ${data.destination}` : "Destination: Not configured";
    if (noteEl) {
      const msg = configured ? "" : (data.cloud_note || "No cloud endpoint/API key configured. Set COMPANION_CLOUD_URL, COMPANION_CLOUD_API_KEY, and COMPANION_CLOUD_MODEL.");
      noteEl.textContent = msg;
      noteEl.classList.toggle("hidden", !msg);
    }
    if (redactionsEl) redactionsEl.textContent = `Redacted: ${data.redaction_count ?? 0}`;
    if (tokensEl) { tokensEl.textContent = `~${data.approx_tokens ?? 0} tok`; tokensEl.classList.remove("hidden"); }
    if (bytesEl) bytesEl.textContent = `${data.bytes ?? 0} B`;
    if (payloadEl) payloadEl.textContent = String(data.redacted_payload || "");
    if (approveBtn) { approveBtn.classList.remove("hidden"); approveBtn.disabled = !configured; }
    copyBtn?.classList.add("hidden");
    backdrop?.classList.remove("hidden");
    (configured ? approveBtn : cancelBtn)?.focus();
  }

  function openHandoffModal(data) {
    modalMode = "handoff";
    pendingCloudMsg = "";
    lastPackContent = String(data.content || data.preview || "");
    if (modalTitle) modalTitle.textContent = "Antigravity Context Pack";
    if (destEl) destEl.textContent = `Saved: ${data.path || "data/context_pack.md"}`;
    if (noteEl) {
      noteEl.textContent = "Redacted and saved locally. Copy below or point Antigravity to data/context_pack.md.";
      noteEl.classList.remove("hidden");
    }
    if (redactionsEl) redactionsEl.textContent = `Redacted: ${data.redaction_count ?? 0}`;
    tokensEl?.classList.add("hidden");
    if (bytesEl) bytesEl.textContent = `${data.bytes ?? 0} B`;
    if (payloadEl) payloadEl.textContent = lastPackContent;
    approveBtn?.classList.add("hidden");
    if (copyBtn) { copyBtn.classList.remove("hidden"); copyBtn.textContent = "Copy Pack"; }
    backdrop?.classList.remove("hidden");
    copyBtn?.focus();
  }

  async function postJson(url, body) {
    const res = await fetch(url, { method: "POST", headers: headers(), body: JSON.stringify(body) });
    const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
    return { res, data };
  }

  async function openCloudPreview(message) {
    const clean = String(message || "").trim();
    if (!clean) return;
    setStatus("Preparing preview...");
    try {
      const { res, data } = await postJson("/api/hybrid/preview", { message: clean, mode: "cloud" });
      if (!res.ok || !data.ok) { addBubble("error", data.error || `Preview failed (HTTP ${res.status})`); return; }
      openCloudModal(data, clean);
    } catch (err) {
      addBubble("error", `Preview failed: ${err.message}`);
    } finally {
      setStatus("");
    }
  }

  async function buildHandoffPack(queryText) {
    closePopover();
    if (packBusy) return;
    const query = (queryText !== undefined ? queryText : (input?.value || "")).trim() || "General handoff";
    packBusy = true;
    if (packBtn) packBtn.disabled = true;
    setStatus("Building pack...");
    try {
      const { res, data } = await postJson("/api/handoff/pack", { query });
      if (!res.ok || !data.ok) { addBubble("error", data.error || `Handoff pack failed (HTTP ${res.status})`); return; }
      openHandoffModal(data);
    } catch (err) {
      addBubble("error", `Handoff pack failed: ${err.message}`);
    } finally {
      packBusy = false;
      if (packBtn) packBtn.disabled = false;
      setStatus("");
    }
  }

  async function runScreenVision(ev) {
    closePopover();
    if (visionBusy) return;
    const delayMs = ev && ev.shiftKey ? 0 : DEFAULT_DELAY_MS;
    const typed = (input?.value || "").trim();
    const prompt = typed || DEFAULT_VISION_PROMPT;
    if (typed && input) { input.value = ""; input.style.height = "auto"; }
    visionBusy = true;
    if (screenBtn) screenBtn.disabled = true;
    if (setUIState) setUIState("EXECUTING");
    addBubble("user", `[Screen] ${prompt}`);
    const startLabel = delayMs > 0 ? "Switching... 2s" : "Reading screen...";
    const assistant = addBubble("assistant", startLabel);
    setStatus(startLabel);
    if (delayMs > 0) {
      countdownTimers.push(setTimeout(() => { setStatus("Switching... 1s"); assistant.body.textContent = "Switching... 1s"; }, 1000));
      countdownTimers.push(setTimeout(() => { setStatus("Reading screen..."); assistant.body.textContent = "Reading screen..."; }, 2000));
    }
    try {
      const { res, data } = await postJson("/api/vision/ask", { prompt, delay_ms: delayMs });
      clearCountdowns();
      if (!res.ok || !data.ok) {
        assistant.wrap.className = "bubble error";
        assistant.body.textContent = data.error || `Screen vision failed (HTTP ${res.status})`;
        return;
      }
      const reply = String(data.reply || "").trim() || "(empty vision reply)";
      if (renderFormattedText) renderFormattedText(assistant.body, reply);
      else assistant.body.textContent = reply;
    } catch (err) {
      clearCountdowns();
      assistant.wrap.className = "bubble error";
      assistant.body.textContent = `Screen vision failed: ${err.message}`;
    } finally {
      clearCountdowns();
      visionBusy = false;
      if (screenBtn) screenBtn.disabled = false;
      setStatus("");
      if (setUIState) setUIState("IDLE");
    }
  }

  async function copyPack() {
    if (!lastPackContent || !copyBtn) return;
    try {
      if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(lastPackContent);
      copyBtn.textContent = "Copied";
    } catch (_e) {
      copyBtn.textContent = "Copy failed";
    }
    setTimeout(() => { if (copyBtn) copyBtn.textContent = "Copy Pack"; }, 1200);
  }

  function bind() {
    toolsBtn?.addEventListener("click", (ev) => { ev.stopPropagation(); togglePopover(); });
    for (const btn of routeBtns) btn.addEventListener("click", () => { setRouteMode(btn.dataset.routeMode); closePopover(); });
    for (const btn of studyBtns) btn.addEventListener("click", () => { setStudyMode(btn.dataset.studyMode); closePopover(); });
    document.addEventListener("click", (ev) => { if (isPopoverOpen() && toolsWrap && !toolsWrap.contains(ev.target)) closePopover(); });
    screenBtn?.addEventListener("click", (ev) => runScreenVision(ev));
    packBtn?.addEventListener("click", () => buildHandoffPack());
    modalClose?.addEventListener("click", closeModal);
    cancelBtn?.addEventListener("click", closeModal);
    backdrop?.addEventListener("click", (ev) => { if (ev.target === backdrop) closeModal(); });
    copyBtn?.addEventListener("click", () => copyPack());
    approveBtn?.addEventListener("click", () => {
      if (modalMode !== "cloud" || approveBtn.disabled || !pendingCloudMsg) return;
      const msg = pendingCloudMsg;
      closeModal();
      sendChat(msg, { routeMode: "cloud", approvedPreview: true });
    });
    setRouteMode("local");
    setStudyMode("off");
  }

  return { bind, getRouteMode, setRouteMode, getStudyMode, setStudyMode, openCloudPreview, buildHandoffPack, runScreenVision, isModalOpen, closeModal, handleEscape };
}
