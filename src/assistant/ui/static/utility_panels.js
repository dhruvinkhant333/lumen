/** Daily utility dashboard panels: Health pill, Monitor rings, Knowledge, Audit, Memory filter. */
import { createTelemetryMonitor } from "/static/telemetry_rings.js";
import { createJobPoller, loadPermissionGrants } from "/static/hub_extras.js";
import { createCuratorPanel } from "/static/curator_panel.js";

const csrfToken = () => document.querySelector('meta[name="companion-token"]')?.getAttribute("content") || "";
const authHeaders = () => ({ "Content-Type": "application/json", "X-Companion-Token": csrfToken() });
const fmtGb = (mib) => (Number.isFinite(mib) ? (mib / 1024).toFixed(1) : "?");
const clip = (text, max = 96) => {
  const flat = String(text || "").replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 3)}...` : flat;
};
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};
function shortLocalTime(iso) {
  if (!iso) return "--:--";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? (String(iso).slice(11, 16) || "--:--") : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}
async function copyText(text, btn) {
  try {
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
  } catch (_e) { return; }
  const prev = btn.textContent;
  btn.textContent = "Copied";
  setTimeout(() => { btn.textContent = prev; }, 1100);
}

export function createUtilityPanels({ runConfirmedAction, onMemoriesChanged } = {}) {
  const $ = (id) => document.getElementById(id);
  const healthPill = $("health-pill"), monitor = createTelemetryMonitor($("monitor-body") || $("monitor-card"), { onUnloadModel: unloadActiveModel });
  const kbMeta = $("kb-meta"), kbPdfBadge = $("kb-pdf-badge"), kbSemanticBadge = $("kb-semantic-badge");
  const kbReindexBtn = $("kb-reindex-btn"), kbRefreshBtn = $("kb-refresh"), kbRootsList = $("kb-roots-list");
  const kbAddForm = $("kb-add-form"), kbAddInput = $("kb-add-input"), kbAddError = $("kb-add-error");
  const kbSearchInput = $("kb-search-input"), kbSearchStatus = $("kb-search-status"), kbSearchList = $("kb-search-list");
  const auditRefreshBtn = $("audit-refresh"), auditList = $("audit-list"), grantsBanner = $("perm-grants-banner");
  const memSearchInput = $("mem-search-input"), memFilterCat = $("mem-filter-cat"), memoryList = $("memory-list");
  let healthTimer = null, searchTimer = null;
  const curator = createCuratorPanel({ authHeaders, onMemoriesChanged });
  const reindexJob = createJobPoller({ btn: kbReindexBtn, metaEl: kbMeta, showError: showKbError, authHeaders, onFinished: async () => { await loadKbRoots(); if (kbSearchInput?.value.trim()) await runKbSearch(); } });

  async function unloadActiveModel() {
    try {
      await fetch("/api/model/unload", { method: "POST", headers: authHeaders(), body: JSON.stringify({}) });
    } catch (_e) {}
    await refreshHealth();
  }

  async function refreshHealth() {
    if (!healthPill) return;
    try {
      const res = await fetch("/api/system/health", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      monitor.update(h);
      const gpu = h.gpu || {}, ram = h.ram || {}, disk = h.disk || {};
      const ramTip = Number.isFinite(ram.used_mb) && Number.isFinite(ram.total_mb) ? `RAM ${fmtGb(ram.used_mb)}/${fmtGb(ram.total_mb)}G` : `RAM ${ram.summary || "n/a"}`;
      const diskTip = disk.avail ? `Disk ${disk.avail} free` : `Disk ${disk.summary || "n/a"}`;
      healthPill.classList.remove("throttled", "idle", "offline");
      if (gpu.available && gpu.throttled) {
        healthPill.classList.add("throttled");
        healthPill.textContent = `${gpu.pstate || "P5"} Throttled!`;
        healthPill.title = `${gpu.warning || "GPU clock throttled."} | ${ramTip} | ${diskTip}`;
      } else if (gpu.available && (gpu.state_label === "idle" || gpu.pstate === "P8")) {
        const temp = Number.isFinite(gpu.temp_c) ? ` · ${gpu.temp_c}°C` : "";
        healthPill.classList.add("idle");
        healthPill.textContent = `P8 Idle${temp}`;
        healthPill.title = `VRAM ${fmtGb(gpu.vram_used_mib)}/${fmtGb(gpu.vram_total_mib)}G · ${gpu.mem_clk_mhz ?? "?"}MHz | ${ramTip} | ${diskTip}`;
      } else if (gpu.available) {
        const temp = Number.isFinite(gpu.temp_c) ? ` · ${gpu.temp_c}°C` : "";
        healthPill.textContent = `VRAM ${fmtGb(gpu.vram_used_mib)}/${fmtGb(gpu.vram_total_mib)}G${temp}`;
        healthPill.title = `${gpu.pstate || "GPU"} ${gpu.mem_clk_mhz ?? "?"}MHz | ${ramTip} | ${diskTip}`;
      } else {
        const ramTxt = Number.isFinite(ram.used_mb) && Number.isFinite(ram.total_mb) ? `RAM ${fmtGb(ram.used_mb)}/${fmtGb(ram.total_mb)}G` : "RAM n/a";
        healthPill.textContent = disk.avail ? `${ramTxt} · ${disk.avail}` : ramTxt;
        healthPill.title = `No GPU detected | ${ramTip} | ${diskTip}`;
      }
    } catch (_e) {
      monitor.setOffline();
      healthPill.classList.remove("throttled", "idle");
      healthPill.classList.add("offline");
      healthPill.textContent = "Health n/a";
      healthPill.title = "System health endpoint unavailable";
    }
  }

  function showKbError(msg) {
    if (!kbAddError) return;
    kbAddError.textContent = msg || "";
    kbAddError.classList.toggle("hidden", !msg);
  }

  async function mutateKbRoot(action, path) {
    showKbError("");
    try {
      const res = await fetch("/api/kb/roots", { method: "POST", headers: authHeaders(), body: JSON.stringify({ action, path }) });
      const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
      if (!res.ok || !data.ok) { showKbError(data.error || `Request failed (HTTP ${res.status})`); return false; }
      renderKbRoots(data);
      return true;
    } catch (err) {
      showKbError(err.message || "Network error");
      return false;
    }
  }

  function renderKbRoots(data) {
    if (!kbRootsList) return;
    if (kbPdfBadge) {
      const ok = Boolean(data.pdf_supported);
      kbPdfBadge.textContent = ok ? "PDF: Ready" : "PDF: Off";
      kbPdfBadge.classList.toggle("pdf-ok", ok);
    }
    if (kbSemanticBadge) {
      const sem = data.semantic || {};
      const on = Boolean(sem.enabled && sem.available);
      kbSemanticBadge.textContent = on ? `Semantic: On (${sem.vector_count ?? 0} vecs)` : "Semantic: FTS5 only";
      kbSemanticBadge.title = sem.model ? `${sem.model}${sem.reason ? ` — ${sem.reason}` : ""}` : (sem.reason || "");
      kbSemanticBadge.classList.toggle("pdf-ok", on);
    }
    if (kbMeta) kbMeta.textContent = `${data.total_entries ?? 0} entries`;
    kbRootsList.textContent = "";
    const roots = data.roots || [];
    if (!roots.length) { kbRootsList.appendChild(el("div", "empty-note", "No approved knowledge roots.")); return; }
    for (const r of roots) {
      const card = el("div", "item-card kb-root-card");
      const top = el("div", "item-row");
      const info = el("div", "kb-root-info");
      const titleRow = el("div", "kb-root-title");
      titleRow.appendChild(el("span", "kb-root-label", r.label || r.path));
      if (r.is_workspace) titleRow.appendChild(el("span", "tag-chip", "workspace"));
      if (r.exists === false) titleRow.appendChild(el("span", "tag-chip audit-err", "missing"));
      info.append(titleRow, el("div", "kb-root-path mono", r.path));
      const meta = el("div", "item-meta");
      meta.appendChild(el("span", "tag-chip mono", `${r.file_count ?? 0} files`));
      info.appendChild(meta);
      top.appendChild(info);
      if (!r.is_workspace) {
        const rem = el("button", "hud-btn kb-remove-btn", "Remove");
        rem.type = "button";
        rem.addEventListener("click", () => mutateKbRoot("remove", r.path));
        top.appendChild(rem);
      }
      card.appendChild(top);
      kbRootsList.appendChild(card);
    }
  }

  async function loadKbRoots() {
    if (!kbRootsList) return;
    try {
      const res = await fetch("/api/kb/roots", { cache: "no-store" });
      if (res.ok) renderKbRoots(await res.json());
    } catch (_e) {}
  }

  async function runKbSearch() {
    if (!kbSearchInput || !kbSearchList) return;
    const q = kbSearchInput.value.trim();
    kbSearchList.textContent = "";
    if (!q) { if (kbSearchStatus) kbSearchStatus.textContent = ""; return; }
    if (kbSearchStatus) kbSearchStatus.textContent = "Searching...";
    try {
      const res = await fetch(`/api/kb/search?q=${encodeURIComponent(q)}&limit=12`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const hits = (await res.json()).hits || [];
      if (kbSearchStatus) kbSearchStatus.textContent = `${hits.length} hit(s)`;
      if (!hits.length) { kbSearchList.appendChild(el("div", "empty-note", "No matching entries.")); return; }
      for (const h of hits) {
        const card = el("div", "item-card kb-hit-card");
        const head = el("div", "item-row");
        const copyBtn = el("button", "hud-btn kb-copy-btn", "Copy path");
        copyBtn.type = "button";
        copyBtn.addEventListener("click", () => copyText(`${h.path}:${h.line_start}`, copyBtn));
        head.append(el("span", "kb-hit-loc mono", `${h.path}:${h.line_start}-${h.line_end}`), copyBtn);
        card.appendChild(head);
        if (h.symbol) card.appendChild(el("div", "kb-hit-symbol mono", `[${h.symbol}]`));
        if (h.snippet) card.appendChild(el("div", "kb-hit-snippet", clip(h.snippet, 220)));
        kbSearchList.appendChild(card);
      }
    } catch (_e) {
      if (kbSearchStatus) kbSearchStatus.textContent = "Search error";
    }
  }

  async function loadAudit() {
    if (!auditList) return;
    loadPermissionGrants(grantsBanner, authHeaders);
    try {
      const res = await fetch("/api/audit?limit=60", { cache: "no-store" });
      if (!res.ok) return;
      const entries = ((await res.json()).entries || []).slice().reverse();
      auditList.textContent = "";
      if (!entries.length) { auditList.appendChild(el("div", "empty-note", "No audit entries yet.")); return; }
      for (const e of entries) {
        const row = el("div", "item-card audit-row");
        const dec = String(e.decision || "?"), out = String(e.outcome || "?");
        const ok = (dec === "allowed" || dec.startsWith("allowed_")) && out === "ok";
        const top = el("div", "audit-top");
        top.append(el("span", "audit-time mono", shortLocalTime(e.timestamp)), el("span", "audit-tool mono", e.tool || "?"), el("span", `tag-chip audit-status ${ok ? "audit-ok" : "audit-err"}`, `${dec}/${out}`));
        const meta = el("div", "item-meta");
        meta.appendChild(el("span", "tag-chip mono", e.level || "?"));
        if (e.detail) meta.appendChild(el("span", "audit-detail", clip(e.detail, 92)));
        row.append(top, meta);
        auditList.appendChild(row);
      }
    } catch (_e) {}
  }

  function applyMemoryFilter() {
    if (!memoryList) return;
    const q = (memSearchInput?.value || "").trim().toLowerCase();
    const cat = (memFilterCat?.value || "all").toLowerCase();
    const sections = memoryList.querySelectorAll("[data-mem-cat]");
    let visibleCount = 0;
    for (const sec of sections) {
      const catMatch = cat === "all" || String(sec.dataset.memCat || "").toLowerCase() === cat;
      let secShown = 0;
      for (const card of sec.querySelectorAll(".item-card")) {
        const show = catMatch && (!q || String(card.querySelector(".item-text")?.textContent || "").toLowerCase().includes(q));
        card.classList.toggle("hidden", !show);
        if (show) { secShown += 1; visibleCount += 1; }
      }
      sec.classList.toggle("hidden", secShown === 0);
    }
    let noMatch = memoryList.querySelector(".mem-filter-empty");
    if (sections.length > 0 && visibleCount === 0) {
      if (!noMatch) memoryList.appendChild(el("div", "empty-note mem-filter-empty", "No memories match this filter."));
    } else if (noMatch) {
      noMatch.remove();
    }
  }

  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshHealth(); });
  kbRefreshBtn?.addEventListener("click", loadKbRoots);
  auditRefreshBtn?.addEventListener("click", loadAudit);
  kbAddForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const p = kbAddInput?.value.trim() || "";
    if (p && await mutateKbRoot("add", p)) kbAddInput.value = "";
  });
  kbReindexBtn?.addEventListener("click", () => reindexJob.submitReindex());
  kbSearchInput?.addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(runKbSearch, 220); });
  kbSearchInput?.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); clearTimeout(searchTimer); runKbSearch(); } });
  memSearchInput?.addEventListener("input", applyMemoryFilter);
  memFilterCat?.addEventListener("change", applyMemoryFilter);

  refreshHealth();
  healthTimer = setInterval(() => { if (!document.hidden) refreshHealth(); }, 10000);
  return { refreshHealth, loadKbRoots, loadAudit, applyMemoryFilter, loadMemoryProposals: curator.loadMemoryProposals };
}
