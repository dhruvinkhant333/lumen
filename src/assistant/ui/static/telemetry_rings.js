/** Animated SVG circular progress rings for the Monitor glass card (safe DOM APIs only, zero external URLs). */

const SVG_NS = ["http", "://www.w3.org/2000/svg"].join("");
const RING_R = 24;
const RING_C = 2 * Math.PI * RING_R;

const clampPct = (v) => (Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : 0);
const fmtGb = (mib) => (Number.isFinite(mib) ? (mib / 1024).toFixed(1) : "?");

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

function makeDiv(cls, text) {
  const d = document.createElement("div");
  if (cls) d.className = cls;
  if (text !== undefined && text !== null) d.textContent = String(text);
  return d;
}

function buildRingCell(idKey, label, colorVar) {
  const cell = makeDiv("telemetry-ring-cell");
  const wrap = makeDiv("telemetry-ring-wrap");
  const svg = svgEl("svg", { viewBox: "0 0 64 64", width: "64", height: "64", class: "telemetry-svg", "aria-hidden": "true" });
  const track = svgEl("circle", { cx: "32", cy: "32", r: String(RING_R), fill: "none", class: "ring-track", "stroke-width": "5.5" });
  const prog = svgEl("circle", {
    cx: "32", cy: "32", r: String(RING_R), fill: "none",
    class: "ring-progress", id: `ring-${idKey}`, "stroke-width": "5.5",
    "stroke-linecap": "round",
    "stroke-dasharray": RING_C.toFixed(2),
    "stroke-dashoffset": RING_C.toFixed(2),
    style: `stroke: ${colorVar};`,
  });
  svg.append(track, prog);
  const val = makeDiv("ring-value mono", "—");
  val.id = `val-${idKey}`;
  wrap.append(svg, val);
  const lbl = makeDiv("ring-label", label);
  const sub = makeDiv("ring-sub mono", "—");
  sub.id = `sub-${idKey}`;
  cell.append(wrap, lbl, sub);
  return { cell, prog, val, sub };
}

export function createTelemetryMonitor(container, { onUnloadModel } = {}) {
  if (!container) return { update() {}, setOffline() {} };
  container.textContent = "";

  const header = makeDiv("monitor-head");
  const pstateBadge = document.createElement("span");
  pstateBadge.id = "monitor-pstate";
  pstateBadge.className = "pstate-badge pstate-idle mono";
  pstateBadge.textContent = "Loading…";
  const clkMeta = makeDiv("monitor-clk mono", "—");
  clkMeta.id = "monitor-clk";
  header.append(pstateBadge, clkMeta);

  const grid = makeDiv("telemetry-grid");
  const vram = buildRingCell("vram", "VRAM", "var(--accent)");
  const temp = buildRingCell("temp", "GPU Temp", "var(--state-active)");
  const ram = buildRingCell("ram", "RAM", "var(--accent-2)");
  grid.append(vram.cell, temp.cell, ram.cell);

  const diskRow = makeDiv("monitor-meta-row");
  const diskKey = makeDiv("monitor-meta-k", "Disk Free");
  const diskVal = makeDiv("monitor-meta-v mono", "—");
  diskVal.id = "monitor-disk";
  diskRow.append(diskKey, diskVal);

  const profileRow = makeDiv("monitor-meta-row monitor-profile-row");
  const profileKey = makeDiv("monitor-meta-k", "Profile");
  const profilePill = document.createElement("span");
  profilePill.id = "monitor-profile-pill";
  profilePill.className = "profile-pill mono";
  profilePill.textContent = "Profile: —";
  profileRow.append(profileKey, profilePill);

  const modelRow = makeDiv("monitor-meta-row monitor-model-row");
  const modelInfo = makeDiv("monitor-model-info");
  const modelKey = makeDiv("monitor-meta-k", "LLM");
  const modelVal = makeDiv("monitor-meta-v mono monitor-model-name", "Checking…");
  modelVal.id = "monitor-model-status";
  modelInfo.append(modelKey, modelVal);
  const unloadBtn = document.createElement("button");
  unloadBtn.type = "button";
  unloadBtn.id = "monitor-unload-btn";
  unloadBtn.className = "hud-btn monitor-unload-btn";
  unloadBtn.textContent = "Unload";
  unloadBtn.disabled = true;
  unloadBtn.title = "Unload active Ollama model from VRAM";
  if (typeof onUnloadModel === "function") {
    unloadBtn.addEventListener("click", async () => {
      unloadBtn.disabled = true;
      unloadBtn.textContent = "Unloading…";
      try {
        await onUnloadModel();
      } finally {
        unloadBtn.textContent = "Unload";
      }
    });
  }
  modelRow.append(modelInfo, unloadBtn);

  const note = makeDiv("monitor-note hidden", "");
  note.id = "monitor-note";

  container.append(header, grid, diskRow, profileRow, modelRow, note);

  const setRing = (ring, pct, valueTxt, subTxt, colorOverride) => {
    const p = clampPct(pct);
    ring.prog.setAttribute("stroke-dashoffset", (RING_C * (1 - p / 100)).toFixed(2));
    ring.val.textContent = valueTxt;
    ring.sub.textContent = subTxt;
    if (colorOverride) ring.prog.style.stroke = colorOverride;
  };

  function update(h) {
    const gpu = h?.gpu || {}, ramData = h?.ram || {}, disk = h?.disk || {};
    pstateBadge.classList.remove("pstate-idle", "pstate-active", "pstate-throttled");
    if (gpu.available) {
      const label = gpu.throttled === false
        ? (gpu.pstate === "P8" ? "idle" : "active")
        : (gpu.state_label || (gpu.throttled ? "throttled" : (gpu.pstate === "P8" ? "idle" : "active")));
      if (label === "throttled") {
        pstateBadge.classList.add("pstate-throttled");
        pstateBadge.textContent = `${gpu.pstate || "P5"} Throttled!`;
      } else if (label === "idle") {
        pstateBadge.classList.add("pstate-idle");
        pstateBadge.textContent = `${gpu.pstate || "P8"} Idle`;
      } else {
        pstateBadge.classList.add("pstate-active");
        pstateBadge.textContent = `${gpu.pstate || "P0"} Active`;
      }
      clkMeta.textContent = Number.isFinite(gpu.mem_clk_mhz) ? `${gpu.mem_clk_mhz} MHz` : "GPU ok";
      const vPct = Number.isFinite(gpu.vram_used_mib) && Number.isFinite(gpu.vram_total_mib) && gpu.vram_total_mib > 0
        ? (gpu.vram_used_mib / gpu.vram_total_mib) * 100 : 0;
      const vColor = vPct >= 88 ? "var(--danger)" : vPct >= 72 ? "var(--amber)" : "var(--accent)";
      setRing(vram, vPct, `${Math.round(vPct)}%`, `${fmtGb(gpu.vram_used_mib)}/${fmtGb(gpu.vram_total_mib)}G`, vColor);
      const tVal = Number.isFinite(gpu.temp_c) ? gpu.temp_c : 0;
      const tPct = (tVal / 90) * 100;
      const tColor = tVal >= 78 ? "var(--danger)" : tVal >= 65 ? "var(--amber)" : "var(--state-idle)";
      setRing(temp, tPct, Number.isFinite(gpu.temp_c) ? `${gpu.temp_c}°` : "—", "max 90°C", tColor);
      const guidance = Array.isArray(h?.hardware_profile?.throttle_guidance)
        ? h.hardware_profile.throttle_guidance
        : (Array.isArray(gpu.throttle_guidance) ? gpu.throttle_guidance : []);
      const warn = guidance.length > 0 ? guidance[0] : (gpu.throttled ? (gpu.warning || "Low GPU clock detected.") : "");
      note.textContent = warn;
      note.title = guidance.join(" | ");
      note.classList.toggle("hidden", !warn);
    } else {
      pstateBadge.classList.add("pstate-idle");
      pstateBadge.textContent = "CPU Mode";
      clkMeta.textContent = "No GPU";
      setRing(vram, 0, "n/a", "no GPU", "var(--muted)");
      setRing(temp, 0, "n/a", "no sensor", "var(--muted)");
      note.textContent = "";
      note.classList.add("hidden");
    }

    const rPct = Number.isFinite(ramData.used_mb) && Number.isFinite(ramData.total_mb) && ramData.total_mb > 0
      ? (ramData.used_mb / ramData.total_mb) * 100 : 0;
    const rColor = rPct >= 85 ? "var(--amber)" : "var(--accent-2)";
    setRing(ram, rPct, ramData.total_mb ? `${Math.round(rPct)}%` : "—", `${fmtGb(ramData.used_mb)}/${fmtGb(ramData.total_mb)}G`, rColor);

    diskVal.textContent = disk.avail ? `${disk.avail}${disk.pct ? ` (${disk.pct} used)` : ""}` : (disk.summary || "n/a");

    const hp = h?.hardware_profile;
    profilePill.classList.remove("safe-mode");
    if (hp && hp.profile) {
      if (hp.safe_mode) {
        profilePill.textContent = "Safe Mode";
        profilePill.classList.add("safe-mode");
      } else {
        profilePill.textContent = `Profile: ${hp.profile}`;
      }
      const tips = Array.isArray(hp.throttle_guidance) ? hp.throttle_guidance : [];
      const tipSuffix = tips.length ? ` | ${tips.join(" ")}` : "";
      profilePill.title = `${hp.reason || hp.profile} · Usable VRAM: ${hp.usable_vram_mb ?? 0} MiB (reserve ${hp.reserve_vram_mb ?? 700} MiB)${tipSuffix}`;
    } else {
      profilePill.textContent = "Profile: —";
      profilePill.title = "";
    }

    const ol = h?.ollama;
    if (ol) {
      const models = Array.isArray(ol.models) ? ol.models : [];
      const first = models[0]?.name || "";
      if (!ol.ollama_online) {
        modelVal.textContent = "Offline";
        modelVal.title = ol.error || "Ollama daemon unreachable";
        unloadBtn.disabled = true;
      } else if (ol.loaded && first) {
        modelVal.textContent = first;
        modelVal.title = `Loaded (keep_alive=${ol.keep_alive ?? "5m"})`;
        unloadBtn.disabled = false;
      } else {
        modelVal.textContent = "Idle";
        modelVal.title = `Ollama online · no model loaded (keep_alive=${ol.keep_alive ?? "5m"})`;
        unloadBtn.disabled = true;
      }
    } else {
      modelVal.textContent = "—";
      unloadBtn.disabled = true;
    }
  }

  function setOffline() {
    pstateBadge.classList.remove("pstate-active", "pstate-throttled");
    pstateBadge.classList.add("pstate-idle");
    pstateBadge.textContent = "Offline";
    clkMeta.textContent = "—";
    diskVal.textContent = "n/a";
    profilePill.classList.remove("safe-mode");
    profilePill.textContent = "Profile: —";
    modelVal.textContent = "Offline";
    unloadBtn.disabled = true;
    note.textContent = "System health endpoint unavailable.";
    note.classList.remove("hidden");
  }

  return { update, setOffline };
}
