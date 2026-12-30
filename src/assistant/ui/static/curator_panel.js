/** Hub -> Memory SleepAgent curator proposals panel (safe DOM helpers). */

const clip = (text, max = 180) => {
  const flat = String(text || "").replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 3)}...` : flat;
};

const mk = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};

export function createCuratorPanel({ authHeaders, onMemoriesChanged } = {}) {
  const chip = document.getElementById("curator-status-chip");
  const scanBtn = document.getElementById("curator-scan-btn");
  const list = document.getElementById("curator-proposals-list");

  function render(data) {
    if (!list) return;
    const enabled = Boolean(data?.enabled);
    const proposals = Array.isArray(data?.proposals) ? data.proposals : [];
    if (chip) chip.textContent = enabled ? `${proposals.length} pending` : "Off (opt-in)";
    if (scanBtn) scanBtn.disabled = !enabled;
    list.textContent = "";
    if (!enabled) {
      list.appendChild(mk("div", "empty-note", "SleepAgent curator is disabled (enable sleep_agent.enabled in companion.json)."));
      return;
    }
    if (!proposals.length) {
      list.appendChild(mk("div", "empty-note", "No pending proposals."));
      return;
    }
    for (const p of proposals) {
      const card = mk("div", "item-card curator-card");
      const top = mk("div", "item-row curator-card-head");
      const badges = mk("div", "curator-badges");
      badges.append(
        mk("span", "tag-chip mono", p.proposal_type || "proposal"),
        mk("span", "tag-chip mono", `${Math.round(Number(p.confidence || 0) * 100)}%`),
      );
      if (p.source_turn_id !== null && p.source_turn_id !== undefined) {
        badges.appendChild(mk("span", "tag-chip mono", `turn #${p.source_turn_id}`));
      } else if (Array.isArray(p.target_memory_ids) && p.target_memory_ids.length) {
        badges.appendChild(mk("span", "tag-chip mono", `mem ${p.target_memory_ids.map((id) => `#${id}`).join(",")}`));
      }
      const actions = mk("div", "curator-actions");
      const approveBtn = mk("button", "hud-btn accent-btn", "Approve");
      const rejectBtn = mk("button", "hud-btn", "Reject");
      approveBtn.type = rejectBtn.type = "button";
      approveBtn.addEventListener("click", () => review(p.id, "approve", approveBtn, rejectBtn));
      rejectBtn.addEventListener("click", () => review(p.id, "reject", approveBtn, rejectBtn));
      actions.append(approveBtn, rejectBtn);
      top.append(badges, actions);
      card.append(top, mk("div", "item-text", p.summary || ""));
      if (p.evidence) card.appendChild(mk("div", "curator-evidence mono", clip(p.evidence, 180)));
      list.appendChild(card);
    }
  }

  async function loadMemoryProposals() {
    if (!list) return;
    try {
      const res = await fetch("/api/memory/proposals", { cache: "no-store" });
      if (res.ok) render(await res.json());
    } catch (_e) {}
  }

  async function runScan() {
    if (!scanBtn) return;
    scanBtn.disabled = true;
    try {
      const res = await fetch("/api/memory/proposals/run", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ dry_run: true }),
      });
      if (res.ok) render(await res.json());
    } catch (_e) {
    } finally {
      if (chip?.textContent !== "Off (opt-in)") scanBtn.disabled = false;
    }
  }

  async function review(id, decision, approveBtn, rejectBtn) {
    if (approveBtn) approveBtn.disabled = true;
    if (rejectBtn) rejectBtn.disabled = true;
    try {
      const res = await fetch(`/api/memory/proposals/${encodeURIComponent(id)}/review`, {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ decision }),
      });
      if (res.ok) {
        await loadMemoryProposals();
        if (decision === "approve" && typeof onMemoriesChanged === "function") onMemoriesChanged();
      } else {
        if (approveBtn) approveBtn.disabled = false;
        if (rejectBtn) rejectBtn.disabled = false;
      }
    } catch (_e) {
      if (approveBtn) approveBtn.disabled = false;
      if (rejectBtn) rejectBtn.disabled = false;
    }
  }

  scanBtn?.addEventListener("click", runScan);
  return { loadMemoryProposals };
}
