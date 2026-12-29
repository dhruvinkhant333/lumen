/** Hub extras: revocable 3-tier tool grants banner & async background job polling. */

const mk = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};

export function renderPermissionGrants(banner, data, { authHeaders, onRevoked }) {
  if (!banner) return;
  const session = Array.isArray(data?.session) ? data.session : [];
  const always = Array.isArray(data?.always) ? data.always : [];
  banner.textContent = "";
  if (!session.length && !always.length) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  banner.appendChild(mk("span", "grants-label", "Active grants:"));
  const items = [
    ...session.map((tool) => ({ tool, tier: "Session" })),
    ...always.map((tool) => ({ tool, tier: "Always" })),
  ];
  for (const { tool, tier } of items) {
    const chip = mk("span", "grant-chip mono");
    chip.append(mk("span", "grant-tool", tool), mk("span", "grant-tier", tier));
    const rev = mk("button", "grant-revoke-btn", "Revoke");
    rev.type = "button";
    rev.setAttribute("aria-label", `Revoke ${tool}`);
    rev.addEventListener("click", async () => {
      rev.disabled = true;
      try {
        const res = await fetch("/api/permissions/revoke", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({ tool }),
        });
        if (res.ok) {
          const next = await res.json();
          renderPermissionGrants(banner, next, { authHeaders, onRevoked });
          if (onRevoked) onRevoked(tool);
        } else {
          rev.disabled = false;
        }
      } catch (_e) {
        rev.disabled = false;
      }
    });
    chip.appendChild(rev);
    banner.appendChild(chip);
  }
}

export async function loadPermissionGrants(banner, authHeaders) {
  if (!banner) return;
  try {
    const res = await fetch("/api/permissions", { cache: "no-store" });
    if (res.ok) renderPermissionGrants(banner, await res.json(), { authHeaders });
  } catch (_e) {}
}

export function createJobPoller({ btn, metaEl, showError, authHeaders, onFinished }) {
  let timer = null;
  const stop = () => {
    if (timer) { clearTimeout(timer); timer = null; }
  };

  async function poll(jobId) {
    stop();
    try {
      const res = await fetch("/api/jobs?limit=5", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const jobs = (await res.json()).jobs || [];
      const job = jobs.find((j) => j.id === jobId);
      if (!job || job.status === "queued" || job.status === "running") {
        if (metaEl) metaEl.textContent = "Indexing...";
        timer = setTimeout(() => poll(jobId), 700);
        return;
      }
      if (btn) btn.disabled = false;
      if (job.status === "done") {
        if (metaEl) metaEl.textContent = job.detail || "Done";
        if (onFinished) await onFinished();
      } else {
        if (showError) showError(job.detail || "Re-index failed.");
        if (metaEl) metaEl.textContent = "Re-index error";
      }
    } catch (_e) {
      if (btn) btn.disabled = false;
    }
  }

  async function submitReindex() {
    if (btn) btn.disabled = true;
    if (showError) showError("");
    if (metaEl) metaEl.textContent = "Indexing...";
    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ kind: "kb_reindex" }),
      });
      const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
      if (!res.ok || !data.ok) {
        if (btn) btn.disabled = false;
        if (showError) showError(data.error || "Re-index cancelled.");
        return;
      }
      const jobId = data.id || data.job?.id;
      if (jobId) poll(jobId);
      else if (btn) btn.disabled = false;
    } catch (err) {
      if (btn) btn.disabled = false;
      if (showError) showError(err.message || "Network error");
    }
  }

  return { submitReindex, stop };
}
