// Non-blocking draggable Studio drawer controller (Avatars / Motions / Faces) using safe DOM APIs.

const STUDIO_FACES = [
  { label: "Smile", key: "smile", pref: "soft_smile" },
  { label: "Laugh", key: "super_happy", pref: "super_happy" },
  { label: "Wink", key: "wink", pref: "wink" },
  { label: "Shy", key: "shy", pref: "shy" },
  { label: "Pout", key: "pout", pref: "pout" },
  { label: "Shocked", key: "surprised", pref: "surprised" },
  { label: "Bored", key: "deadpan", pref: "deadpan" },
  { label: "Angry", key: "angry", pref: "angry" },
  { label: "Sad", key: "sad", pref: "sad" },
  { label: "Neutral", key: "neutral", pref: "neutral" },
];

function makeEl(tag, cls = "", text = "") {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text) el.textContent = text;
  return el;
}

export function createStudioController({ headers, presence, getEntityId, onUploadFile }) {
  const drawer = document.getElementById("studio-drawer");
  const openBtn = document.getElementById("studio-open-btn");
  const closeBtn = document.getElementById("studio-close-btn");
  const resetBtn = document.getElementById("studio-reset-btn");
  const dragHandle = document.getElementById("studio-drag-handle");
  const statusEl = document.getElementById("studio-status");
  const contentEl = document.getElementById("studio-content");
  const tabBtns = Array.from(document.querySelectorAll("[data-studio-tab]"));
  const quickBtn = document.getElementById("avatar-quick-btn");
  const quickPop = document.getElementById("avatar-quick-popover");

  let state = {
    open: false,
    tab: "avatars",
    entityId: "aria",
    avatars: [],
    avatarError: "",
    clips: [],
    disabledAnims: new Set(),
    disabledExprs: new Set(),
    visualStyle: presence?.getVisualStyle?.() || "anime",
  };
  let drag = null;

  function setStatus(msg, isError = false) {
    if (!statusEl) return;
    statusEl.textContent = msg || "";
    statusEl.classList.toggle("hidden", !msg);
    statusEl.classList.toggle("is-error", Boolean(isError));
  }

  function isOpen() {
    return Boolean(drawer && !drawer.classList.contains("hidden"));
  }

  function setTab(nextTab) {
    state.tab = ["avatars", "motions", "faces"].includes(nextTab) ? nextTab : "avatars";
    for (const b of tabBtns) {
      const act = b.dataset.studioTab === state.tab;
      b.classList.toggle("active", act);
      b.setAttribute("aria-selected", String(act));
    }
    render();
  }

  function open() {
    if (!drawer) return;
    state.open = true;
    drawer.classList.remove("hidden");
    if (openBtn) {
      openBtn.classList.add("active");
      openBtn.setAttribute("aria-expanded", "true");
    }
    refresh(getEntityId ? getEntityId() : state.entityId);
  }

  function close() {
    if (!drawer) return;
    state.open = false;
    drawer.classList.add("hidden");
    if (openBtn) {
      openBtn.classList.remove("active");
      openBtn.setAttribute("aria-expanded", "false");
    }
  }

  function toggle() {
    if (isOpen()) close();
    else open();
  }

  function closeQuickPopover() {
    if (!quickPop) return;
    quickPop.classList.add("hidden");
    if (quickBtn) quickBtn.setAttribute("aria-expanded", "false");
  }

  function renderQuickPopover() {
    if (!quickPop) return;
    quickPop.textContent = "";
    quickPop.appendChild(makeEl("div", "popover-label", "Switch Avatar"));
    if (state.avatarError) {
      quickPop.appendChild(makeEl("div", "studio-error-note", state.avatarError));
      return;
    }
    if (!state.avatars.length) {
      quickPop.appendChild(makeEl("div", "studio-empty-note", "No .vrm avatars found."));
      return;
    }
    for (const av of state.avatars) {
      const item = makeEl("button", `popover-item${av.active ? " active" : ""}`, av.filename.replace(/\.vrm$/i, ""));
      item.type = "button";
      item.setAttribute("role", "menuitem");
      item.addEventListener("click", () => {
        closeQuickPopover();
        selectAvatar(av.filename);
      });
      quickPop.appendChild(item);
    }
  }

  async function refresh(entityId) {
    const eid = String(entityId || (getEntityId ? getEntityId() : "aria") || "aria").trim().toLowerCase();
    state.entityId = eid;
    try {
      const [avRes, anRes] = await Promise.all([
        fetch(`/api/entities/${encodeURIComponent(eid)}/avatars`, { cache: "no-store" }),
        fetch(`/api/entities/${encodeURIComponent(eid)}/animations`, { cache: "no-store" }),
      ]);
      if (avRes.ok) {
        const avData = await avRes.json();
        state.avatars = Array.isArray(avData.avatars) ? avData.avatars : [];
        state.avatarError = "";
      } else {
        state.avatars = [];
        state.avatarError = "Avatar API unavailable — restart server";
      }
      if (anRes.ok) {
        const anData = await anRes.json();
        state.clips = Array.isArray(anData.clips) ? anData.clips : [];
        state.disabledAnims = new Set((anData.disabled_animations || []).map((s) => String(s || "").toLowerCase()));
        state.disabledExprs = new Set((anData.disabled_expressions || []).map((s) => String(s || "").toLowerCase()));
      }
    } catch (_e) {
      state.avatars = [];
      state.avatarError = "Avatar API unavailable — restart server";
    }
    state.visualStyle = presence?.getVisualStyle?.() || state.visualStyle || "anime";
    render();
    renderQuickPopover();
  }

  async function savePrefs() {
    const payload = {
      disabled_animations: Array.from(state.disabledAnims).sort(),
      disabled_expressions: Array.from(state.disabledExprs).sort(),
    };
    try {
      const res = await fetch(`/api/entities/${encodeURIComponent(state.entityId)}/media-prefs`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({ ok: false }));
      if (!res.ok || !data.ok) {
        setStatus(data.error || "Could not save preferences.", true);
        return;
      }
      if (Array.isArray(data.clips)) state.clips = data.clips;
      state.disabledAnims = new Set(data.disabled_animations || []);
      state.disabledExprs = new Set(data.disabled_expressions || []);
      if (presence?.setMediaPrefs) presence.setMediaPrefs(payload);
      render();
    } catch (_e) {
      setStatus("Could not save preferences.", true);
    }
  }

  async function selectAvatar(filename) {
    setStatus(`Switching to ${filename}...`, false);
    try {
      const res = await fetch(`/api/entities/${encodeURIComponent(state.entityId)}/avatars/select`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ avatar: filename }),
      });
      const data = await res.json().catch(() => ({ ok: false }));
      if (!res.ok || !data.ok) {
        setStatus(data.error || "Could not switch avatar.", true);
        return;
      }
      state.avatars = Array.isArray(data.avatars) ? data.avatars : state.avatars;
      const url = data.avatar_url || `/api/entities/${encodeURIComponent(state.entityId)}/avatars/${encodeURIComponent(filename)}`;
      if (presence?.reloadAvatar) {
        const ok = await presence.reloadAvatar(url, state.entityId);
        setStatus(ok ? `Active: ${filename}` : `Selected ${filename}`, false);
      } else {
        setStatus(`Active: ${filename}`, false);
      }
      render();
    } catch (err) {
      setStatus(`Switch failed: ${err?.message || "network error"}`, true);
    }
  }

  function renderAvatars() {
    const wrap = makeEl("div", "studio-pane");
    const list = makeEl("div", "studio-list");
    if (state.avatarError) {
      list.appendChild(makeEl("div", "studio-error-note", state.avatarError));
    } else if (!state.avatars.length) {
      list.appendChild(makeEl("div", "empty-note", "No .vrm avatars found."));
    } else {
      for (const av of state.avatars) {
        const row = makeEl("div", `studio-av-row${av.active ? " is-active" : ""}`);
        const info = makeEl("div", "studio-av-info");
        const label = av.filename.replace(/\.vrm$/i, "");
        info.appendChild(makeEl("div", "studio-av-name", label));
        const kb = Math.max(1, Math.round((Number(av.bytes) || 0) / 1024));
        info.appendChild(makeEl("div", "studio-av-meta mono", `${av.location || "root"} · ${kb} KiB`));
        const btn = makeEl("button", `studio-use-btn${av.active ? " active" : ""}`, av.active ? "Active" : "Use");
        btn.type = "button";
        btn.addEventListener("click", () => selectAvatar(av.filename));
        row.append(info, btn);
        list.appendChild(row);
      }
    }
    wrap.appendChild(list);

    const drop = makeEl("div", "studio-dropzone");
    drop.setAttribute("role", "button");
    drop.setAttribute("tabindex", "0");
    drop.appendChild(makeEl("span", "studio-drop-title", "+ Upload .vrm or .vrma"));
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".vrm,.vrma";
    input.className = "hidden";
    const handleFile = async (file) => {
      if (!file || typeof onUploadFile !== "function") return;
      await onUploadFile(file, state.entityId, setStatus);
      await refresh(state.entityId);
    };
    drop.addEventListener("click", () => input.click());
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => { handleFile(input.files?.[0]); input.value = ""; });
    for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag-over"); });
    for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag-over"); });
    drop.addEventListener("drop", (e) => handleFile(e.dataTransfer?.files?.[0]));
    drop.appendChild(input);
    wrap.appendChild(drop);
    return wrap;
  }

  function renderMotions() {
    const wrap = makeEl("div", "studio-pane");
    const grid = makeEl("div", "studio-chip-grid");
    if (!state.clips.length) {
      grid.appendChild(makeEl("div", "empty-note", "No .vrma clips installed."));
    } else {
      for (const clip of state.clips) {
        const stem = String(clip.stem || clip.filename || "").toLowerCase();
        const isDisabled = Boolean(clip.disabled || state.disabledAnims.has(stem));
        const chip = makeEl("div", `studio-chip${isDisabled ? " is-disabled" : ""}`);
        const playBtn = makeEl("button", "studio-chip-main", stem.replace(/_/g, " "));
        playBtn.type = "button";
        playBtn.title = isDisabled ? `${stem} is disabled` : `Play ${stem}`;
        playBtn.addEventListener("click", async () => {
          if (isDisabled) { setStatus(`${stem} is disabled.`, true); return; }
          if (presence?.playGestureAsync) {
            const res = await presence.playGestureAsync(stem);
            setStatus(res?.ok ? `Playing: ${stem}` : (res?.error || `Could not play ${stem}`), !res?.ok);
          } else {
            const ok = presence?.playGesture ? presence.playGesture(stem) : false;
            setStatus(ok ? `Playing: ${stem}` : `Could not play ${stem}`, !ok);
          }
        });
        const togBtn = makeEl("button", "studio-chip-tog", isDisabled ? "Off" : "On");
        togBtn.type = "button";
        togBtn.title = isDisabled ? `Enable ${stem}` : `Disable ${stem}`;
        togBtn.setAttribute("aria-pressed", String(!isDisabled));
        togBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          if (isDisabled) state.disabledAnims.delete(stem);
          else state.disabledAnims.add(stem);
          savePrefs();
        });
        chip.append(playBtn, togBtn);
        grid.appendChild(chip);
      }
    }
    wrap.appendChild(grid);
    return wrap;
  }

  function renderFaces() {
    const wrap = makeEl("div", "studio-pane");
    const styleRow = makeEl("div", "studio-style-row");
    styleRow.appendChild(makeEl("span", "studio-style-label", "Lighting"));
    const seg = makeEl("div", "pill-group");
    for (const [id, label] of [["anime", "Anime Cel"], ["studio", "Soft Studio"]]) {
      const b = makeEl("button", `mini-seg${state.visualStyle === id ? " active" : ""}`, label);
      b.type = "button";
      b.addEventListener("click", () => {
        state.visualStyle = presence?.setVisualStyle ? presence.setVisualStyle(id) : id;
        setStatus(`Lighting: ${label}`, false);
        render();
      });
      seg.appendChild(b);
    }
    styleRow.appendChild(seg);
    wrap.appendChild(styleRow);

    const grid = makeEl("div", "studio-chip-grid");
    for (const face of STUDIO_FACES) {
      const isDisabled = state.disabledExprs.has(face.pref);
      const chip = makeEl("div", `studio-chip${isDisabled ? " is-disabled" : ""}`);
      const prevBtn = makeEl("button", "studio-chip-main", face.label);
      prevBtn.type = "button";
      prevBtn.title = `Preview ${face.label}`;
      prevBtn.addEventListener("click", () => {
        if (presence?.previewExpression) presence.previewExpression(face.key);
        setStatus(`Preview: ${face.label}`, false);
      });
      const togBtn = makeEl("button", "studio-chip-tog", isDisabled ? "Off" : "On");
      togBtn.type = "button";
      togBtn.title = isDisabled ? `Enable ${face.label}` : `Disable ${face.label}`;
      togBtn.setAttribute("aria-pressed", String(!isDisabled));
      togBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (isDisabled) state.disabledExprs.delete(face.pref);
        else state.disabledExprs.add(face.pref);
        savePrefs();
      });
      chip.append(prevBtn, togBtn);
      grid.appendChild(chip);
    }
    wrap.appendChild(grid);
    return wrap;
  }

  function render() {
    if (!contentEl) return;
    contentEl.textContent = "";
    if (state.tab === "motions") contentEl.appendChild(renderMotions());
    else if (state.tab === "faces") contentEl.appendChild(renderFaces());
    else contentEl.appendChild(renderAvatars());
  }

  function bind() {
    if (openBtn) openBtn.addEventListener("click", toggle);
    if (closeBtn) closeBtn.addEventListener("click", close);
    if (resetBtn) resetBtn.addEventListener("click", () => {
      if (presence?.resetPortraitView) presence.resetPortraitView();
      setStatus("View reset.", false);
    });
    for (const b of tabBtns) b.addEventListener("click", () => setTab(b.dataset.studioTab));
    if (dragHandle && drawer) {
      dragHandle.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button")) return;
        const r = drawer.getBoundingClientRect();
        drag = { sx: e.clientX, sy: e.clientY, left: r.left, top: r.top };
        drawer.style.right = "auto";
        drawer.style.left = `${r.left}px`;
        drawer.style.top = `${r.top}px`;
      });
      window.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const nx = Math.max(8, Math.min(window.innerWidth - 180, drag.left + (e.clientX - drag.sx)));
        const ny = Math.max(8, Math.min(window.innerHeight - 80, drag.top + (e.clientY - drag.sy)));
        drawer.style.left = `${nx}px`;
        drawer.style.top = `${ny}px`;
      });
      window.addEventListener("pointerup", () => { drag = null; });
    }
    if (quickBtn && quickPop) {
      quickBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const opening = quickPop.classList.contains("hidden");
        if (opening) {
          quickPop.classList.remove("hidden");
          quickBtn.setAttribute("aria-expanded", "true");
          refresh(getEntityId ? getEntityId() : state.entityId);
        } else {
          closeQuickPopover();
        }
      });
      document.addEventListener("click", (e) => {
        if (!quickPop.classList.contains("hidden") && !quickPop.contains(e.target) && !quickBtn.contains(e.target)) {
          closeQuickPopover();
        }
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (quickPop && !quickPop.classList.contains("hidden")) closeQuickPopover();
        else if (isOpen()) close();
      }
    });
  }

  return { bind, open, close, toggle, refresh, isOpen, setTab };
}
