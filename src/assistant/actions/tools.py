"""Default action tools registered with PermissionRegistry."""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from assistant.config import Config
from assistant.permissions.registry import (
    LEVEL_CONFIRM_WRITE,
    LEVEL_READ_ONLY,
    PermissionRegistry,
    is_sensitive_path,
)

if TYPE_CHECKING:
    from assistant.knowledge.index import KnowledgeIndex
    from assistant.life.engine import LifeEngine
    from assistant.memory.store import MemoryStore

_SKIP_DIRS = frozenset({".git", "__pycache__", "data", ".venv", "venv", "node_modules"})
_MAX_TEXT_BYTES = 65536
_MAX_MATCHES = 25
_MAX_PACK_FILES = 200
_CMD_TIMEOUT = 10


def _rel(path: Path, root: Path) -> str:
    try: return str(path.resolve().relative_to(root.resolve()))
    except ValueError: return str(path)

def _run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int | None, str, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, shell=False, capture_output=True, text=True, timeout=_CMD_TIMEOUT, check=False)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except FileNotFoundError: return None, "", "n/a"
    except subprocess.TimeoutExpired: return 124, "", "timeout"
    except OSError as exc: return 1, "", str(exc)

def _iter_files(root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not is_sensitive_path(cur / d))
        for name in sorted(filenames):
            c = cur / name
            if not c.is_symlink() and not is_sensitive_path(c):
                yield c

def _system_status(config: Config) -> str:
    rc, out, err = _run_cmd(["free", "-h"])
    lines = [f"Memory:\n{out}" if rc == 0 and out else f"Memory: {err or 'n/a'}"]
    rc, out, err = _run_cmd(["df", "-h", "."], cwd=config.workspace_root)
    lines.append(f"Disk:\n{out}" if rc == 0 and out else f"Disk: {err or 'n/a'}")
    rc, out, err = _run_cmd(["nvidia-smi", "--query-gpu=pstate,clocks.mem,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"])
    if rc == 0 and out:
        lines.append(f"GPU (pstate, mem_clk, mem_used, mem_total, temp_c):\n{out}")
        if any(r.split(",", 1)[0].strip().upper() == "P5" or "810 mhz" in r.lower() for r in out.splitlines()):
            lines.append("WARNING: GPU appears throttled/low-clock (P5 or 810 MHz memory clock).")
    else:
        lines.append(f"GPU: {err or 'n/a'}")
    return "\n\n".join(lines)


def _parse_int_metric(raw: str) -> int | None:
    m = re.search(r"-?\d+(?:\.\d+)?", raw or "")
    return int(round(float(m.group(0)))) if m else None


def get_system_health(config: Config) -> dict[str, Any]:
    """Return structured RAM, disk, and GPU (RTX 3050 throttle) health metrics."""
    ram: dict[str, Any] = {"used_mb": None, "total_mb": None, "summary": "n/a"}
    rc, out, err = _run_cmd(["free", "-m"])
    if rc == 0 and out:
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0].lower().startswith("mem:") and len(parts) >= 3:
                try:
                    total_mb, used_mb = int(parts[1]), int(parts[2])
                    ram = {"used_mb": used_mb, "total_mb": total_mb, "summary": f"{used_mb}/{total_mb} MB"}
                except ValueError:
                    ram["summary"] = line.strip()
                break
    elif err:
        ram["summary"] = err

    disk: dict[str, Any] = {"used": None, "avail": None, "pct": None, "summary": "n/a"}
    rc, out, err = _run_cmd(["df", "-h", "."], cwd=config.workspace_root)
    if rc == 0 and out:
        rows = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(rows) >= 2:
            parts = rows[-1].split()
            if len(parts) >= 5:
                used, avail, pct = parts[-4], parts[-3], parts[-2]
                disk = {"used": used, "avail": avail, "pct": pct, "summary": f"{used} used, {avail} free ({pct})"}
    elif err:
        disk["summary"] = err

    gpu: dict[str, Any] = {
        "available": False,
        "pstate": None,
        "mem_clk_mhz": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "vram_free_mb": None,
        "temp_c": None,
        "throttled": False,
        "throttle_reasons": [],
        "throttle_guidance": [],
        "state_label": "unavailable",
        "warning": "",
    }
    from assistant.hardware import (
        HardwareSnapshot,
        _NVIDIA_QUERY_BASIC,
        _NVIDIA_QUERY_EXT,
        build_throttle_guidance,
        parse_nvidia_smi_line,
        read_linux_power_state,
    )
    parsed_gpu: dict[str, Any] | None = None
    rc, out, _err = _run_cmd(["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY_EXT}", "--format=csv,noheader"])
    if rc == 0 and out:
        first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        parsed_gpu = parse_nvidia_smi_line(first_line, extended=True)
    if parsed_gpu is None:
        rc2, out2, _err2 = _run_cmd(["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY_BASIC}", "--format=csv,noheader"])
        if rc2 == 0 and out2:
            first_line = next((ln.strip() for ln in out2.splitlines() if ln.strip()), "")
            parsed_gpu = parse_nvidia_smi_line(first_line, extended=False)
    if parsed_gpu is not None:
        pstate = str(parsed_gpu["pstate"] or "").upper()
        mem_clk = parsed_gpu["mem_clock_mhz"]
        vram_used = parsed_gpu["vram_used_mib"]
        vram_total = parsed_gpu["vram_total_mib"]
        vram_free = parsed_gpu["vram_free_mib"]
        temp_c = parsed_gpu["gpu_temp_c"]
        reasons = list(parsed_gpu["throttle_reasons"])
        ac_online, platform_profile = read_linux_power_state()
        snap = HardwareSnapshot(
            cpu_cores=os.cpu_count() or 1,
            ram_total_mib=ram.get("total_mb"),
            ram_available_mib=None,
            gpu_detected=True,
            gpu_name=parsed_gpu["gpu_name"],
            vram_total_mib=vram_total,
            vram_used_mib=vram_used,
            vram_free_mib=vram_free,
            pstate=pstate,
            mem_clock_mhz=mem_clk,
            gpu_temp_c=temp_c,
            throttle_reasons=tuple(reasons),
            ac_online=ac_online,
            platform_profile=platform_profile,
        )
        guidance = build_throttle_guidance(snap)
        # P8 is normal NVIDIA idle power-saving; flag throttle only on P5, active power/thermal flags, or low mem clock while active.
        throttled = pstate == "P5" or bool(reasons) or (pstate != "P8" and mem_clk is not None and mem_clk <= 810)
        state_label = "throttled" if throttled else ("idle" if pstate == "P8" else "active")
        warning = guidance[0] if (throttled and guidance) else (
            "GPU throttled/low-clock (P5 or <=810 MHz memory clock while active)." if throttled else ""
        )
        gpu = {
            "available": True,
            "name": parsed_gpu["gpu_name"],
            "pstate": pstate,
            "mem_clk_mhz": mem_clk,
            "vram_used_mib": vram_used,
            "vram_total_mib": vram_total,
            "vram_free_mb": vram_free,
            "temp_c": temp_c,
            "throttled": throttled,
            "throttle_reasons": reasons,
            "throttle_guidance": guidance,
            "ac_online": ac_online,
            "platform_profile": platform_profile,
            "state_label": state_label,
            "warning": warning,
        }
    return {"ram": ram, "disk": disk, "gpu": gpu}

def _git_status(root: Path) -> str:
    rc, status_out, status_err = _run_cmd(["git", "status", "--short", "--branch"], cwd=root)
    if rc is None: return "Git: n/a"
    if rc != 0: return f"Git: not a git repository or unavailable ({status_err or 'error'})."
    rc_d, diff_out, diff_err = _run_cmd(["git", "diff", "--stat"], cwd=root)
    diff_text = diff_out if rc_d == 0 and diff_out else (diff_err if rc_d != 0 and diff_err else "(no unstaged changes)")
    return f"Status:\n{status_out or '(clean)'}\n\nDiff stat:\n{diff_text}"

def _find_files(registry: PermissionRegistry, args: dict[str, Any]) -> str:
    search_root = registry.safe_path(args.get("path") or ".")
    query = str(args.get("query") or "").strip()
    if not query: return "No query provided."
    q_low, matches = query.lower(), []
    for fpath in ([search_root] if search_root.is_file() else _iter_files(search_root)):
        if fpath.is_symlink() or is_sensitive_path(fpath): continue
        rel = _rel(fpath, registry.allowed_root)
        if q_low in fpath.name.lower():
            matches.append(f"[name] {rel}")
        else:
            try:
                if fpath.stat().st_size > _MAX_TEXT_BYTES: continue
                text = fpath.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "\x00" not in text and q_low in text.lower():
                matches.append(f"[line {next((i for i, ln in enumerate(text.splitlines(), 1) if q_low in ln.lower()), 1)}] {rel}")
        if len(matches) >= _MAX_MATCHES: break
    if not matches:
        return f"No matches for '{query}' under {_rel(search_root, registry.allowed_root)}."
    return "\n".join(matches) + (f"\n... (capped at {_MAX_MATCHES} matches)" if len(matches) >= _MAX_MATCHES else "")


def _pack_params(registry: PermissionRegistry, config: Config, args: dict[str, Any]) -> tuple[Path, str, str]:
    target = registry.safe_path(args.get("path") or config.context_pack)
    return target, _rel(target, registry.allowed_root), str(args.get("goal") or "").strip() or "General session"

def _build_pack(registry: PermissionRegistry, config: Config, args: dict[str, Any]) -> str:
    target, rel, goal = _pack_params(registry, config, args)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_files = [_rel(p, registry.allowed_root) for p in _iter_files(registry.allowed_root)]
    file_lines = "\n".join(f"- `{p}`" for p in all_files[:_MAX_PACK_FILES]) or "- (none)"
    if len(all_files) > _MAX_PACK_FILES:
        file_lines += f"\n- ... ({len(all_files) - _MAX_PACK_FILES} more omitted)"
    body = (
        f"# Context Pack\n\n- **Goal:** {goal}\n- **Generated (UTC):** {ts}\n\n"
        f"## Workspace Files\n\n{file_lines}\n\n"
        f"## Git Status\n\n```text\n{_git_status(registry.allowed_root)}\n```\n\n"
        f"## System Status\n\n```text\n{_system_status(config)}\n```\n"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = body.encode("utf-8")
    target.write_bytes(raw)
    return f"Wrote context pack '{rel}' ({len(raw)} bytes)."

def _fmt_mem(m: dict[str, Any]) -> str:
    return f"[#{m['id']}] ({m['category']}) {m['content']}"

def _mem_id(args: dict[str, Any]) -> int:
    raw = args.get("id")
    if isinstance(raw, bool) or raw is None:
        raise ValueError("Memory id must be an integer.")
    try: return int(raw)
    except (TypeError, ValueError) as exc: raise ValueError("Memory id must be an integer.") from exc


def register_default_tools(
    registry: PermissionRegistry,
    config: Config,
    memory: MemoryStore | None = None,
    knowledge: KnowledgeIndex | None = None,
    life: LifeEngine | None = None,
) -> None:
    """Register default read/write, memory, knowledge, and world tools on the registry."""
    holder: list[MemoryStore] = [memory] if memory is not None else []
    kb_holder: list[KnowledgeIndex] = [knowledge] if knowledge is not None else []
    life_holder: list[LifeEngine] = [life] if life is not None else []

    def get_life() -> LifeEngine:
        if not life_holder:
            from assistant.life.engine import LifeEngine as _LE
            life_holder.append(_LE(config))
        return life_holder[0]

    def move_place(a: dict[str, Any]) -> str:
        eng = get_life()
        place = str(a.get("place") or "").strip().lower()
        anchor = str(a.get("anchor") or "").strip().lower() or None
        if place == "auto":
            snap = eng.set_place("auto")["life"]
            return f"Returned to auto routine: now at {snap['place_label']}, {snap['activity']}."
        if place:
            try:
                snap = eng.set_place(place, anchor)["life"]
                return f"Moved to {snap['place_label']}, {snap['activity']}."
            except ValueError as exc:
                if anchor is None:
                    # Allow calling move_place(place="desk") as a natural anchor shorthand.
                    try:
                        snap = eng.interact(place)["life"]
                        return f"Moved to {snap['anchor_label']} in {snap['place_label']}, {snap['activity']}."
                    except ValueError:
                        for wp in eng.list_places():
                            if any(anc["id"] == place for anc in wp["anchors"]):
                                snap = eng.set_place(wp["id"], place)["life"]
                                return f"Moved to {snap['anchor_label']} in {snap['place_label']}, {snap['activity']}."
                raise ValueError(str(exc)) from exc
        if anchor:
            try:
                snap = eng.interact(anchor)["life"]
                return f"Moved to {snap['anchor_label']} in {snap['place_label']}, {snap['activity']}."
            except ValueError:
                for wp in eng.list_places():
                    if any(anc["id"] == anchor for anc in wp["anchors"]):
                        snap = eng.set_place(wp["id"], anchor)["life"]
                        return f"Moved to {snap['anchor_label']} in {snap['place_label']}, {snap['activity']}."
                raise
        raise ValueError("Provide a place (auto, home, garden, beach, lab) or anchor id.")

    def get_mem() -> MemoryStore:
        if not holder:
            from assistant.memory.store import MemoryStore as _MS
            holder.append(_MS(config.memory_db_path))
        return holder[0]

    def get_kb() -> KnowledgeIndex:
        if not kb_holder:
            from assistant.knowledge.index import KnowledgeIndex as _KI
            kb_holder.append(_KI(
                config.knowledge_db_path, config.knowledge_roots,
                semantic_enabled=config.knowledge_semantic_enabled,
                semantic_model=config.knowledge_semantic_model,
            ))
        return kb_holder[0]

    def recall(a: dict[str, Any]) -> str:
        q = str(a.get("query") or "").strip()
        rows = get_mem().search_memories(q, limit=int(a.get("limit", 5))) if q else []
        return "\n".join(_fmt_mem(r) for r in rows) if rows else "No matching memories."

    def preview_save(a: dict[str, Any]) -> str:
        dest = _rel(config.memory_db_path, registry.allowed_root)
        return f"Save memory to '{dest}' | Category: {str(a.get('category') or '').strip()} | Content: {str(a.get('content') or '').strip()}"

    def save(a: dict[str, Any]) -> str:
        from assistant.memory.hints import validate_memory_content
        content = str(a.get("content") or "").strip()
        if (reason := validate_memory_content(content)) is not None:
            raise ValueError(reason)
        row = get_mem().add_memory(str(a.get("category") or "").strip(), content, source=str(a.get("source") or "user"))
        return f"Saved {_fmt_mem(row)}"

    def preview_delete(a: dict[str, Any]) -> str:
        mid = _mem_id(a)
        row = get_mem().get_memory(mid)
        return f"Delete {_fmt_mem(row)}" if row is not None else f"Memory #{mid} not found."

    def delete(a: dict[str, Any]) -> str:
        mid = _mem_id(a)
        return f"Deleted memory #{mid}." if get_mem().delete_memory(mid) else f"Memory #{mid} not found."

    def preview_delete_lesson(a: dict[str, Any]) -> str:
        lid = _mem_id(a)
        row = get_mem().get_lesson(lid)
        return f"Soft-delete lesson [#{lid}] ({row['topic_key']}): {row['lesson']}" if row is not None else f"Lesson #{lid} not found."

    def delete_lesson(a: dict[str, Any]) -> str:
        lid = _mem_id(a)
        return f"Deleted lesson #{lid}." if get_mem().delete_lesson(lid) else f"Lesson #{lid} not found."

    def preview_delete_filler(a: dict[str, Any]) -> str:
        fid = _mem_id(a)
        row = get_mem().get_filler(fid)
        return f"Soft-delete filler [#{fid}] ({row['lang']}/{row['mood']}): {row['text']}" if row is not None else f"Filler #{fid} not found."

    def delete_filler(a: dict[str, Any]) -> str:
        fid = _mem_id(a)
        return f"Deleted filler #{fid}." if get_mem().delete_filler(fid) else f"Filler #{fid} not found."

    def _kb_target(a: dict[str, Any]) -> Path:
        raw = str(a.get("path") or "").strip()
        if "\x00" in raw:
            raise PermissionError("Path contains null byte.")
        if raw and is_sensitive_path(raw):
            raise PermissionError(f"Access to sensitive path blocked: {raw}")
        p = Path(raw).expanduser() if raw else config.knowledge_roots[0]
        if not p.is_absolute():
            p = config.knowledge_roots[0] / p
        resolved = p.resolve(strict=False)
        roots = tuple(r.resolve(strict=False) for r in config.knowledge_roots)
        if is_sensitive_path(resolved) or not any(resolved.is_relative_to(r) for r in roots):
            raise PermissionError(f"Path outside approved knowledge roots: {raw or p}")
        return resolved

    def git_status_tool(a: dict[str, Any]) -> str:
        raw = str(a.get("path") or "").strip()
        if not raw:
            return _git_status(registry.allowed_root)
        target = _kb_target({"path": raw})
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {target}")
        return _git_status(target if target.is_dir() else target.parent)

    def _note_params(a: dict[str, Any]) -> tuple[Path, str, str, bytes]:
        raw_title = str(a.get("title") or "")
        if "\x00" in raw_title or ".." in Path(raw_title.replace("\\", "/")).parts:
            raise PermissionError(f"Invalid note title (traversal blocked): {raw_title!r}")
        title = raw_title.strip()
        content = str(a.get("content") or "").strip()
        if not title:
            raise ValueError("Note title is required.")
        if not content:
            raise ValueError("Note content is required.")
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "note"
        date_str = datetime.now().strftime("%Y-%m-%d")
        notes_dir = (config.data_dir / "notes").resolve()
        target = registry.safe_path(config.data_dir / "notes" / f"{date_str}_{slug}.md")
        if not target.is_relative_to(notes_dir):
            raise PermissionError("Note path escapes data/notes.")
        rel = _rel(target, registry.allowed_root)
        raw = f"# {title}\n\n{content}\n".encode("utf-8")
        return target, rel, title, raw

    def preview_note(a: dict[str, Any]) -> str:
        _target, rel, title, raw = _note_params(a)
        return f"Save note to '{rel}' | Title: {title} | Size: {len(raw)} bytes"

    def save_note(a: dict[str, Any]) -> str:
        target, rel, _title, raw = _note_params(a)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return f"Saved note '{rel}' ({len(raw)} bytes)."

    def preview_index(a: dict[str, Any]) -> str:
        dest = _rel(config.knowledge_db_path, registry.allowed_root)
        if not str(a.get("path") or "").strip():
            return f"Index {len(config.knowledge_roots)} approved knowledge root(s) into '{dest}'."
        target = _kb_target(a)
        return f"Index knowledge folder '{_rel(target, registry.allowed_root)}' into '{dest}'."

    def index_kb(a: dict[str, Any]) -> str:
        kb = get_kb()
        if not str(a.get("path") or "").strip():
            stats = kb.index_all_roots()
        else:
            stats = kb.index_path(_kb_target(a))
        return f"Indexed: {stats['indexed']}, skipped: {stats['skipped']}, removed: {stats['removed']}, entries: {stats['entries']}."

    def search_kb(a: dict[str, Any]) -> str:
        q = str(a.get("query") or "").strip()
        hits = get_kb().search(q, limit=int(a.get("limit", 6))) if q else []
        if not hits:
            return "No matching knowledge entries."
        return "\n".join(
            f"{h['path']}:{h['line_start']}-{h['line_end']} [{h['symbol']}] — {h['snippet']}"
            for h in hits
        )

    def _cloud_payload(a: dict[str, Any]) -> tuple[str, str, str, str, int]:
        from assistant.models.router import redact_secrets, validate_cloud_url
        try:
            host = validate_cloud_url(config.cloud_url)
        except ValueError as exc:
            raise PermissionError(str(exc)) from exc
        model = str(a.get("model") or config.cloud_model).strip()
        red_prompt, np = redact_secrets(str(a.get("prompt") or ""))
        red_ctx, nc = redact_secrets(str(a.get("context") or ""))
        redactions = max(int(a.get("redactions") or 0), np + nc)
        return host, model, red_prompt, red_ctx, redactions

    def preview_cloud(a: dict[str, Any]) -> str:
        from assistant.models.router import format_cloud_preview
        host, model, red_prompt, red_ctx, redactions = _cloud_payload(a)
        shown = f"{red_ctx}\n{red_prompt}".strip() if red_ctx else red_prompt
        return format_cloud_preview(host, model, shown, redactions)

    def run_cloud(a: dict[str, Any]) -> str:
        from assistant.models.router import CloudClient
        _host, model, red_prompt, red_ctx, _n = _cloud_payload(a)
        msgs = ([{"role": "system", "content": red_ctx}] if red_ctx else []) + [{"role": "user", "content": red_prompt}]
        res = CloudClient(config.cloud_url, config.cloud_api_key, model).chat(msgs, model=model)
        if not res.ok:
            raise RuntimeError(res.error or "cloud error")
        return res.content

    def preview_handoff(a: dict[str, Any]) -> str:
        from assistant.models.router import redact_secrets
        task, n = redact_secrets(str(a.get("task") or "").strip() or "General handoff")
        rel = _rel(config.context_pack, registry.allowed_root)
        return f"Write redacted handoff pack to '{rel}' | Task: {task[:100]} | redacted: {n}"

    def run_handoff(a: dict[str, Any]) -> str:
        from assistant.models.router import redact_secrets
        target = registry.safe_path(config.context_pack)
        rel = _rel(target, registry.allowed_root)
        task = str(a.get("task") or "").strip() or "General handoff"
        git_info = _git_status(registry.allowed_root)
        kb_info = search_kb({"query": task, "limit": 6}) if config.knowledge_db_path.is_file() else "(knowledge.db not indexed yet)"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw_body = (
            f"# Antigravity Handoff Pack\n\n- **Generated (UTC):** {ts}\n- **Task:** {task}\n\n"
            f"## Git Status\n\n```text\n{git_info}\n```\n\n"
            f"## Relevant Knowledge Hits\n\n{kb_info}\n\n"
            f"## Suggested Next Step\n\nRun Antigravity (`agy`) with this pack as context.\n"
        )
        body, n = redact_secrets(raw_body)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = body.encode("utf-8")
        target.write_bytes(raw)
        return f"Wrote redacted handoff pack '{rel}' ({len(raw)} bytes, redacted: {n}).\nNext: agy \"Read {rel} and execute the task described inside.\""

    registry.register("system_status", LEVEL_READ_ONLY, lambda _a: _system_status(config), "Report RAM, disk, and GPU status.")
    registry.register("git_status", LEVEL_READ_ONLY, git_status_tool, "Report git branch, status, and diff stat for an approved root.")
    registry.register("find_files", LEVEL_READ_ONLY, lambda a: _find_files(registry, a), "Search filenames and small UTF-8 text files.")
    registry.register("build_context_pack", LEVEL_CONFIRM_WRITE, lambda a: _build_pack(registry, config, a), "Write a Markdown context pack.", preview=lambda a: (p := _pack_params(registry, config, a)) and f"Write context pack to '{p[1]}' | Goal: {p[2]} | Sections: workspace files, git status, system status.")
    registry.register("save_note", LEVEL_CONFIRM_WRITE, save_note, "Save a dated Markdown note under data/notes/.", preview=preview_note)
    registry.register("recall_memory", LEVEL_READ_ONLY, recall, "Search saved long-term memories.")
    registry.register("save_memory", LEVEL_CONFIRM_WRITE, save, "Save a long-term memory entry.", preview=preview_save)
    registry.register("delete_memory", LEVEL_CONFIRM_WRITE, delete, "Delete a long-term memory entry by ID.", preview=preview_delete)
    registry.register("delete_lesson", LEVEL_CONFIRM_WRITE, delete_lesson, "Soft-delete a learned lesson (tombstone).", preview=preview_delete_lesson)
    registry.register("delete_filler", LEVEL_CONFIRM_WRITE, delete_filler, "Soft-delete a thinking filler (tombstone).", preview=preview_delete_filler)
    registry.register("index_knowledge", LEVEL_CONFIRM_WRITE, index_kb, "Index approved folder into local FTS5 knowledge DB.", preview=preview_index)
    def summon_ent(a: dict[str, Any]) -> str:
        eng = get_life()
        ent_name = str(a.get("entity") or a.get("entity_id") or "").strip().lower()
        mode = str(a.get("mode") or "switch").strip().lower()
        if not ent_name:
            raise ValueError("Provide an entity name (aria, paladin, mochi).")
        res = eng.summon_entity(ent_name, switch_world=(mode != "portal"))
        snap = res["life"]
        return f"{'Brought' if mode == 'portal' else 'Switched to'} {ent_name.title()} at {snap['place_label']}."

    def dismiss_ent(a: dict[str, Any]) -> str:
        eng = get_life()
        ent_name = str(a.get("entity") or a.get("entity_id") or "").strip().lower()
        if not ent_name:
            raise ValueError("Provide an entity name to dismiss.")
        eng.portal_dismiss(ent_name)
        return f"Sent {ent_name.title()} back."

    registry.register("search_knowledge", LEVEL_READ_ONLY, search_kb, "Search indexed local project knowledge.")
    registry.register("move_place", LEVEL_READ_ONLY, move_place, "Move Aria to another place (auto, home, garden, beach, lab) or object anchor.")
    registry.register("summon_entity", LEVEL_READ_ONLY, summon_ent, "Switch speaker to another entity or bring them via portal.")
    registry.register("dismiss_entity", LEVEL_READ_ONLY, dismiss_ent, "Dismiss a visiting portal entity back home.")
    registry.register("cloud_chat", LEVEL_CONFIRM_WRITE, run_cloud, "Send redacted prompt to configured cloud model.", preview=preview_cloud)
    registry.register("create_handoff_pack", LEVEL_CONFIRM_WRITE, run_handoff, "Write redacted data/context_pack.md for Antigravity handoff.", preview=preview_handoff)
    from assistant.actions.desktop import register_desktop_tools
    register_desktop_tools(registry, config, get_mem)
    from assistant.actions.custom_tools import register_custom_tools
    register_custom_tools(registry, config)


def get_mcp_manager(config: Config) -> Any:
    """Return a feature-flagged McpToolManager configured from Config."""
    from assistant.actions.mcp_client import McpToolManager
    return McpToolManager.from_config(config)
