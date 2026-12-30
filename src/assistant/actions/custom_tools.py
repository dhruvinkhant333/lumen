"""Safe drop-in custom tool manifest loader (pure stdlib, shell=False)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from assistant.config import Config
from assistant.models.router import redact_secrets
from assistant.permissions.registry import ALLOWED_LEVELS, PermissionRegistry

_NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
_MAX_DESC_CHARS, _MAX_OUTPUT_CHARS = 160, 4000
_DEFAULT_TIMEOUT_S, _MIN_TIMEOUT_S, _MAX_TIMEOUT_S = 8, 1, 15

BUILTIN_TOOL_NAMES = frozenset({
    "system_status", "git_status", "find_files", "build_context_pack", "save_note",
    "recall_memory", "save_memory", "delete_memory", "delete_lesson", "delete_filler",
    "index_knowledge", "search_knowledge", "move_place", "summon_entity", "dismiss_entity",
    "cloud_chat", "create_handoff_pack", "open_app", "open_url", "set_reminder",
    "list_reminders", "cancel_reminder", "screen_vision", "build_handoff_pack",
})
_BLOCKED_BINS = frozenset({"sudo", "rm", "dd", "mkfs"})
_SHELL_BINS = frozenset({
    "sh", "bash", "zsh", "dash", "ash", "ksh", "fish", "csh", "tcsh", "cmd", "powershell", "pwsh",
})


def _is_dash_c(token: str) -> bool:
    low = token.lower()
    if low in {"-c", "/c", "-command", "--command"}:
        return True
    return len(low) >= 2 and low.startswith("-") and not low.startswith("--") and "c" in low[1:]


def _is_blocked_bin(exe: str) -> bool:
    return exe in _BLOCKED_BINS or exe.startswith("mkfs.")


def _validate_command(raw_cmd: Any) -> tuple[list[str] | None, str]:
    if not isinstance(raw_cmd, list) or not raw_cmd:
        return None, "command must be a non-empty list of argv strings"
    if any(not isinstance(x, str) or not x.strip() or "\x00" in x for x in raw_cmd):
        return None, "command entries must be non-empty strings without null bytes"
    argv = list(raw_cmd)
    exe, tail = Path(argv[0]).name.lower(), argv[1:]
    if exe == "env":
        for idx, arg in enumerate(tail):
            if arg.startswith("-") or "=" in arg:
                continue
            exe, tail = Path(arg).name.lower(), tail[idx + 1 :]
            break
    if _is_blocked_bin(exe):
        return None, f"blocked executable '{exe}'"
    if exe in _SHELL_BINS:
        for arg in tail:
            if arg == "--":
                break
            if _is_dash_c(arg):
                return None, f"shell interpreter '{exe}' with -c is not allowed"
    return argv, ""


def _clamp_timeout(raw: Any) -> tuple[int | None, str]:
    if raw is None:
        return _DEFAULT_TIMEOUT_S, ""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, "timeout_s must be a number"
    return max(_MIN_TIMEOUT_S, min(_MAX_TIMEOUT_S, int(round(raw)))), ""


def validate_manifest(data: Any, *, reserved_names: set[str] | frozenset[str] = ()) -> tuple[dict[str, Any] | None, str]:
    """Validate one parsed custom tool manifest dict."""
    if not isinstance(data, dict):
        return None, "manifest must be a JSON object"
    name, desc, level = data.get("name"), data.get("description"), data.get("level")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        return None, "name must match [A-Za-z0-9_]{1,64}"
    if name in BUILTIN_TOOL_NAMES or name in reserved_names:
        return None, f"name '{name}' collides with an existing tool"
    if not isinstance(desc, str) or not desc.strip() or len(desc.strip()) > _MAX_DESC_CHARS:
        return None, f"description must be a non-empty string <= {_MAX_DESC_CHARS} chars"
    if not isinstance(level, str) or level not in ALLOWED_LEVELS:
        return None, "level must be 'read_only' or 'confirm_write'"
    argv, cmd_err = _validate_command(data.get("command"))
    if argv is None:
        return None, cmd_err
    timeout_s, t_err = _clamp_timeout(data.get("timeout_s"))
    if timeout_s is None:
        return None, t_err
    return {"name": name, "description": desc.strip(), "command": argv, "level": level, "timeout_s": timeout_s}, ""


def load_custom_tools(data_dir: Path, *, reserved_names: set[str] | frozenset[str] = ()) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate optional manifests from data_dir/custom_tools/*.json."""
    tools_dir = Path(data_dir) / "custom_tools"
    if not tools_dir.is_dir():
        return [], []
    valid: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen: set[str] = set(BUILTIN_TOOL_NAMES) | set(reserved_names)
    for manifest_path in sorted(tools_dir.glob("*.json")):
        if not manifest_path.is_file() or manifest_path.is_symlink():
            warnings.append(f"{manifest_path.name}: skipped non-regular file")
            continue
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"{manifest_path.name}: invalid JSON ({exc})")
            continue
        spec, err = validate_manifest(parsed, reserved_names=seen)
        if spec is None:
            warnings.append(f"{manifest_path.name}: {err}")
            continue
        seen.add(spec["name"])
        valid.append(spec)
    return valid, warnings


def _make_handler(spec: dict[str, Any], workspace_root: Path):
    cmd, timeout_s = list(spec["command"]), int(spec["timeout_s"])

    def _run(_args: dict[str, Any]) -> str:
        try:
            proc = subprocess.run(
                cmd, cwd=str(workspace_root), shell=False,
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Custom tool timed out after {timeout_s}s.") from exc
        except OSError as exc:
            raise RuntimeError(f"Failed to run custom tool: {exc}") from exc
        out, _ = redact_secrets((proc.stdout or "").strip())
        err, _ = redact_secrets((proc.stderr or "").strip())
        if proc.returncode != 0:
            raise RuntimeError((err or out or f"Exit code {proc.returncode}")[:_MAX_OUTPUT_CHARS])
        text = out or err
        return (text[:_MAX_OUTPUT_CHARS] + "\n... (truncated)") if len(text) > _MAX_OUTPUT_CHARS else (text or "(ok, no output)")

    return _run


def register_custom_tools(registry: PermissionRegistry, config: Config) -> tuple[list[dict[str, Any]], list[str]]:
    """Load valid custom tool manifests and register them on PermissionRegistry."""
    existing = {spec.name for spec in registry.list_tools()}
    specs, warnings = load_custom_tools(config.data_dir, reserved_names=existing)
    for spec in specs:
        cmd_preview = " ".join(spec["command"])
        registry.register(
            spec["name"], spec["level"], _make_handler(spec, config.workspace_root), spec["description"],
            preview=lambda _a, s=spec, cp=cmd_preview: f"Run custom tool '{s['name']}': {cp} (timeout {s['timeout_s']}s)",
        )
    return specs, warnings
