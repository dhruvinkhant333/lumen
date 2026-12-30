"""Sandboxed pure-stdlib MCP stdio JSON-RPC 2.0 client and PermissionRegistry wrapper."""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import time
from typing import Any

from assistant.models.router import redact_secrets
from assistant.permissions.registry import (
    DECISION_ALWAYS,
    DECISION_DENY,
    DECISION_SESSION,
    LEVEL_CONFIRM_WRITE,
    PermissionRegistry,
    normalize_decision,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_TIMEOUT_S = 15.0
MIN_MCP_TIMEOUT_S = 1.0
MAX_MCP_TIMEOUT_S = 60.0
MAX_MCP_LINE_BYTES = 1 * 1024 * 1024
_MAX_AUDIT_DETAIL_CHARS = 300

_SAFE_ENV_KEYS: tuple[str, ...] = ("PATH", "HOME", "LANG", "LC_ALL", "TERM")
_SERVER_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_ENV_KEY_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_SECRET_ARG_KEYS = frozenset(
    {"api_key", "cloud_api_key", "authorization", "password", "passwd", "pwd", "secret", "token", "client_secret", "access_key", "private_key"}
)


class _McpError(RuntimeError):
    """Internal structured error raised during MCP stdio framing/RPC."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def clamp_mcp_timeout(raw: Any, default: float = DEFAULT_MCP_TIMEOUT_S) -> float:
    """Clamp per-server MCP timeout safely to [1.0, 60.0] seconds."""
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val != val:  # NaN guard
        return default
    return round(max(MIN_MCP_TIMEOUT_S, min(MAX_MCP_TIMEOUT_S, val)), 2)


def validate_mcp_server(raw: Any) -> dict[str, Any] | None:
    """Validate one MCP stdio server config entry; return None if malformed."""
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not _SERVER_SLUG_RE.match(name.strip().lower()):
        return None
    slug = name.strip().lower()
    raw_cmd = raw.get("command")
    if not isinstance(raw_cmd, list) or not raw_cmd:
        return None
    if any(not isinstance(tok, str) or not tok.strip() or "\x00" in tok for tok in raw_cmd):
        return None
    command = [tok for tok in raw_cmd]
    args: list[str] = []
    if raw.get("args") is not None:
        raw_args = raw.get("args")
        if not isinstance(raw_args, list) or any(not isinstance(tok, str) or "\x00" in tok for tok in raw_args):
            return None
        args = list(raw_args)
    allowed_tools: list[str] | None = None
    if raw.get("allowed_tools") is not None:
        raw_tools = raw.get("allowed_tools")
        if not isinstance(raw_tools, list):
            return None
        cleaned_tools = [t.strip() for t in raw_tools if isinstance(t, str) and _TOOL_NAME_RE.match(t.strip())]
        if len(cleaned_tools) != len(raw_tools):
            return None
        allowed_tools = list(dict.fromkeys(cleaned_tools))
    env_map: dict[str, str] = {}
    if raw.get("env") is not None:
        raw_env = raw.get("env")
        if not isinstance(raw_env, dict):
            return None
        for k, v in raw_env.items():
            if not isinstance(k, str) or not _ENV_KEY_RE.match(k) or not isinstance(v, str) or not v or "\x00" in v:
                return None
            env_map[k] = v
    return {
        "name": slug,
        "command": command,
        "args": args,
        "timeout_s": clamp_mcp_timeout(raw.get("timeout_s")),
        "allowed_tools": allowed_tools,
        "env": env_map,
    }


def validate_mcp_servers(raw: Any) -> tuple[dict[str, Any], ...]:
    """Validate a list/tuple of MCP server definitions, skipping malformed/duplicate entries."""
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        valid = validate_mcp_server(item)
        if valid is None or valid["name"] in seen:
            continue
        seen.add(valid["name"])
        out.append(valid)
    return tuple(out)


def build_safe_mcp_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return minimal POSIX env plus explicitly whitelisted per-server vars (strips host secrets)."""
    safe: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            safe[key] = val
    if extra_env:
        for key, val in extra_env.items():
            if isinstance(key, str) and _ENV_KEY_RE.match(key) and isinstance(val, str) and "\x00" not in val:
                safe[key] = val
    return safe


def _redact_obj(value: Any) -> Any:
    """Recursively redact secrets in args/results before previewing or audit logging."""
    if isinstance(value, str):
        return redact_secrets(value)[0]
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if str(k).lower() in _SECRET_ARG_KEYS else _redact_obj(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_obj(item) for item in value]
    return value


def _safe_detail(value: Any, limit: int = _MAX_AUDIT_DETAIL_CHARS) -> str:
    try:
        raw = value if isinstance(value, str) else json.dumps(_redact_obj(value), default=str)
    except (TypeError, ValueError):
        raw = str(value)
    cleaned = redact_secrets(raw)[0].replace("\n", " ").strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


class McpStdioClient:
    """Minimal stdlib JSON-RPC 2.0 client over MCP newline-delimited stdio."""

    def __init__(
        self,
        command: list[str],
        *,
        args: list[str] | None = None,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        env: dict[str, str] | None = None,
        max_line_bytes: int = MAX_MCP_LINE_BYTES,
    ) -> None:
        self.argv = [*command, *(args or [])]
        self.timeout_s = clamp_mcp_timeout(timeout_s)
        self.env = build_safe_mcp_env(env)
        self.max_line_bytes = max(1024, int(max_line_bytes))
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()
        self._next_id = 1
        self._initialized = False

    def __enter__(self) -> McpStdioClient:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def start(self) -> None:
        if self.proc is not None:
            return
        if not self.argv:
            raise _McpError("bad_command", "MCP command argv is empty.")
        self.proc = subprocess.Popen(
            self.argv,
            shell=False,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.env,
            bufsize=0,
        )

    def close(self) -> None:
        """Guarantee child process cleanup (stdin close -> terminate -> wait -> kill)."""
        proc = self.proc
        self.proc = None
        self._initialized = False
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass

    def _send_json(self, payload: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise _McpError("not_started", "MCP process is not running.")
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise _McpError("server_closed", f"Failed writing to MCP server: {exc}") from exc

    def _read_json_line(self, deadline: float) -> dict[str, Any]:
        if self.proc is None or self.proc.stdout is None:
            raise _McpError("not_started", "MCP process is not running.")
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                if nl > self.max_line_bytes:
                    raise _McpError("payload_too_large", f"MCP response exceeded {self.max_line_bytes} bytes.")
                line = bytes(self._buf[:nl]).strip()
                del self._buf[: nl + 1]
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise _McpError("invalid_json", f"Malformed JSON from MCP server: {exc}") from exc
                if not isinstance(msg, dict):
                    raise _McpError("invalid_json", "MCP JSON-RPC message must be an object.")
                return msg
            if len(self._buf) > self.max_line_bytes:
                raise _McpError("payload_too_large", f"MCP response exceeded {self.max_line_bytes} bytes.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _McpError("timeout", f"MCP server timed out after {self.timeout_s:.1f}s.")
            try:
                ready, _w, _e = select.select([fd], [], [], remaining)
            except (OSError, ValueError) as exc:
                raise _McpError("server_closed", f"MCP stdout error: {exc}") from exc
            if not ready:
                raise _McpError("timeout", f"MCP server timed out after {self.timeout_s:.1f}s.")
            try:
                chunk = os.read(fd, 65536)
            except OSError as exc:
                raise _McpError("server_closed", f"MCP stdout read error: {exc}") from exc
            if not chunk:
                rc = self.proc.poll()
                raise _McpError("server_crashed", f"MCP server closed stdout (exit={rc}).")
            self._buf.extend(chunk)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send_json(msg)
        deadline = time.monotonic() + self.timeout_s
        while True:
            resp = self._read_json_line(deadline)
            if "id" not in resp:
                continue  # ignore server notifications
            if resp.get("id") != req_id:
                continue
            if "error" in resp:
                err = resp.get("error")
                detail = err.get("message") if isinstance(err, dict) else str(err)
                raise _McpError("rpc_error", str(detail or "MCP RPC error"))
            result = resp.get("result")
            return result if isinstance(result, dict) else {"value": result}

    def initialize(self) -> dict[str, Any]:
        """Run MCP initialize handshake and send notifications/initialized."""
        if self.proc is None:
            self.start()
        result = self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "lumen-companion", "version": "1.1.0"},
            },
        )
        self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True
        return result

    def list_tools(self) -> dict[str, Any]:
        try:
            if not self._initialized:
                self.initialize()
            res = self._request("tools/list", {})
            raw_tools = res.get("tools")
            tools = raw_tools if isinstance(raw_tools, list) else []
            return {"ok": True, "tools": tools}
        except _McpError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        except OSError as exc:
            return {"ok": False, "code": "spawn_error", "error": str(exc)}

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            if not self._initialized:
                self.initialize()
            res = self._request("tools/call", {"name": tool_name, "arguments": arguments or {}})
            return {
                "ok": not bool(res.get("isError")),
                "content": res.get("content", []),
                "is_error": bool(res.get("isError")),
                "raw": res,
            }
        except _McpError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        except OSError as exc:
            return {"ok": False, "code": "spawn_error", "error": str(exc)}


class McpToolManager:
    """Feature-flagged manager enforcing allowlists, PermissionRegistry, and redacted audits."""

    def __init__(self, *, enabled: bool = False, servers: tuple[dict[str, Any], ...] | list[dict[str, Any]] = ()) -> None:
        self.enabled = bool(enabled)
        self._servers = {s["name"]: s for s in validate_mcp_servers(servers)}

    @classmethod
    def from_config(cls, cfg: Any) -> McpToolManager:
        return cls(
            enabled=bool(getattr(cfg, "mcp_enabled", False)),
            servers=getattr(cfg, "mcp_servers", ()),
        )

    def list_configured_servers(self) -> list[dict[str, Any]]:
        """Return public server metadata only (never exposes env vars or secrets)."""
        return [
            {
                "name": s["name"],
                "allowed_tools": list(s["allowed_tools"]) if s["allowed_tools"] is not None else None,
                "timeout_s": s["timeout_s"],
            }
            for s in self._servers.values()
        ]

    def status_payload(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "servers": self.list_configured_servers()}

    def _get_server(self, server_name: str) -> tuple[dict[str, Any] | None, str]:
        if not self.enabled:
            return None, "MCP integration is disabled (set mcp.enabled=true to opt in)."
        slug = str(server_name or "").strip().lower()
        spec = self._servers.get(slug)
        if spec is None:
            return None, f"MCP server '{server_name}' is not configured."
        return spec, ""

    def discover_tools(self, server_name: str) -> dict[str, Any]:
        spec, err = self._get_server(server_name)
        if spec is None:
            return {"ok": False, "code": "disabled" if not self.enabled else "unknown_server", "error": err, "tools": []}
        try:
            with McpStdioClient(spec["command"], args=spec["args"], timeout_s=spec["timeout_s"], env=spec["env"]) as client:
                res = client.list_tools()
        except (_McpError, OSError) as exc:
            return {"ok": False, "code": getattr(exc, "code", "spawn_error"), "error": str(exc), "tools": []}
        if not res.get("ok"):
            return {"ok": False, "code": res.get("code", "error"), "error": res.get("error", "list_tools failed"), "tools": []}
        allow = spec["allowed_tools"]
        tools = [
            t for t in (res.get("tools") or [])
            if isinstance(t, dict) and (allow is None or t.get("name") in allow)
        ]
        return {"ok": True, "server": spec["name"], "tools": tools}

    def invoke_tool(
        self,
        registry: PermissionRegistry,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one allowlisted MCP tool behind PermissionRegistry with fully redacted audit logging."""
        call_args = dict(arguments) if isinstance(arguments, dict) else {}
        red_args = _redact_obj(call_args)
        spec, err = self._get_server(server_name)
        tool_key = f"mcp:{str(server_name or '').strip().lower()}:{str(tool_name or '').strip()}"
        if spec is None:
            registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, "blocked", "denied", _safe_detail(err))
            return {"ok": False, "status": "denied", "tool": tool_key, "error": err}
        clean_tool = str(tool_name or "").strip()
        if not _TOOL_NAME_RE.match(clean_tool):
            msg = f"Invalid MCP tool name: '{tool_name}'."
            registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, "blocked", "denied", msg)
            return {"ok": False, "status": "denied", "tool": tool_key, "error": msg}
        if spec["allowed_tools"] is not None and clean_tool not in spec["allowed_tools"]:
            msg = f"MCP tool '{clean_tool}' is not in allowed_tools for server '{spec['name']}'."
            registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, "blocked", "denied", msg)
            return {"ok": False, "status": "denied", "tool": tool_key, "error": msg}

        preview = f"Run MCP tool '{tool_key}' with args: {json.dumps(red_args, default=str)[:240]}"
        grant_tier = registry.is_granted(tool_key)
        if grant_tier == DECISION_SESSION:
            audit_decision = "allowed_session"
        elif grant_tier == DECISION_ALWAYS:
            audit_decision = "allowed_always"
        else:
            cb = registry.confirm_cb
            raw_dec = cb(preview) if cb is not None else False
            decision = normalize_decision(raw_dec)
            if decision == DECISION_DENY:
                registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, "denied", "cancelled", _safe_detail(preview))
                return {"ok": False, "status": "denied", "tool": tool_key, "error": "Confirmation denied or unavailable."}
            if decision == DECISION_SESSION:
                registry.grant(tool_key, DECISION_SESSION)
                audit_decision = "allowed_session"
            elif decision == DECISION_ALWAYS:
                registry.grant(tool_key, DECISION_ALWAYS)
                audit_decision = "allowed_always"
            elif raw_dec is True:
                audit_decision = "allowed"
            else:
                audit_decision = "allowed_once"

        try:
            with McpStdioClient(spec["command"], args=spec["args"], timeout_s=spec["timeout_s"], env=spec["env"]) as client:
                res = client.call_tool(clean_tool, call_args)
        except (_McpError, OSError) as exc:
            res = {"ok": False, "code": getattr(exc, "code", "spawn_error"), "error": str(exc), "content": []}
        if not res.get("ok"):
            detail = _safe_detail(res.get("error") or res.get("content") or "MCP tool error")
            registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, audit_decision, "error", detail)
            return {
                "ok": False,
                "status": "error",
                "tool": tool_key,
                "code": res.get("code", "tool_error"),
                "error": redact_secrets(str(res.get("error") or "MCP tool returned error."))[0],
                "content": res.get("content", []),
            }
        detail = _safe_detail(res.get("content", []))
        registry.log_audit(tool_key, LEVEL_CONFIRM_WRITE, red_args, audit_decision, "ok", detail)
        return {
            "ok": True,
            "status": "ok",
            "tool": tool_key,
            "content": res.get("content", []),
        }
