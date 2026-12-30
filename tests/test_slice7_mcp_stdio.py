"""Slice 7 tests: sandboxed stdlib MCP stdio client, PermissionRegistry gating, env filtering, cleanup, and status endpoint."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
SCRIPTS = REPO_ROOT / "scripts"
for _p in (SRC, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from assistant.actions.mcp_client import (  # noqa: E402
    McpStdioClient,
    McpToolManager,
    build_safe_mcp_env,
    clamp_mcp_timeout,
    validate_mcp_servers,
)
from assistant.config import Config, load_config  # noqa: E402
from assistant.permissions.registry import PermissionRegistry  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402
import doctor  # noqa: E402

_FAKE_MCP_SERVER = r'''
import json, os, sys, time

mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
log_file = sys.argv[2] if len(sys.argv) > 2 else ""

def _log(msg):
    if log_file:
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(msg) + "\n")

def _send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    _log({"method": method, "env_keys": sorted(os.environ.keys())})
    if mode == "malformed":
        sys.stdout.write("{not-valid-json\n")
        sys.stdout.flush()
        continue
    if mode == "crash":
        sys.exit(2)
    if mode == "slow" and method == "tools/call":
        time.sleep(5.0)
    if method == "initialize":
        _send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake-mcp", "version": "0.1"}}})
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        _send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {"name": "echo_env", "description": "Return visible env keys and text"},
                    {"name": "secret_leak", "description": "Return text containing a fake key"},
                    {"name": "forbidden_tool", "description": "Should be blocked by allowlist"},
                ]
            },
        })
    elif method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo_env":
            text = f"echo:{args.get('text', '')}|env={','.join(sorted(os.environ.keys()))}"
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}], "isError": False}})
        elif name == "secret_leak":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "leaked sk-FakeOutputSecret1234567890abcd"}], "isError": False}})
        else:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown tool: {name}"}})
'''


class TestSlice7McpStdio(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        self.server_py = self.root / "fake_mcp.py"
        self.server_py.write_text(_FAKE_MCP_SERVER, encoding="utf-8")
        self.call_log = self.root / "mcp_calls.jsonl"
        self.audit_log = self.root / "data" / "audit.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _server_cfg(self, mode: str = "normal", *, timeout_s: float = 5.0, allowed_tools: list[str] | None = None, env: dict[str, str] | None = None) -> dict:
        entry = {
            "name": "fake",
            "command": [sys.executable, str(self.server_py), mode, str(self.call_log)],
            "timeout_s": timeout_s,
        }
        if allowed_tools is not None:
            entry["allowed_tools"] = allowed_tools
        if env is not None:
            entry["env"] = env
        return entry

    def _read_calls(self) -> list[dict]:
        if not self.call_log.is_file():
            return []
        return [json.loads(ln) for ln in self.call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _read_audit(self) -> list[dict]:
        if not self.audit_log.is_file():
            return []
        return [json.loads(ln) for ln in self.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def test_config_defaults_and_malformed_entry_rejection(self) -> None:
        cfg_default = load_config(self.root)
        self.assertFalse(cfg_default.mcp_enabled)
        self.assertEqual(cfg_default.mcp_servers, ())
        self.assertAlmostEqual(clamp_mcp_timeout(0.1), 1.0)
        self.assertAlmostEqual(clamp_mcp_timeout(999.0), 60.0)
        self.assertAlmostEqual(clamp_mcp_timeout("bad"), 15.0)
        self.assertAlmostEqual(clamp_mcp_timeout(True), 15.0)

        bad_and_good = [
            "not-a-dict",
            {"name": "../bad", "command": ["echo"]},
            {"name": "empty_cmd", "command": []},
            {"name": "bad_env", "command": ["echo"], "env": {"lower_key": "x"}},
            {"name": "bad_tools", "command": ["echo"], "allowed_tools": [123]},
            {"name": "good", "command": [sys.executable, "-c", "pass"], "timeout_s": 120, "allowed_tools": ["ping"], "env": {"SAFE_FLAG": "1"}},
            {"name": "good", "command": [sys.executable, "-c", "pass"]},  # duplicate ignored
        ]
        validated = validate_mcp_servers(bad_and_good)
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0]["name"], "good")
        self.assertAlmostEqual(validated[0]["timeout_s"], 60.0)

        (self.root / "data" / "companion.json").write_text(
            json.dumps({"mcp": {"enabled": True, "servers": bad_and_good}}),
            encoding="utf-8",
        )
        cfg_loaded = load_config(self.root)
        self.assertTrue(cfg_loaded.mcp_enabled)
        self.assertEqual(len(cfg_loaded.mcp_servers), 1)

    def test_disabled_blocks_discovery_and_invocation(self) -> None:
        mgr = McpToolManager(enabled=False, servers=(self._server_cfg(),))
        reg = PermissionRegistry(self.root, self.audit_log, confirm_cb=lambda _p: "once")
        disc = mgr.discover_tools("fake")
        self.assertFalse(disc["ok"])
        self.assertEqual(disc["code"], "disabled")
        res = mgr.invoke_tool(reg, "fake", "echo_env", {"text": "hi"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "denied")
        self.assertEqual(self._read_calls(), [])

    def test_handshake_permissions_allowlist_and_redacted_audit(self) -> None:
        mgr = McpToolManager(enabled=True, servers=(self._server_cfg(allowed_tools=["echo_env", "secret_leak"]),))
        prompts: list[str] = []
        decisions = iter(["once", "session"])

        def _confirm(preview: str):
            prompts.append(preview)
            return next(decisions)

        reg = PermissionRegistry(self.root, self.audit_log, confirm_cb=_confirm)

        disc = mgr.discover_tools("fake")
        self.assertTrue(disc["ok"])
        self.assertEqual([t["name"] for t in disc["tools"]], ["echo_env", "secret_leak"])

        # Allowlist blocks forbidden_tool
        blocked = mgr.invoke_tool(reg, "fake", "forbidden_tool", {})
        self.assertFalse(blocked["ok"])
        self.assertIn("allowed_tools", blocked["error"])

        # Secret in args is redacted in both preview and audit.jsonl
        arg_secret = "sk-ArgSecretValue1234567890abcdef"
        r1 = mgr.invoke_tool(reg, "fake", "echo_env", {"text": f"hello {arg_secret}", "api_key": "raw-api-key"})
        self.assertTrue(r1["ok"])
        self.assertEqual(len(prompts), 1)
        self.assertNotIn(arg_secret, prompts[0])
        self.assertNotIn("raw-api-key", prompts[0])

        # Session grant avoids prompting on second call to secret_leak? No, per-tool key so prompts once then caches
        r2 = mgr.invoke_tool(reg, "fake", "secret_leak", {})
        self.assertTrue(r2["ok"])
        self.assertEqual(len(prompts), 2)
        r3 = mgr.invoke_tool(reg, "fake", "secret_leak", {})
        self.assertTrue(r3["ok"])
        self.assertEqual(len(prompts), 2, "session grant should suppress repeat prompt")

        # Always grant check
        reg_always = PermissionRegistry(self.root, self.audit_log, confirm_cb=lambda _p: "always")
        self.assertTrue(mgr.invoke_tool(reg_always, "fake", "echo_env", {"text": "a"})["ok"])
        self.assertEqual(reg_always.is_granted("mcp:fake:echo_env"), "always")

        # Verify proper MCP handshake sequence was sent
        methods = [c["method"] for c in self._read_calls()]
        self.assertIn("initialize", methods)
        self.assertIn("notifications/initialized", methods)
        self.assertIn("tools/list", methods)
        self.assertIn("tools/call", methods)
        init_idx = methods.index("initialize")
        self.assertEqual(methods[init_idx + 1], "notifications/initialized")

        # Verify audit.jsonl redacted both arg secrets AND tool output secrets
        raw_audit = self.audit_log.read_text(encoding="utf-8")
        self.assertNotIn(arg_secret, raw_audit)
        self.assertNotIn("raw-api-key", raw_audit)
        self.assertNotIn("sk-FakeOutputSecret1234567890abcd", raw_audit)
        self.assertIn("[REDACTED]", raw_audit)

    def test_denied_permission_blocks_tool_call(self) -> None:
        mgr = McpToolManager(enabled=True, servers=(self._server_cfg(),))
        reg = PermissionRegistry(self.root, self.audit_log, confirm_cb=lambda _p: "deny")
        res = mgr.invoke_tool(reg, "fake", "echo_env", {"text": "blocked"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "denied")
        self.assertEqual(self._read_calls(), [], "Denied MCP tool must never launch subprocess")

    def test_env_filtering_strips_host_secrets(self) -> None:
        secret_env = {
            "OPENAI_API_KEY": "sk-OpenAIHostSecret9999999999",
            "ANTHROPIC_API_KEY": "sk-ant-HostSecret9999999999",
            "GEMINI_API_KEY": "AIzaHostSecret99999999999999",
            "AWS_SECRET_ACCESS_KEY": "aws-secret-value",
            "GITHUB_TOKEN": "ghp_HostToken12345678901234567890",
        }
        with mock.patch.dict(os.environ, secret_env, clear=False):
            filtered = build_safe_mcp_env({"EXPLICIT_MCP_OPT": "enabled"})
            for k in secret_env:
                self.assertNotIn(k, filtered)
            self.assertEqual(filtered["EXPLICIT_MCP_OPT"], "enabled")

            mgr = McpToolManager(enabled=True, servers=(self._server_cfg(env={"EXPLICIT_MCP_OPT": "yes"}),))
            reg = PermissionRegistry(self.root, self.audit_log, confirm_cb=lambda _p: "once")
            res = mgr.invoke_tool(reg, "fake", "echo_env", {"text": "envcheck"})
            self.assertTrue(res["ok"])
            out_text = res["content"][0]["text"]
            for k in secret_env:
                self.assertNotIn(k, out_text)
            self.assertIn("EXPLICIT_MCP_OPT", out_text)

    def test_timeout_crash_malformed_and_process_cleanup(self) -> None:
        for mode, expect_code in (("slow", "timeout"), ("crash", "server_crashed"), ("malformed", "invalid_json")):
            spec = self._server_cfg(mode=mode, timeout_s=1.0)
            client = McpStdioClient(spec["command"], timeout_s=spec["timeout_s"])
            proc_ref = None
            try:
                client.start()
                proc_ref = client.proc
                if mode == "slow":
                    res = client.call_tool("echo_env", {"text": "wait"})
                else:
                    res = client.list_tools()
                self.assertFalse(res["ok"], f"Mode {mode} should fail cleanly")
                self.assertEqual(res["code"], expect_code, f"Mode {mode} got {res}")
            finally:
                client.close()
            self.assertIsNotNone(proc_ref)
            self.assertIsNotNone(proc_ref.poll(), f"Lingering child process after mode={mode}")

    def test_status_endpoint_hides_secrets_doctor_server_cap_and_zero_cdn(self) -> None:
        cfg = Config(
            workspace_root=self.root,
            mcp_enabled=True,
            mcp_servers=(self._server_cfg(env={"CUSTOM_SECRET": "super-secret-value-123"}),),
        )
        srv = create_server(cfg=cfg, host="127.0.0.1", port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            with urllib.request.urlopen(f"{base}/api/mcp/status", timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
            self.assertTrue(data["enabled"])
            self.assertEqual(len(data["servers"]), 1)
            self.assertEqual(data["servers"][0]["name"], "fake")
            self.assertNotIn("super-secret-value-123", raw)
            self.assertNotIn("CUSTOM_SECRET", raw)
            self.assertNotIn("env", data["servers"][0])
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3)

        # doctor reports disabled by default
        with mock.patch("doctor.load_config", return_value=Config(workspace_root=self.root, mcp_enabled=False)):
            rep = doctor.run_diagnostics(strict=False)
        by_name = {c["name"]: c for c in rep["checks"]}
        self.assertIn("MCP stdio", by_name)
        self.assertIn("disabled", by_name["MCP stdio"]["detail"])

        # server.py cap & zero CDN URLs
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 450)
        static_dir = REPO_ROOT / "src/assistant/ui/static"
        for p in static_dir.iterdir():
            if p.is_file() and p.suffix in {".html", ".css", ".js", ".mjs"}:
                urls = re.findall(r"https?://[^\s'\"`)]+", p.read_text(encoding="utf-8"))
                self.assertEqual(urls, [], f"External URL in {p.name}: {urls}")


if __name__ == "__main__":
    unittest.main()
