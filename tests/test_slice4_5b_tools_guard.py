"""Slice 4.5B tests: native Ollama tools, PendingActionState, and TruthGuard."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.actions.action_guard import (  # noqa: E402
    PendingActionState,
    TRUTH_GUARD_FALLBACK_REPLY,
    TruthGuard,
    build_ollama_tool_schemas,
    parse_future_minutes,
)
from assistant.actions.tools import register_default_tools  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.models.ollama_client import OllamaClient, OllamaResult  # noqa: E402
from assistant.permissions.registry import PermissionRegistry  # noqa: E402
from assistant.ui.server import UIBridge  # noqa: E402


class _FakeHTTPResp(io.BytesIO):
    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


class _ScriptedClient:
    """Mock Ollama client recording messages and tools passed to chat_stream()."""

    def __init__(self, responses: list[OllamaResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat_stream(self, messages, think=False, on_token=None, on_thinking=None, tools=None, **_kw) -> OllamaResult:
        self.calls.append({"messages": [dict(m) for m in messages], "think": think, "tools": tools})
        res = self._responses.pop(0) if self._responses else OllamaResult(ok=True, content="Okay.")
        if on_token is not None and res.content:
            on_token(res.content)
        return res

    def chat(self, messages, **_kw) -> OllamaResult:
        return OllamaResult(ok=True, content='{"speak_mode":"none","camera":"keep","move_place":"","move_anchor":"","say_text":"","clean_prompt":""}')


class Slice45BToolsGuardTests(unittest.TestCase):
    def test_ollama_client_forwards_tools_and_parses_dict_and_json_args(self) -> None:
        cli = OllamaClient(endpoint="http://127.0.0.1:11434", model="qwen3.5:4b", keep_alive="5m")
        sample_tools = [{"type": "function", "function": {"name": "set_reminder", "description": "Set reminder", "parameters": {"type": "object", "properties": {}}}}]
        seen_payloads: list[dict] = []

        def fake_urlopen(req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            if payload.get("stream"):
                ndjson = "\n".join([
                    json.dumps({
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_1",
                                "function": {"name": "set_reminder", "arguments": '{"label": "Standup", "minutes": 30}'},
                            }],
                        },
                        "done": False,
                    }),
                    json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
                ]) + "\n"
                return _FakeHTTPResp(ndjson.encode("utf-8"))
            if not payload.get("tools"):
                return _FakeHTTPResp(json.dumps({
                    "message": {"role": "assistant", "content": "Hey!"},
                    "done": True,
                }).encode("utf-8"))
            return _FakeHTTPResp(json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_2",
                        "function": {"name": "save_note", "arguments": {"title": "Todo", "content": "Ship 4.5B"}},
                    }],
                },
                "done": True,
            }).encode("utf-8"))

        with mock.patch("assistant.models.ollama_client.urlopen", side_effect=fake_urlopen):
            res_chat = cli.chat([{"role": "user", "content": "save a note"}], tools=sample_tools)
            res_stream = cli.chat_stream([{"role": "user", "content": "remind me"}], tools=sample_tools)
            res_plain = cli.chat([{"role": "user", "content": "hi"}])

        self.assertTrue(res_chat.ok)
        self.assertEqual(res_chat.tool_calls, [{"name": "save_note", "arguments": {"title": "Todo", "content": "Ship 4.5B"}, "id": "call_2"}])
        self.assertEqual(seen_payloads[0]["tools"], sample_tools)

        self.assertTrue(res_stream.ok)
        self.assertEqual(res_stream.tool_calls, [{"name": "set_reminder", "arguments": {"label": "Standup", "minutes": 30}, "id": "call_1"}])
        self.assertEqual(seen_payloads[1]["tools"], sample_tools)

        self.assertTrue(res_plain.ok)
        self.assertEqual(res_plain.tool_calls, [])
        self.assertNotIn("tools", seen_payloads[2])

    def test_build_ollama_tool_schemas_matches_registered_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            reg = PermissionRegistry(cfg.workspace_root, cfg.audit_log)
            register_default_tools(reg, cfg)
            schemas = build_ollama_tool_schemas(reg)
            names = {s["function"]["name"] for s in schemas}
            self.assertIn("set_reminder", names)
            self.assertIn("save_note", names)
            self.assertIn("save_memory", names)
            self.assertIn("search_knowledge", names)
            rem = next(s for s in schemas if s["function"]["name"] == "set_reminder")
            self.assertEqual(set(rem["function"]["parameters"]["required"]), {"label", "minutes"})

    def test_two_turn_reminder_slot_flow_and_permission_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            client = _ScriptedClient([
                OllamaResult(ok=True, content="Yesterday is in the past — what future time should I set that meeting reminder for?"),
                OllamaResult(
                    ok=True,
                    content="",
                    tool_calls=[{"name": "set_reminder", "arguments": {"label": "meeting", "minutes": 60}}],
                ),
                OllamaResult(ok=True, content="Queued and set your meeting reminder for 60 minutes from now."),
            ])
            bridge = UIBridge(cfg, client=client)
            events: list[tuple[str, dict]] = []
            try:
                with mock.patch.object(bridge, "confirm", return_value="once") as confirm_mock:
                    bridge.run_chat("Yesterday I have a meeting, set reminder", "off", lambda e, d: events.append((e, d)))
                    turn1_msgs = client.calls[0]["messages"]
                    self.assertTrue(client.calls[0]["tools"])
                    self.assertIn("past date", turn1_msgs[-2]["content"].lower())

                    bridge.run_chat("tomorrow at 10 am", "off", lambda e, d: events.append((e, d)))
                    turn2_msgs = client.calls[1]["messages"]
                    # KV prefix-cache invariant: msgs[0] stays byte-identical across turns.
                    self.assertEqual(turn1_msgs[0]["content"], turn2_msgs[0]["content"])
                    self.assertIn("Pending reminder slot", turn2_msgs[-2]["content"])
                    self.assertIn("tomorrow at 10 am", turn2_msgs[-2]["content"])
                    self.assertIn("Current exact local date and time:", turn2_msgs[-2]["content"])
                    self.assertTrue(client.calls[1]["tools"])
                    confirm_mock.assert_called()

                # Slot cleared once set_reminder is invoked.
                self.assertIsNone(bridge._pending_actions.get(bridge._current_session_id()))
                # Audit log captured the permission-gated write tool call.
                audit_lines = [json.loads(ln) for ln in cfg.audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertTrue(any(row.get("tool") == "set_reminder" and row.get("outcome") == "ok" for row in audit_lines))
            finally:
                bridge.scheduler.stop()
                bridge.task_center.shutdown(wait=False)

    def test_truth_guard_unit_checks_and_no_false_positives(self) -> None:
        self.assertTrue(TruthGuard.check("Setting it for tomorrow at 10am!", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("I saved your note about DBMS.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("I saved that to memory.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("Deleted the memory for you.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("I found a file in your repo matching that.", tool_called=False, has_kb_hits=False).blocked)

        # Must NOT false-positive on normal/negated/executed/KB-grounded replies.
        self.assertFalse(TruthGuard.check("I'm done with my DBMS assignment.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("That task is completed with success.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("I haven't saved your note yet.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("I didn't set the reminder because the time is in the past.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("Setting it for tomorrow at 10am!", tool_called=True, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("I found a file matching your query.", tool_called=False, has_kb_hits=True).blocked)

    def test_truth_guard_retries_once_then_falls_back_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            client = _ScriptedClient([
                OllamaResult(ok=True, content="Setting it for tomorrow at 10am!"),
                OllamaResult(ok=True, content="Setting it for tomorrow at 10am!"),
            ])
            bridge = UIBridge(cfg, client=client)
            events: list[tuple[str, dict]] = []
            try:
                bridge.run_chat("Set a reminder for my lab", "off", lambda e, d: events.append((e, d)))
                # Exactly 1 initial + 1 targeted retry (never loops).
                self.assertEqual(len(client.calls), 2)
                self.assertEqual(client.calls[0]["messages"][0]["content"], client.calls[1]["messages"][0]["content"])
                self.assertIn("did not call any tool", client.calls[1]["messages"][-2]["content"].lower())
                done_ev = next(d for e, d in reversed(events) if e == "done")
                self.assertEqual(done_ev["reply"], TRUTH_GUARD_FALLBACK_REPLY)
                tok_text = "".join(d.get("text", "") for e, d in events if e == "token")
                self.assertEqual(tok_text, TRUTH_GUARD_FALLBACK_REPLY)
            finally:
                bridge.scheduler.stop()
                bridge.task_center.shutdown(wait=False)

    def test_pending_action_state_ttl_and_cancel(self) -> None:
        st = PendingActionState(ttl_s=300.0)
        slot = st.observe_user_turn("s1", "Remind me about my dentist appointment", now=100.0)
        self.assertIsNotNone(slot)
        self.assertEqual(slot["action"], "set_reminder")
        # Before TTL expires: still present.
        self.assertIsNotNone(st.get("s1", now=399.0))
        # After TTL expires: evicted.
        self.assertIsNone(st.get("s1", now=401.0))

        # Explicit cancellation clears slot.
        st.observe_user_turn("s2", "Set a reminder for laundry", now=10.0)
        self.assertIsNotNone(st.get("s2", now=11.0))
        self.assertIsNone(st.observe_user_turn("s2", "never mind", now=12.0))
        self.assertIsNone(st.get("s2", now=13.0))

        # server.py stays <= 450 lines.
        server_lines = (SRC_DIR / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(server_lines), 450)

    def test_parse_future_minutes_variants_and_past_rejection(self) -> None:
        base = datetime(2026, 12, 30, 21, 0, 0)
        self.assertEqual(parse_future_minutes("in 15 minutes", now=base), 15)
        self.assertEqual(parse_future_minutes("in 2 hours", now=base), 120)
        # 2026-12-30 21:00 -> 2026-12-31 10:00 = 13 hours = 780 minutes
        self.assertEqual(parse_future_minutes("tomorrow at 10 am", now=base), 780)
        self.assertEqual(parse_future_minutes("tomorrow morning at 10", now=base), 780)
        # 2026-12-30 21:00 -> 2026-12-30 21:30 = 30 minutes
        self.assertEqual(parse_future_minutes("today at 9:30 pm", now=base), 30)
        # Bare "at 10 am" after 21:00 rolls to next upcoming 10:00 (tomorrow = 780 min)
        self.assertEqual(parse_future_minutes("at 10 am", now=base), 780)
        # Past dates must return None
        self.assertIsNone(parse_future_minutes("yesterday", now=base))
        self.assertIsNone(parse_future_minutes("yesterday at 10 am", now=base))

    def test_failed_set_reminder_preserves_slot_and_injects_exact_minutes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            client = _ScriptedClient([
                # Turn 1: model emits an invalid past/negative minutes call -> tool fails validation!
                OllamaResult(ok=True, content="", tool_calls=[{"name": "set_reminder", "arguments": {"label": "meeting", "minutes": -60}}]),
                # Turn 1 post-tool reply (also includes raw [deadpan] tag!)
                OllamaResult(ok=True, content="[deadpan] I couldn't set a reminder in the past — what future time works?"),
                # Turn 2: model receives exact computed minutes and calls set_reminder validly.
                OllamaResult(ok=True, content="", tool_calls=[{"name": "set_reminder", "arguments": {"label": "meeting", "minutes": 780}}]),
                # Turn 2 post-tool reply
                OllamaResult(ok=True, content="All set — meeting reminder queued for tomorrow at 10 am."),
            ])
            bridge = UIBridge(cfg, client=client)
            events: list[tuple[str, dict]] = []
            try:
                with mock.patch.object(bridge, "confirm", return_value="once"):
                    bridge.run_chat("Yesterday I have a meeting, set reminder", "off", lambda e, d: events.append((e, d)))
                    # Turn 1 failed set_reminder MUST keep the slot active!
                    sid = bridge._current_session_id()
                    self.assertIsNotNone(bridge._pending_actions.get(sid))
                    # Raw [deadpan] tag MUST NOT leak in emitted token events!
                    t1_tokens = "".join(d.get("text", "") for e, d in events if e == "token")
                    self.assertNotIn("[deadpan]", t1_tokens)

                    bridge.run_chat("tomorrow at 10 am", "off", lambda e, d: events.append((e, d)))
                    # Turn 2 is call index 2 (0: turn1 main, 1: turn1 post-tool, 2: turn2 main, 3: turn2 post-tool)
                    t2_call = client.calls[2]
                    self.assertTrue(t2_call["tools"])
                    self.assertIn("exact computed minutes:", t2_call["messages"][-2]["content"])
                    # Now that set_reminder succeeded, slot MUST be cleared.
                    self.assertIsNone(bridge._pending_actions.get(sid))
            finally:
                bridge.scheduler.stop()
                bridge.task_center.shutdown(wait=False)

    def test_truth_guard_catches_time_only_setting_claims(self) -> None:
        self.assertTrue(TruthGuard.check("Got it! Setting tomorrow morning for ten o'clock.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("Setting tomorrow at 10am.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("I've set it for tomorrow morning.", tool_called=False, has_kb_hits=False).blocked)
        self.assertTrue(TruthGuard.check("Scheduled for tomorrow at 10 am.", tool_called=False, has_kb_hits=False).blocked)
        # Non-action normal English remains unblocked.
        self.assertFalse(TruthGuard.check("I'm done with my DBMS assignment.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("I've set it on the table.", tool_called=False, has_kb_hits=False).blocked)
        self.assertFalse(TruthGuard.check("I haven't scheduled it for tomorrow yet.", tool_called=False, has_kb_hits=False).blocked)


if __name__ == "__main__":
    unittest.main()
