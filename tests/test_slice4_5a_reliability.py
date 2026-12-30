"""Slice 4.5A tests: stdlib route table, bracket-tag sanitizer, and STT hotwords."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib import error, request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.config import Config, load_config  # noqa: E402
from assistant.ui import expression_policy as expr_policy  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402
from assistant.voice import stt  # noqa: E402


def _http_req(url: str, method: str = "GET", body: dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


class Slice45AReliabilityTests(unittest.TestCase):
    def test_server_route_table_line_count_and_csrf_guards(self) -> None:
        server_lines = (SRC_DIR / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(server_lines), 500, f"server.py exceeds 500 lines: {len(server_lines)}")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace_root=Path(tmp))
            srv = create_server(cfg=cfg, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Key GET routes
                code, html = _http_req(f"{base}/")
                self.assertEqual(code, 200)
                self.assertIn("companion", html.lower())

                for path in ("/api/status", "/api/system/health", "/api/memories", "/api/settings"):
                    code, raw = _http_req(f"{base}{path}")
                    self.assertEqual(code, 200, f"GET {path} returned {code}: {raw}")
                    self.assertIsInstance(json.loads(raw), dict)

                # CSRF guard on POST and DELETE
                code, _ = _http_req(f"{base}/api/session/new", method="POST", body={})
                self.assertEqual(code, 403)
                code, _ = _http_req(f"{base}/api/memories/1", method="DELETE")
                self.assertEqual(code, 403)

                tok = {"X-Companion-Token": srv.bridge.token}
                code, raw = _http_req(f"{base}/api/session/new", method="POST", body={}, headers=tok)
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(raw)["ok"])

                # Valid POST + DELETE round-trip for memories (auto-approve via bridge.confirm mock)
                with mock.patch.object(srv.bridge, "confirm", return_value="once"):
                    code, raw = _http_req(
                        f"{base}/api/memories",
                        method="POST",
                        body={"category": "preferences", "content": "I prefer concise technical explanations."},
                        headers=tok,
                    )
                    self.assertEqual(code, 200)
                    saved = json.loads(raw)
                    self.assertTrue(saved.get("ok"), f"unexpected save response: {saved}")
                    code, raw = _http_req(f"{base}/api/memories")
                    self.assertEqual(code, 200)
                    mems = json.loads(raw).get("memories") or []
                    self.assertTrue(mems, f"expected saved memory in GET /api/memories: {mems}")
                    mem_id = mems[0]["id"]

                    code, _ = _http_req(f"{base}/api/memories/not-an-int", method="DELETE", headers=tok)
                    self.assertEqual(code, 400)

                    code, _ = _http_req(f"{base}/api/memories/{mem_id}", method="DELETE", headers=tok)
                    self.assertEqual(code, 200)

                # Invalid path traversal blocked
                code, _ = _http_req(f"{base}/static/../server.py")
                self.assertIn(code, (403, 404))
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)

    def test_strip_unregistered_bracket_tags_preserves_code_and_citations(self) -> None:
        raw = "[playful_tease] Hey there [giggles]! Check [soft_smile] items[0] and [0] plus [Project Knowledge]."
        cleaned = expr_policy._clean_assistant_reply(raw)
        self.assertNotIn("[playful_tease]", cleaned)
        self.assertNotIn("[giggles]", cleaned)
        self.assertNotIn("[soft_smile]", cleaned)
        self.assertIn("items[0]", cleaned)
        self.assertIn("[0]", cleaned)
        self.assertIn("[Project Knowledge]", cleaned)
        self.assertIn("Hey there", cleaned)

        # Inline code, fenced code, and markdown links must remain verbatim.
        code_raw = (
            "[quiet_nod] Use `arr[idx]` or `[raw_tag]` in code.\n"
            "```python\n"
            "val = [playful_tease]\n"
            "```\n"
            "See [docs](https://example.com) and [Project Knowledge]."
        )
        code_clean = expr_policy.strip_unregistered_bracket_tags(code_raw)
        self.assertFalse(code_clean.lstrip().startswith("[quiet_nod]"))
        self.assertIn("`arr[idx]`", code_clean)
        self.assertIn("`[raw_tag]`", code_clean)
        self.assertIn("val = [playful_tease]", code_clean)
        self.assertIn("[docs](https://example.com)", code_clean)
        self.assertIn("[Project Knowledge]", code_clean)

    def test_fit_stt_hotwords_dedup_budget_and_string_output(self) -> None:
        res = stt.fit_stt_hotwords(["Aria", "aria", " Lumen ", "Leo", "LUMEN", "Ollama", ""])
        self.assertIsInstance(res, str)
        self.assertEqual(res, "Aria, Lumen, Leo, Ollama")

        # Fake HF tokenizer where each whitespace-separated word is 1 token.
        class _FakeTok:
            @staticmethod
            def encode(text: str) -> SimpleNamespace:
                return SimpleNamespace(ids=[1] * len(text.split()))

        long_terms = [f"term{i:03d}" for i in range(400)]
        packed = stt.fit_stt_hotwords(long_terms, tokenizer=_FakeTok(), max_tokens=223)
        self.assertIsInstance(packed, str)
        self.assertLessEqual(len(packed.split()), 223)
        # Ensure whole-term packing (no mid-term truncation).
        for part in packed.split(", "):
            self.assertRegex(part, r"^term\d{3}$")

        # Stdlib fallback (no tokenizer) also stays bounded without truncation.
        fallback_packed = stt.fit_stt_hotwords(long_terms, tokenizer=None, max_tokens=223)
        self.assertIsInstance(fallback_packed, str)
        self.assertTrue(fallback_packed)
        self.assertLessEqual(stt._estimate_tokens(fallback_packed, tokenizer=None), 223)
        for part in fallback_packed.split(", "):
            self.assertRegex(part, r"^term\d{3}$")

        self.assertEqual(stt.fit_stt_hotwords([]), "")
        self.assertEqual(stt.fit_stt_hotwords(["Aria"], max_tokens=0), "")

    def test_config_loads_voice_hotwords_and_transcribe_wav_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "companion.json"
            cfg_path.write_text(
                json.dumps({"voice": {"hotwords": ["Kokoro", "BGE-small", "Kokoro", "  "]}}),
                encoding="utf-8",
            )
            cfg = load_config(Path(tmp))
            self.assertEqual(cfg.stt_hotwords, ("Kokoro", "BGE-small"))

            wav = Path(tmp) / "sample.wav"
            wav.write_bytes(b"RIFF")

            seg = SimpleNamespace(text="hello Aria")
            calls: list[dict] = []

            class _ModernModel:
                hf_tokenizer = None

                def transcribe(self, path, language=None, beam_size=None, vad_filter=None, vad_parameters=None,
                               condition_on_previous_text=None, repetition_penalty=None, no_repeat_ngram_size=None,
                               initial_prompt=None, hotwords=None, prefix=None):
                    calls.append({"hotwords": hotwords, "prefix": prefix})
                    return [seg], SimpleNamespace(language="en")

            class _LegacyModel:
                def transcribe(self, path, language=None, beam_size=None, vad_filter=None):
                    calls.append({"legacy": True})
                    return [seg], SimpleNamespace(language="en")

            with mock.patch.object(stt, "_load_model", return_value=_ModernModel()):
                txt, lang = stt.transcribe_wav(wav, hotwords=["Aria", "Lumen", "aria"])
                self.assertEqual((txt, lang), ("hello Aria", "en"))
                self.assertEqual(calls[-1]["hotwords"], "Aria, Lumen")
                self.assertIsNone(calls[-1]["prefix"])

                # When prefix is set, hotwords must NOT be passed.
                stt.transcribe_wav(wav, hotwords=["Aria"], prefix="Hello")
                self.assertIsNone(calls[-1]["hotwords"])
                self.assertEqual(calls[-1]["prefix"], "Hello")

            with mock.patch.object(stt, "_load_model", return_value=_LegacyModel()):
                txt, lang = stt.transcribe_wav(wav, hotwords=["Aria", "Lumen"])
                self.assertEqual((txt, lang), ("hello Aria", "en"))
                self.assertTrue(calls[-1].get("legacy"))


if __name__ == "__main__":
    unittest.main()
