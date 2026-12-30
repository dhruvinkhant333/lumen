"""Milestone 19B tests: Optional hybrid semantic search (BM25 + CPU vector RRF)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from assistant.cli import build_system_prompt  # noqa: E402
from assistant.config import Config  # noqa: E402
from assistant.knowledge import semantic as sem  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex  # noqa: E402
from assistant.ui.server import create_server  # noqa: E402


def _http_get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def _concept_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic 4-D mock embedder mapping distinct concepts without keyword overlap."""
    out: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [0.0, 0.0, 0.0, 0.0]
        if any(w in low for w in ("authentication", "login", "credential", "bearer", "oauth", "verify identity")):
            v[0] += 1.0
        if any(w in low for w in ("database", "sqlite", "sql", "storage", "persist")):
            v[1] += 1.0
        if any(w in low for w in ("audio", "speech", "voice", "microphone", "tts")):
            v[2] += 1.0
        if not any(v):
            v[3] = 1.0
        out.append(v)
    return out


class TestMilestone19B(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = Config(workspace_root=self.root, knowledge_roots=(self.root.resolve(),))
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        sem.set_embedder_for_tests(None)
        self._tmp.cleanup()

    def test_pack_unpack_cosine_and_rrf_merge(self) -> None:
        blob = sem.pack_vector([3.0, 4.0, 0.0, 0.0])
        vec = sem.unpack_vector(blob)
        self.assertAlmostEqual(vec[0], 0.6, places=5)
        self.assertAlmostEqual(vec[1], 0.8, places=5)

        other_blob = sem.pack_vector([0.0, 0.0, 1.0, 0.0])
        with mock.patch.object(sem.importlib.util, "find_spec", return_value=None):
            sims = sem.cosine_scores([3.0, 4.0, 0.0, 0.0], [blob, other_blob])
        self.assertAlmostEqual(sims[0], 1.0, places=5)
        self.assertAlmostEqual(sims[1], 0.0, places=5)

        h_both = {"path": "a.py", "symbol": "fn_a", "kind": "function", "line_start": 1, "line_end": 5, "snippet": "A"}
        h_fts = {"path": "b.py", "symbol": "fn_b", "kind": "function", "line_start": 10, "line_end": 20, "snippet": "B"}
        h_sem = {"path": "c.py", "symbol": "fn_c", "kind": "function", "line_start": 3, "line_end": 8, "snippet": "C"}

        merged = sem.rrf_merge([h_fts, h_both], [h_sem, h_both], k=60, limit=3)
        self.assertEqual([h["path"] for h in merged], ["a.py", "b.py", "c.py"])
        for row in merged:
            for field in ("path", "symbol", "line_start", "line_end", "snippet", "score"):
                self.assertIn(field, row)
        self.assertGreater(merged[0]["score"], merged[1]["score"])

    def test_hybrid_index_semantic_retrieval_and_stale_cleanup(self) -> None:
        auth_file = self.root / "auth_notes.md"
        db_file = self.root / "storage_notes.md"
        auth_file.write_text("# Access\nHandle bearer credential validation and oauth login.\n", encoding="utf-8")
        db_file.write_text("# Persistence\nStore records using sqlite tables and sql queries.\n", encoding="utf-8")

        with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots, embedder=_concept_embedder) as kb:
            res = kb.index_all_roots()
            self.assertEqual(res["indexed"], 2)
            st = kb.stats()
            self.assertEqual(st["vector_count"], 2)
            self.assertTrue(st["semantic"]["available"])
            self.assertEqual(st["semantic"]["backend"], "custom")

            # Conceptual match with ZERO overlapping keywords ("verify identity" -> auth_notes.md)
            hits = kb.search("verify identity", limit=3)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["path"], "auth_notes.md")
            self.assertIn("score", hits[0])

            # Update auth_file with new concept & verify stale vectors are replaced
            auth_file.write_text("# Voice\nRecord microphone audio for speech synthesis.\n", encoding="utf-8")
            import os
            s = auth_file.stat()
            os.utime(auth_file, ns=(s.st_atime_ns, s.st_mtime_ns + 5_000_000))
            kb.index_all_roots()
            self.assertEqual(kb.stats()["vector_count"], 2)
            hits_after = kb.search("verify identity", limit=3)
            self.assertEqual(hits_after, [])
            hits_audio = kb.search("tts", limit=3)
            self.assertTrue(hits_audio)
            self.assertEqual(hits_audio[0]["path"], "auth_notes.md")

            # Delete file & verify vectors cleaned
            db_file.unlink()
            kb.index_all_roots()
            self.assertEqual(kb.stats()["vector_count"], 1)

    def test_graceful_fts5_fallback_when_unavailable_or_error(self) -> None:
        doc = self.root / "guide.md"
        doc.write_text("# Routing\nLoopback server handles zephyr requests.\n", encoding="utf-8")

        def _boom(_texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedder exploded")

        # Indexing succeeds cleanly even if embedder raises
        with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots, embedder=_boom) as kb:
            res = kb.index_all_roots()
            self.assertEqual(res["indexed"], 1)
            self.assertEqual(kb.stats()["vector_count"], 0)
            hits = kb.search("zephyr", limit=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["path"], "guide.md")

        # Search falls back to pure FTS5 when embedder raises after vectors exist
        import os
        st_doc = doc.stat()
        os.utime(doc, ns=(st_doc.st_atime_ns, st_doc.st_mtime_ns + 5_000_000))
        with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots, embedder=_concept_embedder) as kb:
            kb.index_all_roots()
            self.assertEqual(kb.stats()["vector_count"], 1)
        with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots, embedder=_boom) as kb:
            hits = kb.search("zephyr", limit=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["path"], "guide.md")

        # Disabled by config
        with KnowledgeIndex(self.cfg.knowledge_db_path, self.cfg.knowledge_roots, semantic_enabled=False, embedder=_concept_embedder) as kb:
            self.assertFalse(kb.semantic_info()["enabled"])
            hits = kb.search("zephyr", limit=5)
            self.assertEqual(len(hits), 1)
            self.assertNotIn("score", hits[0])

    def test_onnx_session_options_and_singleton_cpu_provider(self) -> None:
        class _FakeSessionOptions:
            def __init__(self) -> None:
                self.enable_cpu_mem_arena = True
                self.enable_mem_pattern = True
                self.intra_op_num_threads = 8

        fake_ort = types.SimpleNamespace(SessionOptions=_FakeSessionOptions)
        seen_init: list[dict] = []

        class _FakeTextEmbedding:
            def __init__(self, model_name, providers=None, threads=None, session_options=None):
                seen_init.append({"model_name": model_name, "providers": providers, "threads": threads, "session_options": session_options})

            def embed(self, texts, batch_size=32):
                return [[1.0, 0.0] for _ in texts]

        fake_fe = types.SimpleNamespace(TextEmbedding=_FakeTextEmbedding)

        def _fake_import(name: str):
            if name == "onnxruntime":
                return fake_ort
            if name == "fastembed":
                return fake_fe
            raise ImportError(name)

        orig_emb, orig_mod = sem._EMBEDDER, sem._EMBEDDER_MODEL
        try:
            sem._EMBEDDER, sem._EMBEDDER_MODEL = None, ""
            with mock.patch.object(sem.importlib, "import_module", side_effect=_fake_import), \
                 mock.patch.object(sem, "_fastembed_installed", return_value=True):
                opts = sem.build_onnx_session_options()
                self.assertFalse(opts.enable_cpu_mem_arena)
                self.assertFalse(opts.enable_mem_pattern)
                self.assertEqual(opts.intra_op_num_threads, 2)

                e1 = sem.get_singleton_embedder("test/model")
                e2 = sem.get_singleton_embedder("test/model")
                self.assertIsNotNone(e1)
                self.assertIs(e1, e2)
                self.assertEqual(len(seen_init), 1)
                self.assertEqual(seen_init[0]["providers"], ["CPUExecutionProvider"])
                self.assertEqual(seen_init[0]["threads"], 2)
                self.assertFalse(seen_init[0]["session_options"].enable_cpu_mem_arena)
        finally:
            sem._EMBEDDER, sem._EMBEDDER_MODEL = orig_emb, orig_mod

    def test_config_api_and_ui_contracts(self) -> None:
        (self.cfg.data_dir / "companion.json").write_text(
            json.dumps({"knowledge": {"semantic_enabled": False, "semantic_model": "custom/bge-tiny"}}),
            encoding="utf-8",
        )
        cfg = Config(workspace_root=self.root)
        self.assertFalse(cfg.knowledge_semantic_enabled)
        self.assertEqual(cfg.knowledge_semantic_model, "custom/bge-tiny")

        srv = create_server(cfg=cfg, host="127.0.0.1", port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            code, raw = _http_get(f"{base}/api/kb/roots")
            self.assertEqual(code, 200)
            payload = json.loads(raw)
            self.assertIn("semantic", payload)
            self.assertEqual(payload["semantic"]["enabled"], False)
            self.assertEqual(payload["semantic"]["model"], "custom/bge-tiny")
            self.assertIn("available", payload["semantic"])
            self.assertIn("vector_count", payload["semantic"])

            _, html = _http_get(f"{base}/")
            _, js = _http_get(f"{base}/static/utility_panels.js")
            self.assertIn('id="kb-semantic-badge"', html)
            self.assertIn("kb-semantic-badge", js)
            self.assertIn("Semantic: FTS5 only", js)
            self.assertNotIn("innerHTML", js)
            self.assertNotRegex(js, r"https?://")
            self.assertNotRegex(html, r"https?://")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

        self.assertLessEqual(len((REPO_ROOT / "src/assistant/knowledge/semantic.py").read_text(encoding="utf-8").splitlines()), 210)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/static/utility_panels.js").read_text(encoding="utf-8").splitlines()), 260)
        self.assertLessEqual(len((REPO_ROOT / "src/assistant/ui/server.py").read_text(encoding="utf-8").splitlines()), 600)
        self.assertLessEqual(len(build_system_prompt().split()), 220)


if __name__ == "__main__":
    unittest.main()
