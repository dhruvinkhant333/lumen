"""Slice 4 unit tests: single-file index_path, embedding contract, SHA-256 diffing, atomic rebuild & RAG eval."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assistant.config import Config  # noqa: E402
from assistant.knowledge.index import KnowledgeIndex, _SCHEMA_VERSION  # noqa: E402
from assistant.knowledge.semantic import (  # noqa: E402
    CHUNKING_VERSION,
    DEFAULT_SIM_FLOOR,
    DISTANCE_METRIC,
    pack_vector,
)


def _hash_embedder(dim: int = 4, salt: float = 0.0):
    def _fn(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "alpha" in low or "auth" in low:
                vec = [1.0 + salt, 0.1, 0.0, 0.0]
            elif "beta" in low or "pipewire" in low:
                vec = [0.0, 1.0 + salt, 0.1, 0.0]
            else:
                vec = [0.1, 0.0, 1.0 + salt, 0.2]
            if dim > 4:
                vec = vec + [0.0] * (dim - 4)
            else:
                vec = vec[:dim]
            out.append(vec)
        return out

    return _fn


class Slice4KnowledgeContractTests(unittest.TestCase):
    def test_single_file_index_path_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            f_a = root / "alpha.md"
            f_b = root / "beta.md"
            f_a.write_text("# Alpha\nOriginal alpha token zephyr.\n", encoding="utf-8")
            f_b.write_text("# Beta\nSibling beta token quartz.\n", encoding="utf-8")

            db = Path(tmp) / "knowledge.db"
            with KnowledgeIndex(db, [root], embedder=_hash_embedder()) as kb:
                s_all = kb.index_path(root)
                self.assertEqual(s_all["indexed"], 2)

                # Modify alpha.md and re-index ONLY alpha.md as a single file
                st = f_a.stat()
                f_a.write_text("# Alpha\nUpdated alpha token falcon.\n", encoding="utf-8")
                os.utime(f_a, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))

                s_one = kb.index_path(f_a)
                self.assertEqual((s_one["indexed"], s_one["removed"]), (1, 0))
                self.assertTrue(any(h["path"] == "alpha.md" for h in kb._fts_search("falcon", 5)))
                self.assertFalse(kb._fts_search("zephyr", 5))
                # Sibling beta.md MUST remain untouched
                self.assertTrue(any(h["path"] == "beta.md" for h in kb._fts_search("quartz", 5)))

    def test_sha256_incremental_chunk_diffing_skips_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            doc = root / "guide.md"
            doc.write_text(
                "# Section One\nAlpha details here.\n\n# Section Two\nBeta details here.\n",
                encoding="utf-8",
            )
            calls: list[list[str]] = []
            base_emb = _hash_embedder()

            def spy_embed(texts: list[str]) -> list[list[float]]:
                calls.append(list(texts))
                return base_emb(texts)

            db = Path(tmp) / "knowledge.db"
            with KnowledgeIndex(db, [root], embedder=spy_embed) as kb:
                kb.index_path(doc)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(calls[0]), 2)

                # Touch mtime without changing content -> 0 chunks re-embedded!
                st = doc.stat()
                os.utime(doc, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
                kb.index_path(doc)
                self.assertEqual(len(calls), 1)

                # Edit only Section Two -> ONLY 1 changed chunk re-embedded!
                doc.write_text(
                    "# Section One\nAlpha details here.\n\n# Section Two\nBeta changed now.\n",
                    encoding="utf-8",
                )
                os.utime(doc, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
                kb.index_path(doc)
                self.assertEqual(len(calls), 2)
                self.assertEqual(len(calls[1]), 1)
                self.assertIn("Beta changed now", calls[1][0])

                # Removing Section Two cleans up stale vector row
                doc.write_text("# Section One\nAlpha details here.\n", encoding="utf-8")
                os.utime(doc, ns=(st.st_atime_ns, st.st_mtime_ns + 15_000_000))
                kb.index_path(doc)
                self.assertEqual(kb.stats()["vector_count"], 1)

    def test_contract_mismatch_same_dim_diff_dim_and_atomic_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            (root / "doc.md").write_text("# Auth\nAlpha token guard keyword.\n", encoding="utf-8")
            db = Path(tmp) / "knowledge.db"

            # Index under model A (dim=4)
            with KnowledgeIndex(db, [root], semantic_model="model-a", embedder=_hash_embedder(dim=4)) as kb:
                kb.index_path(root)
                info = kb.semantic_info()
                self.assertFalse(info["contract_mismatch"])
                self.assertFalse(info["needs_reindex"])
                self.assertEqual(info["chunking_version"], CHUNKING_VERSION)
                self.assertEqual(info["distance_metric"], DISTANCE_METRIC)
                self.assertEqual(info["embedding_dim"], 4)

            # Open with SAME dim (4) but DIFFERENT model -> MUST flag mismatch & fall back to FTS5!
            with KnowledgeIndex(db, [root], semantic_model="model-b", embedder=_hash_embedder(dim=4, salt=0.5)) as kb_b:
                info_b = kb_b.semantic_info()
                self.assertTrue(info_b["contract_mismatch"])
                self.assertTrue(info_b["needs_reindex"])
                self.assertIn("model mismatch", info_b["mismatch_reason"])
                self.assertIsNone(kb_b._vector_search("auth", 5))
                hits = kb_b.search("keyword", 5)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["path"], "doc.md")

            # Interrupted rebuild (embedder raises) leaves prior model-a vectors intact
            def boom(_texts: list[str]) -> list[list[float]]:
                raise RuntimeError("interrupted")

            with KnowledgeIndex(db, [root], semantic_model="model-c", embedder=boom) as kb_fail:
                with self.assertRaises(RuntimeError):
                    kb_fail.rebuild_vectors()
                conn = kb_fail._conn_ok()
                self.assertEqual(conn.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()[0], "model-a")
                self.assertEqual(kb_fail._vector_count(conn), 1)

            # Successful atomic rebuild to DIFFERENT dim (8) clears mismatch
            with KnowledgeIndex(db, [root], semantic_model="model-c", embedder=_hash_embedder(dim=8)) as kb_c:
                rep = kb_c.rebuild_vectors()
                self.assertTrue(rep["ok"])
                self.assertEqual(rep["dim"], 8)
                info_c = kb_c.semantic_info()
                self.assertFalse(info_c["contract_mismatch"])
                self.assertEqual(info_c["embedding_dim"], 8)
                self.assertIsNotNone(kb_c._vector_search("auth", 5))

    def test_v2_migration_preserves_entries_and_flags_legacy_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            db = Path(tmp) / "knowledge.db"
            # Build a legacy schema_version='2' DB without content_hash or embedding_model columns
            conn = sqlite3.connect(db)
            conn.executescript(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "INSERT INTO meta VALUES ('schema_version', '2');"
                "CREATE TABLE files (path TEXT PRIMARY KEY, root TEXT NOT NULL, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL);"
                "INSERT INTO files VALUES ('legacy.md', '" + str(root) + "', 100, 10);"
                "CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, summary TEXT NOT NULL, search_text TEXT NOT NULL);"
                "INSERT INTO entries(path, symbol, kind, line_start, line_end, summary, search_text) VALUES ('legacy.md', 'Legacy', 'heading', 1, 2, 'legacy token omega', 'legacy token omega');"
                "CREATE VIRTUAL TABLE entries_fts USING fts5(path, symbol, kind, summary, search_text, content='entries', content_rowid='id');"
                "INSERT INTO entries_fts(rowid, path, symbol, kind, summary, search_text) VALUES (1, 'legacy.md', 'Legacy', 'heading', 'legacy token omega', 'legacy token omega');"
                "CREATE TABLE knowledge_vectors (entry_key TEXT PRIMARY KEY, path TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'chunk', snippet TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL);"
            )
            conn.execute(
                "INSERT INTO knowledge_vectors VALUES ('legacy.md:1-2:Legacy', 'legacy.md', 1, 2, 'Legacy', 'heading', 'legacy token omega', 4, ?)",
                (pack_vector([1.0, 0.0, 0.0, 0.0]),),
            )
            conn.commit()
            conn.close()

            with KnowledgeIndex(db, [root], semantic_model="BAAI/bge-small-en-v1.5", embedder=_hash_embedder()) as kb:
                c = kb._conn_ok()
                self.assertEqual(c.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0], _SCHEMA_VERSION)
                cols = {r[1] for r in c.execute("PRAGMA table_info(knowledge_vectors)")}
                self.assertIn("content_hash", cols)
                self.assertIn("embedding_model", cols)
                # Entries preserved across migration
                self.assertEqual(kb.search("omega", 3)[0]["path"], "legacy.md")
                # Unlabeled legacy vectors flagged as needs_reindex
                info = kb.semantic_info()
                self.assertTrue(info["needs_reindex"])
                self.assertIn("legacy", info["mismatch_reason"])

            # doctor.py emits WARN on legacy unlabeled vectors
            import scripts.doctor as doctor

            cfg = Config(workspace_root=root)
            cfg.data_dir.mkdir(parents=True, exist_ok=True)
            cfg.knowledge_db_path.write_bytes(db.read_bytes())
            item = doctor._check_knowledge(cfg)
            self.assertEqual(item["status"], "WARN")
            self.assertIn("legacy", item["detail"].lower())


class Slice4RagEvalFixtureTests(unittest.TestCase):
    def test_rag_eval_fixture_and_calibrated_floor(self) -> None:
        import scripts.eval_rag as eval_rag

        self.assertGreaterEqual(DEFAULT_SIM_FLOOR, 0.58)
        self.assertLessEqual(DEFAULT_SIM_FLOOR, 0.70)
        data = eval_rag.load_fixture()
        self.assertGreaterEqual(len(data["queries"]), 30)
        cats = {q["category"] for q in data["queries"]}
        self.assertEqual(cats, {"exact", "conceptual", "negative"})

        # FTS5-only run works cleanly on both .venv and system python3 with zero network calls
        report = eval_rag.evaluate_fixture(use_semantic=False)
        self.assertGreaterEqual(report["fts5_only"]["recall_at_3"], 0.85)
        self.assertLessEqual(report["fts5_only"]["negative_fp_rate"], 0.35)

        # server.py remains well under the 600-line cap (shrunk in Slice 4.5A)
        self.assertLessEqual(len((REPO_ROOT / "src" / "assistant" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()), 600)


if __name__ == "__main__":
    unittest.main()
