"""Stdlib SQLite FTS5 + AST project knowledge index with strict boundaries."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from assistant.knowledge.semantic import (
    CHUNKING_VERSION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_RRF_K,
    DEFAULT_SEMANTIC_MODEL,
    DEFAULT_SIM_FLOOR,
    DISTANCE_METRIC,
    EmbedFn,
    cosine_scores,
    embed_texts,
    pack_vector,
    rrf_merge,
    semantic_status,
)
from assistant.permissions.registry import is_sensitive_path

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", "models", "data", ".pytest_cache"})
_ALLOWED_EXTS = frozenset({".py", ".md", ".txt", ".pdf"})
_MAX_BYTES = 256 * 1024
_MAX_PDF_BYTES = 10 * 1024 * 1024
_PDF_TIMEOUT_S = 15
_CHUNK_CHARS = 800
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)
_CAMEL_RE_1 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_RE_2 = re.compile(r"([a-z0-9])([A-Z])")
_SCHEMA_VERSION = "3"
_STOPWORDS = frozenset({
    "the", "is", "are", "in", "on", "of", "to", "for", "how",
    "does", "do", "my", "this", "that", "what", "why", "where", "project",
    "tell", "explain", "me",
})
_KB_FILE_RE = re.compile(r"\b[\w.-]+\.(?:py|js|css|md|html|json|toml|ya?ml)\b", re.IGNORECASE)
_KB_PATH_RE = re.compile(r"(?:^|[\s\"'`(])(?:src|tests|docs|data)/", re.IGNORECASE)
_KB_ROUTE_RE = re.compile(r"/api/[\w/-]+", re.IGNORECASE)
_KB_BACKTICK_RE = re.compile(r"`[^`\n]{2,}`")
_KB_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_KB_CAMEL_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_KB_INTENT_RE = re.compile(
    r"\bin (?:this|the|my|our) (?:project|repo|repository|codebase|code)\b"
    r"|\b(?:this|our) (?:project|repo|repository|codebase)\b"
    r"|\bmy (?:repo|repository|codebase)\b"
    r"|\bwhere is\b.{1,50}\b(?:defined|implemented|located|handled|used)\b"
    r"|\bhow does\b.{1,50}\b(?:work in|handle|route)\b"
    r"|\b(?:defined|implemented) in\b"
    r"|\b(?:which|what) file\b"
    r"|\b(?:traceback|stack\s*trace|syntax\s*error|type\s*error|value\s*error|import\s*error|key\s*error|attribute\s*error|name\s*error|error in)\b",
    re.IGNORECASE,
)


def should_query_knowledge(text: str) -> bool:
    """Return True only when text explicitly references the repo, code symbols, or lookup intent."""
    raw = (text or "").strip()
    if len(raw) < 4:
        return False
    return bool(
        _KB_FILE_RE.search(raw)
        or _KB_PATH_RE.search(raw)
        or _KB_ROUTE_RE.search(raw)
        or _KB_BACKTICK_RE.search(raw)
        or _KB_SNAKE_RE.search(raw)
        or _KB_CAMEL_RE.search(raw)
        or _KB_INTENT_RE.search(raw)
    )
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, root TEXT NOT NULL, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, summary TEXT NOT NULL, search_text TEXT NOT NULL);"
    "CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(path, symbol, kind, summary, search_text, content='entries', content_rowid='id');"
    "CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN INSERT INTO entries_fts(rowid, path, symbol, kind, summary, search_text) VALUES (new.id, new.path, new.symbol, new.kind, new.summary, new.search_text); END;"
    "CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN INSERT INTO entries_fts(entries_fts, rowid, path, symbol, kind, summary, search_text) VALUES ('delete', old.id, old.path, old.symbol, old.kind, old.summary, old.search_text); END;"
    "CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN INSERT INTO entries_fts(entries_fts, rowid, path, symbol, kind, summary, search_text) VALUES ('delete', old.id, old.path, old.symbol, old.kind, old.summary, old.search_text); INSERT INTO entries_fts(rowid, path, symbol, kind, summary, search_text) VALUES (new.id, new.path, new.symbol, new.kind, new.summary, new.search_text); END;"
)
_SCHEMA_VECTORS = (
    "CREATE TABLE IF NOT EXISTS knowledge_vectors ("
    "entry_key TEXT PRIMARY KEY, path TEXT NOT NULL, line_start INTEGER NOT NULL, "
    "line_end INTEGER NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'chunk', "
    "snippet TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL, "
    "content_hash TEXT NOT NULL DEFAULT '', embedding_model TEXT NOT NULL DEFAULT '');"
    "CREATE INDEX IF NOT EXISTS idx_kv_path ON knowledge_vectors(path);"
)


def _chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _migrate_vectors_table(conn: sqlite3.Connection) -> None:
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(knowledge_vectors)")}
    if not cols:
        return
    if "content_hash" not in cols:
        conn.execute("ALTER TABLE knowledge_vectors ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''")
    if "embedding_model" not in cols:
        conn.execute("ALTER TABLE knowledge_vectors ADD COLUMN embedding_model TEXT NOT NULL DEFAULT ''")


def _get_meta(conn: sqlite3.Connection) -> dict[str, str]:
    try:
        return {str(r[0]): str(r[1]) for r in conn.execute("SELECT key, value FROM meta")}
    except sqlite3.Error:
        return {}

def _split_identifiers(text: str) -> str:
    """Expand snake_case and camelCase identifiers into space-separated words."""
    expanded = _CAMEL_RE_2.sub(r"\1 \2", _CAMEL_RE_1.sub(r"\1 \2", text.replace("_", " ")))
    return " ".join(expanded.split())

def _path_tier(path: str) -> int:
    norm = path.replace("\\", "/").lstrip("./")
    if norm.startswith(("src/", "docs/")):
        return 0
    if norm.startswith("tests/") or Path(norm).name.startswith("test_"):
        return 2
    return 1

def _is_blocked(path: Path) -> bool:
    low = path.name.lower()
    return low == ".env" or low.startswith(".env.") or low.endswith((".pem", ".key")) or "secret" in low or "credential" in low or is_sensitive_path(path)

def _within(path: Path, roots: tuple[Path, ...]) -> Path | None:
    resolved = path.resolve(strict=False)
    return resolved if any(resolved.is_relative_to(r) for r in roots) else None

def _rel(path: Path, root: Path) -> str:
    try: return str(path.relative_to(root))
    except ValueError: return str(path)

def _compact(text: str, limit: int = 180) -> str:
    flat = " ".join(text.split())
    return flat[: limit - 3] + "..." if len(flat) > limit else flat


def pdf_supported() -> bool:
    """Return True when native pdftotext CLI is available on PATH."""
    return shutil.which("pdftotext") is not None


def _extract_pdf_text(resolved: Path) -> str:
    """Extract layout text from a PDF via native pdftotext, or return '' cleanly."""
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        return ""
    try:
        proc = subprocess.run(
            [pdftotext, "-layout", str(resolved), "-"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=_PDF_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").replace("\x00", "").strip()


def _extract_chunks(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    entries, buf, start, size, idx = [], [], 1, 0, 1
    for lineno, line in enumerate(lines, 1):
        buf.append(line)
        size += len(line) + 1
        if size >= _CHUNK_CHARS:
            entries.append({"symbol": f"chunk_{idx}", "kind": "chunk", "line_start": start, "line_end": lineno, "summary": _compact("\n".join(buf), 600)})
            buf, start, size, idx = [], lineno + 1, 0, idx + 1
    if buf:
        entries.append({"symbol": f"chunk_{idx}", "kind": "chunk", "line_start": start, "line_end": len(lines), "summary": _compact("\n".join(buf), 600)})
    return entries


def _extract_md(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    headings = [(i, m.group(2)) for i, ln in enumerate(lines, 1) if (m := _HEADING_RE.match(ln))]
    if not headings:
        return _extract_chunks(text)
    entries: list[dict[str, Any]] = []
    if headings[0][0] > 1 and (pre := "\n".join(lines[: headings[0][0] - 1]).strip()):
        entries.append({"symbol": "preamble", "kind": "section", "line_start": 1, "line_end": headings[0][0] - 1, "summary": _compact(pre, 600)})
    for idx, (lineno, title) in enumerate(headings):
        end = headings[idx + 1][0] - 1 if idx + 1 < len(headings) else len(lines)
        entries.append({"symbol": title, "kind": "heading", "line_start": lineno, "line_end": max(lineno, end), "summary": _compact("\n".join(lines[lineno - 1 : end]), 600)})
    return entries


def _node_entry(node: ast.AST, src_lines: list[str], prefix: str = "") -> dict[str, Any]:
    ln = getattr(node, "lineno", 1)
    end_ln = getattr(node, "end_lineno", None) or ln
    doc_head = " ".join((ast.get_docstring(node) or "").splitlines()[:2]).strip()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        sig = f"{kw} {node.name}({ast.unparse(node.args)})" + (f" -> {ast.unparse(node.returns)}" if node.returns is not None else "")
        kind = "method" if prefix else "function"
    else:
        bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if getattr(node, "bases", None) else ""
        sig, kind = f"class {node.name}{bases}", "class"
    excerpt = "\n".join(line.strip() for line in src_lines[ln - 1 : end_ln] if line.strip())
    parts = [sig, *([doc_head] if doc_head else []), *([_compact(excerpt, 600)] if excerpt else [])]
    return {"symbol": f"{prefix}{node.name}", "kind": kind, "line_start": ln, "line_end": end_ln, "summary": _compact(" | ".join(parts), 700)}


def _extract_py(text: str) -> list[dict[str, Any]]:
    try: tree = ast.parse(text)
    except SyntaxError: return _extract_chunks(text)
    src_lines = text.splitlines()
    entries, imports, imp_end = [], [], 1
    for node in tree.body:
        if isinstance(node, ast.Import): imports.extend(a.name for a in node.names); imp_end = max(imp_end, node.end_lineno or node.lineno)
        elif isinstance(node, ast.ImportFrom): imports.append(f"{node.module or ''}:{','.join(a.name for a in node.names)}"); imp_end = max(imp_end, node.end_lineno or node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): entries.append(_node_entry(node, src_lines))
        elif isinstance(node, ast.ClassDef):
            entries.append(_node_entry(node, src_lines))
            entries.extend(_node_entry(it, src_lines, f"{node.name}.") for it in node.body if isinstance(it, (ast.FunctionDef, ast.AsyncFunctionDef)))
    if imports: entries.insert(0, {"symbol": "<module>", "kind": "imports", "line_start": 1, "line_end": imp_end, "summary": _compact("imports: " + ", ".join(imports), 400)})
    return entries or _extract_chunks(text)


class KnowledgeIndex:
    """Incremental SQLite FTS5 knowledge index scoped to approved roots."""

    def __init__(
        self,
        db_path: Path,
        roots: list[Path] | tuple[Path, ...],
        *,
        semantic_enabled: bool = True,
        semantic_model: str = DEFAULT_SEMANTIC_MODEL,
        embedder: EmbedFn | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.roots = tuple(dict.fromkeys(Path(r).expanduser().resolve(strict=False) for r in roots))
        if not self.roots:
            raise ValueError("At least one approved knowledge root is required.")
        self.semantic_enabled = bool(semantic_enabled)
        self.semantic_model = str(semantic_model or DEFAULT_SEMANTIC_MODEL).strip() or DEFAULT_SEMANTIC_MODEL
        self._embedder = embedder
        self._conn: sqlite3.Connection | None = None
        self.init_db()

    def init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
        ver = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() if has_meta else None
        ver_str = str(ver["value"]) if ver is not None else ""
        if ver_str not in {"2", _SCHEMA_VERSION}:
            conn.executescript(
                "DROP TRIGGER IF EXISTS entries_ai; DROP TRIGGER IF EXISTS entries_ad; DROP TRIGGER IF EXISTS entries_au;"
                "DROP TABLE IF EXISTS entries_fts; DROP TABLE IF EXISTS entries; DROP TABLE IF EXISTS files;"
            )
        conn.executescript(_SCHEMA)
        conn.executescript(_SCHEMA_VECTORS)
        _migrate_vectors_table(conn)
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (_SCHEMA_VERSION,))
        conn.commit()
        self._conn = conn

    def _conn_ok(self) -> sqlite3.Connection:
        if self._conn is None:
            self.init_db()
        assert self._conn is not None
        return self._conn

    @staticmethod
    def pdf_supported() -> bool:
        return pdf_supported()

    def _index_single_file(
        self,
        conn: sqlite3.Connection,
        raw_file: Path,
        base: Path,
        *,
        is_extra: bool,
        existing: dict[str, tuple[int, int]],
        has_pdf: bool,
    ) -> tuple[str | None, bool]:
        """Validate and incrementally index one file. Returns (key_if_seen, was_indexed)."""
        resolved = _within(raw_file, self.roots)
        if resolved is None or _is_blocked(raw_file) or _is_blocked(resolved):
            return None, False
        ext = resolved.suffix.lower()
        if ext not in _ALLOWED_EXTS or (ext == ".pdf" and not has_pdf):
            return None, False
        max_bytes = _MAX_PDF_BYTES if ext == ".pdf" else _MAX_BYTES
        try:
            st = resolved.stat()
            if not resolved.is_file() or st.st_size > max_bytes:
                return None, False
        except OSError:
            return None, False
        rel = _rel(resolved, base)
        key = f"{base.name}:{rel}" if is_extra else rel
        if existing.get(key) == (st.st_mtime_ns, st.st_size):
            return key, False
        if ext == ".pdf":
            text = _extract_pdf_text(resolved)
            if not text:
                return None, False
            items = _extract_chunks(text)
        else:
            try:
                text = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return None, False
            if "\x00" in text:
                return None, False
            items = _extract_py(text) if ext == ".py" else (_extract_md(text) if ext == ".md" else _extract_chunks(text))
        conn.execute("DELETE FROM entries WHERE path = ?", (key,))
        conn.executemany(
            "INSERT INTO entries(path, symbol, kind, line_start, line_end, summary, search_text) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(key, i["symbol"], i["kind"], i["line_start"], i["line_end"], i["summary"], _split_identifiers(f"{key} {i['symbol']} {i['summary']}")) for i in items],
        )
        self._index_vectors(conn, key, items)
        conn.execute(
            "INSERT INTO files(path, root, mtime_ns, size) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET mtime_ns=excluded.mtime_ns, size=excluded.size",
            (key, str(base), st.st_mtime_ns, st.st_size),
        )
        return key, True

    def index_path(self, target: str | Path | None = None) -> dict[str, int]:
        raw = self.roots[0] if target is None else Path(target).expanduser()
        raw = raw if raw.is_absolute() else self.roots[0] / raw
        scan_root = _within(raw, self.roots)
        if scan_root is None:
            raise PermissionError(f"Path outside approved knowledge roots: {target}")
        if not scan_root.exists():
            raise FileNotFoundError(f"Knowledge path not found: {scan_root}")
        conn = self._conn_ok()
        base = max((r for r in self.roots if scan_root.is_relative_to(r)), key=lambda r: len(r.parts))
        is_extra = base != self.roots[0]
        existing = {r["path"]: (r["mtime_ns"], r["size"]) for r in conn.execute("SELECT path, mtime_ns, size FROM files WHERE root = ?", (str(base),))}
        has_pdf = pdf_supported()

        # Single-file path: update only this file without walking or pruning sibling entries.
        if scan_root.is_file():
            key, was_indexed = self._index_single_file(
                conn, scan_root, base, is_extra=is_extra, existing=existing, has_pdf=has_pdf
            )
            conn.commit()
            return {
                "indexed": 1 if was_indexed else 0,
                "skipped": 1 if (key is not None and not was_indexed) else 0,
                "removed": 0,
                "entries": int(conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]),
            }

        seen, indexed, skipped = set(), 0, 0
        for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
            cur = Path(dirpath)
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not is_sensitive_path(cur / d) and _within(cur / d, self.roots) is not None)
            for name in sorted(filenames):
                key, was_indexed = self._index_single_file(
                    conn, cur / name, base, is_extra=is_extra, existing=existing, has_pdf=has_pdf
                )
                if key is None:
                    continue
                seen.add(key)
                if was_indexed:
                    indexed += 1
                else:
                    skipped += 1
        prefix = _rel(scan_root, base)
        key_prefix = (f"{base.name}:{prefix}" if scan_root != base else f"{base.name}:") if is_extra else prefix
        removed = [
            p for p in existing
            if (scan_root == base or p == key_prefix or p.startswith(key_prefix + os.sep)) and p not in seen
        ]
        for p in removed:
            conn.execute("DELETE FROM entries WHERE path = ?", (p,))
            conn.execute("DELETE FROM knowledge_vectors WHERE path = ?", (p,))
            conn.execute("DELETE FROM files WHERE path = ?", (p,))
        conn.commit()
        return {"indexed": indexed, "skipped": skipped, "removed": len(removed), "entries": int(conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])}

    def index_all_roots(self) -> dict[str, int]:
        """Incrementally index every existing directory in self.roots."""
        total_indexed = total_skipped = total_removed = roots_indexed = 0
        for root in self.roots:
            if not root.is_dir():
                continue
            res = self.index_path(root)
            total_indexed += res["indexed"]
            total_skipped += res["skipped"]
            total_removed += res["removed"]
            roots_indexed += 1
        total_entries = int(self._conn_ok().execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        return {
            "indexed": total_indexed,
            "skipped": total_skipped,
            "removed": total_removed,
            "entries": total_entries,
            "roots_indexed": roots_indexed,
        }

    def _set_contract_meta(self, conn: sqlite3.Connection, dim: int) -> None:
        conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [
                ("embedding_model", self.semantic_model),
                ("embedding_dim", str(int(dim))),
                ("distance_metric", DISTANCE_METRIC),
                ("chunking_version", CHUNKING_VERSION),
            ],
        )

    def check_vector_contract(self, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        """Validate stored embedding contract against active runtime model/metric/chunking."""
        c = conn or self._conn_ok()
        vec_count = self._vector_count(c)
        if vec_count <= 0:
            return {"ok": True, "mismatch": False, "needs_reindex": False, "reason": "", "stored": {}}
        meta = _get_meta(c)
        stored_model = meta.get("embedding_model", "")
        stored_dim_raw = meta.get("embedding_dim", "")
        stored_metric = meta.get("distance_metric", "")
        stored_chunk = meta.get("chunking_version", "")
        row_models = {str(r[0]) for r in c.execute("SELECT DISTINCT embedding_model FROM knowledge_vectors")}
        row_dims = {int(r[0]) for r in c.execute("SELECT DISTINCT dim FROM knowledge_vectors")}
        stored_info = {
            "embedding_model": stored_model,
            "embedding_dim": int(stored_dim_raw) if stored_dim_raw.isdigit() else None,
            "distance_metric": stored_metric,
            "chunking_version": stored_chunk,
            "row_models": sorted(row_models),
            "row_dims": sorted(row_dims),
        }

        reason = ""
        if not stored_model or ("" in row_models):
            reason = "legacy unlabeled vectors missing embedding_model contract"
        elif stored_model != self.semantic_model or row_models != {self.semantic_model}:
            reason = f"embedding model mismatch (stored={stored_model or sorted(row_models)}, active={self.semantic_model})"
        elif stored_chunk != CHUNKING_VERSION:
            reason = f"chunking_version mismatch (stored={stored_chunk or 'none'}, active={CHUNKING_VERSION})"
        elif stored_metric != DISTANCE_METRIC:
            reason = f"distance_metric mismatch (stored={stored_metric or 'none'}, active={DISTANCE_METRIC})"
        elif len(row_dims) != 1:
            reason = f"inconsistent stored vector dimensions: {sorted(row_dims)}"
        elif stored_dim_raw.isdigit() and int(stored_dim_raw) not in row_dims:
            reason = f"embedding_dim meta mismatch (meta={stored_dim_raw}, rows={sorted(row_dims)})"
        else:
            expected_dim = next(iter(row_dims))
            bad_blob = c.execute(
                "SELECT 1 FROM knowledge_vectors WHERE length(vec) != ? LIMIT 1", (expected_dim * 4,)
            ).fetchone()
            if bad_blob is not None:
                reason = f"corrupted vector blob length detected (expected {expected_dim * 4} bytes)"

        mismatch = bool(reason)
        return {
            "ok": not mismatch,
            "mismatch": mismatch,
            "needs_reindex": mismatch,
            "reason": reason,
            "stored": stored_info,
        }

    def _index_vectors(self, conn: sqlite3.Connection, key: str, items: list[dict[str, Any]]) -> None:
        if not self.semantic_enabled or not items:
            conn.execute("DELETE FROM knowledge_vectors WHERE path = ?", (key,))
            return
        contract = self.check_vector_contract(conn)
        if contract["mismatch"]:
            # Refuse to mix vectors across incompatible contracts; keep old rows untouched until rebuild_vectors().
            print(f"[kb-semantic] contract mismatch ({contract['reason']}); skip vector update for {key}", file=sys.stderr, flush=True)
            return

        existing_rows = {
            str(r["entry_key"]): (str(r["content_hash"]), str(r["embedding_model"]), int(r["dim"]))
            for r in conn.execute(
                "SELECT entry_key, content_hash, embedding_model, dim FROM knowledge_vectors WHERE path = ?",
                (key,),
            )
        }
        desired_keys: set[str] = set()
        to_embed: list[tuple[str, dict[str, Any], str, str]] = []
        for i in items:
            ek = f"{key}:{i['line_start']}-{i['line_end']}:{i['symbol']}"
            desired_keys.add(ek)
            embed_text = f"{key} {i['symbol']} {i['summary']}"
            c_hash = _chunk_hash(embed_text)
            prev = existing_rows.get(ek)
            if prev is not None and prev[0] == c_hash and prev[1] == self.semantic_model and prev[2] > 0:
                continue
            to_embed.append((ek, i, embed_text, c_hash))

        stale_keys = [ek for ek in existing_rows if ek not in desired_keys]
        if stale_keys:
            conn.executemany("DELETE FROM knowledge_vectors WHERE entry_key = ?", [(ek,) for ek in stale_keys])
        if not to_embed:
            return

        try:
            vecs = embed_texts(
                [t[2] for t in to_embed],
                model_name=self.semantic_model,
                embedder=self._embedder,
                batch_size=DEFAULT_BATCH_SIZE,
            )
        except Exception as exc:
            print(f"[kb-semantic] skip vectors for {key}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return
        if not vecs:
            return

        dims = {len(v) for v in vecs}
        if len(dims) != 1 or 0 in dims:
            print(f"[kb-semantic] skip vectors for {key}: invalid dimensions {sorted(dims)}", file=sys.stderr, flush=True)
            return
        new_dim = next(iter(dims))
        stored_dim = contract["stored"].get("embedding_dim")
        if stored_dim is not None and int(stored_dim) != new_dim:
            print(
                f"[kb-semantic] dim mismatch for {key} (stored={stored_dim}, got={new_dim}); run rebuild_vectors()",
                file=sys.stderr,
                flush=True,
            )
            return

        rows = [
            (
                ek, key, int(i["line_start"]), int(i["line_end"]),
                str(i["symbol"]), str(i.get("kind") or "chunk"),
                _compact(str(i["summary"]), 500), new_dim, pack_vector(v),
                c_hash, self.semantic_model,
            )
            for (ek, i, _txt, c_hash), v in zip(to_embed, vecs)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO knowledge_vectors("
            "entry_key, path, line_start, line_end, symbol, kind, snippet, dim, vec, content_hash, embedding_model"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._set_contract_meta(conn, new_dim)

    def rebuild_vectors(self) -> dict[str, Any]:
        """Atomically rebuild all knowledge_vectors under the active embedding contract."""
        if not self.semantic_enabled:
            return {"ok": False, "rebuilt": 0, "reason": "semantic search disabled"}
        conn = self._conn_ok()
        entries = conn.execute(
            "SELECT path, symbol, kind, line_start, line_end, summary FROM entries ORDER BY path, line_start, id"
        ).fetchall()
        if not entries:
            with conn:
                conn.execute("DELETE FROM knowledge_vectors")
                conn.executemany(
                    "DELETE FROM meta WHERE key IN ('embedding_model', 'embedding_dim', 'distance_metric', 'chunking_version')"
                )
            return {"ok": True, "rebuilt": 0, "model": self.semantic_model, "dim": None}

        payloads = [
            (
                f"{r['path']}:{r['line_start']}-{r['line_end']}:{r['symbol']}",
                str(r["path"]), int(r["line_start"]), int(r["line_end"]),
                str(r["symbol"]), str(r["kind"] or "chunk"),
                str(r["summary"]), f"{r['path']} {r['symbol']} {r['summary']}",
            )
            for r in entries
        ]
        vecs = embed_texts(
            [p[7] for p in payloads],
            model_name=self.semantic_model,
            embedder=self._embedder,
            batch_size=DEFAULT_BATCH_SIZE,
        )
        if not vecs or len(vecs) != len(payloads):
            return {"ok": False, "rebuilt": 0, "reason": "embedder unavailable or returned incomplete vectors"}
        dims = {len(v) for v in vecs}
        if len(dims) != 1 or 0 in dims:
            raise ValueError(f"Incompatible vector dimensions during rebuild: {sorted(dims)}")
        new_dim = next(iter(dims))
        rows = [
            (
                p[0], p[1], p[2], p[3], p[4], p[5],
                _compact(p[6], 500), new_dim, pack_vector(v),
                _chunk_hash(p[7]), self.semantic_model,
            )
            for p, v in zip(payloads, vecs)
        ]
        # Single atomic transaction: any failure leaves prior knowledge_vectors & meta intact.
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM knowledge_vectors")
            conn.executemany(
                "INSERT INTO knowledge_vectors("
                "entry_key, path, line_start, line_end, symbol, kind, snippet, dim, vec, content_hash, embedding_model"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._set_contract_meta(conn, new_dim)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return {"ok": True, "rebuilt": len(rows), "model": self.semantic_model, "dim": new_dim}

    def _vector_count(self, conn: sqlite3.Connection) -> int:
        try:
            return int((conn.execute("SELECT COUNT(*) FROM knowledge_vectors").fetchone() or (0,))[0])
        except sqlite3.Error:
            return 0

    def semantic_info(self) -> dict[str, Any]:
        """Return semantic search status including vector_count and embedding contract health."""
        if self._embedder is not None:
            info = {"enabled": self.semantic_enabled, "available": self.semantic_enabled, "backend": "custom" if self.semantic_enabled else "fts5", "model": self.semantic_model, "reason": "injected embedder" if self.semantic_enabled else "disabled by config"}
        else:
            info = semantic_status(enabled=self.semantic_enabled, model_name=self.semantic_model)
        conn = self._conn_ok()
        info["vector_count"] = self._vector_count(conn)
        contract = self.check_vector_contract(conn)
        info["contract_mismatch"] = bool(contract["mismatch"])
        info["needs_reindex"] = bool(contract["needs_reindex"])
        info["mismatch_reason"] = str(contract["reason"])
        info["chunking_version"] = CHUNKING_VERSION
        info["distance_metric"] = DISTANCE_METRIC
        info["embedding_dim"] = contract["stored"].get("embedding_dim")
        return info

    def stats(self) -> dict[str, Any]:
        """Return per-root file counts, total entry count, vector count, and PDF/semantic flags."""
        conn = self._conn_ok()
        per_root = {
            str(r["root"]): int(r["cnt"])
            for r in conn.execute("SELECT root, COUNT(*) AS cnt FROM files GROUP BY root")
        }
        total_entries = int(conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        sem = self.semantic_info()
        return {
            "per_root": per_root,
            "total_files": sum(per_root.values()),
            "total_entries": total_entries,
            "vector_count": sem["vector_count"],
            "semantic": sem,
            "pdf_supported": pdf_supported(),
        }

    def _fts_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        raw_tokens = [t for t in _TOKEN_RE.findall(_split_identifiers(query or "")) if len(t) >= 2]
        if not raw_tokens or limit <= 0:
            return []
        filtered = [t for t in raw_tokens if t.lower() not in _STOPWORDS]
        terms = filtered or raw_tokens
        rows = self._conn_ok().execute(
            "SELECT e.path, e.symbol, e.kind, e.line_start, e.line_end, e.summary "
            "FROM entries_fts f JOIN entries e ON e.id = f.rowid "
            "WHERE entries_fts MATCH ? "
            "ORDER BY bm25(entries_fts, 3.0, 4.0, 1.0, 1.5, 1.5) LIMIT ?",
            (" OR ".join(f'"{t}"' for t in terms), limit * 3),
        ).fetchall()
        ranked = sorted(enumerate(rows), key=lambda pair: (_path_tier(pair[1]["path"]), pair[0]))[:limit]
        return [{"path": r["path"], "symbol": r["symbol"], "kind": r["kind"], "line_start": r["line_start"], "line_end": r["line_end"], "snippet": _compact(r["summary"], 500)} for _, r in ranked]

    def _vector_search(self, query: str, limit: int) -> list[dict[str, Any]] | None:
        conn = self._conn_ok()
        if not self.semantic_enabled or self._vector_count(conn) <= 0:
            return None
        contract = self.check_vector_contract(conn)
        if contract["mismatch"]:
            print(f"[kb-semantic] contract mismatch ({contract['reason']}); fallback to FTS5", file=sys.stderr, flush=True)
            return None
        try:
            q_vecs = embed_texts([query], model_name=self.semantic_model, embedder=self._embedder, batch_size=1)
        except Exception as exc:
            print(f"[kb-semantic] search fallback to FTS5: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return None
        if not q_vecs:
            return None
        q_dim = len(q_vecs[0])
        stored_dim = contract["stored"].get("embedding_dim")
        if stored_dim is not None and q_dim != int(stored_dim):
            print(
                f"[kb-semantic] query dim mismatch (stored={stored_dim}, query={q_dim}); fallback to FTS5",
                file=sys.stderr,
                flush=True,
            )
            return None
        rows = conn.execute("SELECT path, line_start, line_end, symbol, kind, snippet, vec FROM knowledge_vectors").fetchall()
        sims = cosine_scores(q_vecs[0], [bytes(r["vec"]) for r in rows])
        scored = [
            (sim, r) for sim, r in zip(sims, rows) if sim >= DEFAULT_SIM_FLOOR
        ]
        scored.sort(key=lambda pair: (-pair[0], _path_tier(pair[1]["path"])))
        top = scored[: max(limit * 3, 20)]
        return [
            {"path": r["path"], "symbol": r["symbol"], "kind": r["kind"], "line_start": r["line_start"], "line_end": r["line_end"], "snippet": r["snippet"], "score": round(float(sim), 6)}
            for sim, r in top
        ]

    def search(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        clean_q = (query or "").strip()
        if not clean_q or limit <= 0:
            return []
        cand_limit = max(limit * 3, 20)
        fts_hits = self._fts_search(clean_q, cand_limit if self.semantic_enabled else limit)
        vec_hits = self._vector_search(clean_q, limit) if self.semantic_enabled else None
        if vec_hits is None:
            return fts_hits[:limit]
        return rrf_merge(fts_hits, vec_hits, k=DEFAULT_RRF_K, limit=limit)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close(); self._conn = None

    def __enter__(self) -> KnowledgeIndex: return self
    def __exit__(self, *_exc: object) -> None: self.close()
