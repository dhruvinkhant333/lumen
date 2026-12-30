"""SQLite-backed async background job queue using stdlib ThreadPoolExecutor."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS background_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_background_jobs_created ON background_jobs(created_at DESC);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt_kb_summary(res: dict[str, Any]) -> str:
    return (
        f"Done: {int(res.get('indexed', 0))} indexed, "
        f"{int(res.get('skipped', 0))} skipped, "
        f"{int(res.get('entries', 0))} entries."
    )


def _fmt_reflect_summary(res: dict[str, Any]) -> str:
    status = str(res.get("status") or "ok")
    saved = len(res.get("lessons_saved") or [])
    if status == "ok":
        return f"Done: {saved} lesson(s) saved."
    return f"{status}: {res.get('reason') or 'no changes'}."


class TaskCenter:
    """Runs slow maintenance jobs asynchronously with SQLite status persistence."""

    def __init__(self, db_path: Path, max_workers: int = 2) -> None:
        self.db_path = Path(db_path)
        self._db_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="task-center")
        self._closed = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        with self._db_lock:
            with closing(self._connect()) as conn:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()

    def _update_job(self, job_id: str, status: str, detail: str = "", finished_at: str | None = None) -> None:
        with self._db_lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    "UPDATE background_jobs SET status = ?, detail = ?, finished_at = ? WHERE id = ?",
                    (status, detail[:400], finished_at, job_id),
                )
                conn.commit()

    def submit(
        self,
        kind: str,
        fn: Callable[[], Any],
        label: str = "",
        formatter: Callable[[Any], str] | None = None,
    ) -> dict[str, Any]:
        """Queue fn in the background executor and return the initial job record."""
        if self._closed:
            raise RuntimeError("TaskCenter is shut down.")
        job_id = secrets.token_hex(6)
        created_at = _utc_now()
        clean_kind = str(kind or "job").strip() or "job"
        clean_label = str(label or clean_kind).strip()
        job = {
            "id": job_id,
            "kind": clean_kind,
            "label": clean_label,
            "status": "queued",
            "detail": "",
            "created_at": created_at,
            "finished_at": None,
        }
        with self._db_lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    "INSERT INTO background_jobs(id, kind, label, status, detail, created_at, finished_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (job_id, clean_kind, clean_label, "queued", "", created_at, None),
                )
                conn.commit()

        def _runner() -> None:
            self._update_job(job_id, "running", "", None)
            try:
                out = fn()
                if formatter is not None:
                    detail = formatter(out)
                elif isinstance(out, str):
                    detail = out
                else:
                    detail = "Done."
                self._update_job(job_id, "done", detail, _utc_now())
            except Exception as exc:
                self._update_job(job_id, "error", f"{type(exc).__name__}: {exc}", _utc_now())

        self._executor.submit(_runner)
        return job

    def submit_kb_reindex(self, kb_db_path: Path, roots: tuple[Path, ...] | list[Path], *, semantic_enabled: bool = True, semantic_model: str = "BAAI/bge-small-en-v1.5") -> dict[str, Any]:
        """Run KnowledgeIndex.index_all_roots() in the background."""
        from assistant.knowledge.index import KnowledgeIndex

        def _run() -> dict[str, int]:
            with KnowledgeIndex(kb_db_path, tuple(roots), semantic_enabled=semantic_enabled, semantic_model=semantic_model) as kb:
                return kb.index_all_roots()

        return self.submit("kb_reindex", _run, label="Re-index knowledge base", formatter=_fmt_kb_summary)

    def submit_session_reflect(self, reflect_fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run session consolidation asynchronously."""
        return self.submit("session_reflect", reflect_fn, label="Reflect current session", formatter=_fmt_reflect_summary)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job record by id."""
        with self._db_lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT id, kind, label, status, detail, created_at, finished_at "
                    "FROM background_jobs WHERE id = ?",
                    (job_id,),
                ).fetchone()
                return dict(row) if row is not None else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent background jobs ordered newest first."""
        capped = max(1, min(int(limit), 100))
        with self._db_lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT id, kind, label, status, detail, created_at, finished_at "
                    "FROM background_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (capped,),
                ).fetchall()
                return [dict(r) for r in rows]

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the worker executor cleanly."""
        self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=True)
