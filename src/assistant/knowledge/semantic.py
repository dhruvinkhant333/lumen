"""Optional CPU-only singleton embedder & Reciprocal Rank Fusion (pure stdlib fallback)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import threading
from array import array
from collections.abc import Callable, Sequence
from typing import Any

DEFAULT_SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"
CHUNKING_VERSION = "chunk-v1"
DISTANCE_METRIC = "cosine"
# Empirically calibrated on tests/fixtures/rag_eval_en.json with bge-small-en-v1.5:
# cuts vector-only negative FP rate from 1.000 (at 0.25) to 0.000 and hybrid FP to 0.250
# while holding hybrid R@3=0.958, MRR=0.917.
DEFAULT_SIM_FLOOR = 0.62
DEFAULT_RRF_K = 60
DEFAULT_BATCH_SIZE = 32

EmbedFn = Callable[[list[str]], list[list[float]]]

_LOCK = threading.Lock()
_EMBEDDER: EmbedFn | None = None
_EMBEDDER_MODEL: str = ""
_CUSTOM_EMBEDDER: EmbedFn | None = None
_LAST_ERROR: str = ""


def build_onnx_session_options() -> Any | None:
    """Build memory-capped CPU ONNX SessionOptions (disables 16GB-host arena leak)."""
    try:
        ort = importlib.import_module("onnxruntime")
    except Exception:
        return None
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 2
    return opts


def set_embedder_for_tests(fn: EmbedFn | None, *, model: str = DEFAULT_SEMANTIC_MODEL) -> None:
    """Inject or clear a mock embedder callable for offline unit tests."""
    global _CUSTOM_EMBEDDER, _EMBEDDER_MODEL, _LAST_ERROR
    with _LOCK:
        _CUSTOM_EMBEDDER = fn
        _LAST_ERROR = ""
        if fn is not None:
            _EMBEDDER_MODEL = model


def _fastembed_installed() -> bool:
    try:
        return importlib.util.find_spec("fastembed") is not None
    except (ImportError, ValueError):
        return False


def get_singleton_embedder(model_name: str = DEFAULT_SEMANTIC_MODEL) -> EmbedFn | None:
    """Return the process-global CPU-only embedder singleton, or None if unavailable."""
    global _EMBEDDER, _EMBEDDER_MODEL, _LAST_ERROR
    with _LOCK:
        if _CUSTOM_EMBEDDER is not None:
            return _CUSTOM_EMBEDDER
        if _EMBEDDER is not None and _EMBEDDER_MODEL == model_name:
            return _EMBEDDER
        if not _fastembed_installed():
            _LAST_ERROR = "fastembed not installed"
            return None
        try:
            fastembed = importlib.import_module("fastembed")
            sess_opts = build_onnx_session_options()
            params = inspect.signature(fastembed.TextEmbedding.__init__).parameters
            kwargs: dict[str, Any] = {"model_name": model_name, "providers": ["CPUExecutionProvider"]}
            if "threads" in params:
                kwargs["threads"] = 2
            if sess_opts is not None:
                for opt_key in ("session_options", "sess_options"):
                    if opt_key in params:
                        kwargs[opt_key] = sess_opts
                        break
            model = fastembed.TextEmbedding(**kwargs)
            _EMBEDDER = lambda texts: [[float(x) for x in v] for v in model.embed(list(texts), batch_size=DEFAULT_BATCH_SIZE)]
            _EMBEDDER_MODEL, _LAST_ERROR = model_name, ""
            return _EMBEDDER
        except Exception as exc:
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            return None


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of vec (zeros stay zeros)."""
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(v * v for v in vals))
    return [0.0] * len(vals) if norm <= 1e-12 else [v / norm for v in vals]


def pack_vector(vec: Sequence[float]) -> bytes:
    """L2-normalize and pack floats into little-endian float32 BLOB bytes."""
    return array("f", l2_normalize(vec)).tobytes()


def unpack_vector(blob: bytes) -> array[float]:
    """Unpack float32 BLOB bytes into a stdlib array('f')."""
    arr = array("f"); arr.frombytes(blob); return arr


def embed_texts(
    texts: Sequence[str],
    *,
    model_name: str = DEFAULT_SEMANTIC_MODEL,
    embedder: EmbedFn | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]] | None:
    """Embed texts in small batches and return L2-normalized float vectors."""
    items = list(texts)
    if not items:
        return []
    fn = embedder if embedder is not None else get_singleton_embedder(model_name)
    if fn is None:
        return None
    out: list[list[float]] = []
    step = max(1, int(batch_size))
    for i in range(0, len(items), step):
        batch = items[i : i + step]
        vecs = fn(batch)
        if len(vecs) != len(batch):
            raise ValueError(f"Embedder returned {len(vecs)} vectors for {len(batch)} texts")
        out.extend(l2_normalize(v) for v in vecs)
    return out


def cosine_scores(query_vec: Sequence[float], doc_blobs: Sequence[bytes]) -> list[float]:
    """Compute cosine similarity between normalized query_vec and packed doc_blobs."""
    if not doc_blobs:
        return []
    q = l2_normalize(query_vec)
    if importlib.util.find_spec("numpy") is not None:
        try:
            np = importlib.import_module("numpy")
            q_arr = np.asarray(q, dtype=np.float32)
            rows = [np.frombuffer(b, dtype=np.float32) for b in doc_blobs]
            if all(r.shape == q_arr.shape for r in rows):
                return [float(x) for x in (np.vstack(rows) @ q_arr)]
        except Exception:
            pass
    q_len = len(q)
    return [
        float(sum(a * b for a, b in zip(q, vec))) if len(vec := unpack_vector(blob)) == q_len else 0.0
        for blob in doc_blobs
    ]


def rrf_merge(
    fts_hits: Sequence[dict[str, Any]],
    vec_hits: Sequence[dict[str, Any]],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fuse BM25 FTS5 hits and vector hits via Reciprocal Rank Fusion."""
    if limit <= 0:
        return []
    k_val, merged, scores, order = max(1, int(k)), {}, {}, {}
    for hit_list in (fts_hits, vec_hits):
        for rank, hit in enumerate(hit_list, start=1):
            key = (str(hit.get("path") or ""), int(hit.get("line_start") or 0), int(hit.get("line_end") or 0))
            if key not in merged:
                merged[key], scores[key], order[key] = dict(hit), 0.0, len(order)
            scores[key] += 1.0 / (k_val + rank)
    ranked_keys = sorted(merged.keys(), key=lambda key: (-scores[key], order[key]))[:limit]
    return [{**merged[key], "score": round(scores[key], 6)} for key in ranked_keys]


def semantic_status(
    *,
    enabled: bool = True,
    model_name: str = DEFAULT_SEMANTIC_MODEL,
) -> dict[str, Any]:
    """Report optional semantic search availability without downloading or loading models."""
    with _LOCK:
        custom = _CUSTOM_EMBEDDER is not None
        loaded = _EMBEDDER is not None and _EMBEDDER_MODEL == model_name
        last_err = _LAST_ERROR
    if not enabled:
        return {"enabled": False, "available": False, "backend": "fts5", "model": model_name, "reason": "disabled by config"}
    if custom:
        return {"enabled": True, "available": True, "backend": "custom", "model": model_name, "reason": "injected test embedder"}
    if loaded or _fastembed_installed():
        return {"enabled": True, "available": True, "backend": "fastembed-cpu", "model": model_name, "reason": "ready" if loaded else "installed (lazy CPU load)"}
    return {"enabled": True, "available": False, "backend": "fts5", "model": model_name, "reason": last_err or "fastembed not installed"}
