#!/usr/bin/env python3
"""Daily-driver preflight diagnostic tool for Personal AI Companion (stdlib only)."""

from __future__ import annotations

import argparse, contextlib, importlib.util, json, os, shutil, sqlite3, sys, urllib.error, urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from assistant.actions.platform_adapters import detect_audio_backend, detect_capture_adapter  # noqa: E402
from assistant.actions.tools import get_system_health  # noqa: E402
from assistant.config import Config, load_config  # noqa: E402
from assistant.hardware import own_vram_mib_from_ps, probe_hardware, resolve_hardware_profile  # noqa: E402
from assistant.knowledge.semantic import semantic_status  # noqa: E402
from assistant.models.ollama_client import OllamaClient  # noqa: E402


def _item(name: str, status: str, detail: str, *, critical: bool = False) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, "critical": critical}


def _hf_cache_dir() -> Path:
    if env := os.environ.get("HF_HOME", "").strip():
        return Path(env) / "hub"
    return Path(os.environ.get("XDG_CACHE_HOME", "").strip() or (Path.home() / ".cache")) / "huggingface" / "hub"


def _check_python() -> dict[str, Any]:
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if Path(sys.prefix).resolve() == (REPO_ROOT / ".venv").resolve():
        return _item("Python & venv", "PASS", f"Python {ver} (.venv active)", critical=True)
    if venv_py.is_file():
        return _item("Python & venv", "PASS", f"Python {ver} (.venv ready at .venv/bin/python)", critical=True)
    return _item("Python & venv", "WARN", f"Python {ver} (system only; .venv not found)", critical=True)


def _check_ollama(cfg: Config, *, strict: bool) -> list[dict[str, Any]]:
    ka = os.environ.get("OLLAMA_KEEP_ALIVE", "").strip()
    ka_item = _item("Ollama keep-alive", "PASS" if ka else "WARN", f"OLLAMA_KEEP_ALIVE={ka}" if ka else "OLLAMA_KEEP_ALIVE unset (recommend 5m)")
    try:
        with urllib.request.urlopen(f"{cfg.endpoint.rstrip('/')}/api/tags", timeout=2.5) as resp:
            models = [str(m.get("name") or "") for m in json.loads(resp.read().decode("utf-8")).get("models", []) if isinstance(m, dict)]
        target = cfg.model
        found = any(m == target or m == f"{target}:latest" or m.split(":", 1)[0] == target for m in models)
        model_item = _item(f"Model ({target})", "PASS" if found else ("FAIL" if strict else "WARN"), "installed" if found else "not found in /api/tags", critical=strict)
        return [_item("Ollama daemon", "PASS", f"reachable at {cfg.endpoint}", critical=strict), model_item, ka_item]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        sev = "FAIL" if strict else "WARN"
        return [
            _item("Ollama daemon", sev, f"unreachable at {cfg.endpoint} ({exc})", critical=strict),
            _item(f"Model ({cfg.model})", sev, "skipped (daemon unreachable)", critical=strict),
            ka_item,
        ]


def _check_gpu(cfg: Config) -> dict[str, Any]:
    try:
        gpu = get_system_health(cfg).get("gpu", {})
    except Exception as exc:
        return _item("GPU (RTX 3050)", "WARN", f"check error: {exc}")
    if not gpu.get("available"):
        return _item("GPU (RTX 3050)", "WARN", "nvidia-smi unavailable")
    pstate = str(gpu.get("pstate") or "?").upper()
    temp = f"{gpu.get('temp_c')}C" if gpu.get("temp_c") is not None else "?C"
    detail = f"{pstate}, VRAM {gpu.get('vram_used_mib')}/{gpu.get('vram_total_mib')} MiB, Temp {temp}"
    return _item("GPU (RTX 3050)", "WARN" if pstate == "P5" else "PASS", f"{detail}{' (P5 throttle)' if pstate == 'P5' else ''}")


def _check_voice(cfg: Config) -> list[dict[str, Any]]:
    from assistant.voice.vad import DEFAULT_VAD_MODEL_REL, detect_pipewire_aec, evaluate_barge_in_gate

    k_model, k_voices = Path(cfg.voice_kokoro_model_path), Path(cfg.voice_kokoro_voices_path)
    k_model = k_model if k_model.is_absolute() else cfg.workspace_root / k_model
    k_voices = k_voices if k_voices.is_absolute() else cfg.workspace_root / k_voices
    kokoro_ok = k_model.is_file() and k_voices.is_file()
    whisper_small = (_hf_cache_dir() / "models--Systran--faster-whisper-small.en").is_dir() or (cfg.workspace_root / "models" / "whisper" / "small.en").is_dir()
    audio = detect_audio_backend(which_fn=shutil.which)
    audio_ready = bool(audio["record_tool"] and audio["play_tool"])
    audio_detail = f"backend={audio['backend']}, rec={audio['record_tool'] or 'none'}, play={audio['play_tool'] or 'none'}, stream={audio['stream_tool'] or 'wav-fallback'}"
    vad_model = cfg.workspace_root / DEFAULT_VAD_MODEL_REL
    ort_ok = importlib.util.find_spec("onnxruntime") is not None
    vad_backend = "silero_onnx" if (vad_model.is_file() and ort_ok) else "energy_fallback"
    gate = evaluate_barge_in_gate(cfg)
    aec = detect_pipewire_aec()
    vad_status = "WARN" if gate["blocked_reason"] == "speaker_aec_experimental_required" else "PASS"
    vad_state = "on" if gate["enabled"] else ("blocked" if gate["blocked_reason"] == "speaker_aec_experimental_required" else "off")
    vad_detail = (
        f"barge_in={vad_state} (mode={gate['mode']}), vad={vad_backend} "
        f"(model={'present' if vad_model.is_file() else 'optional/absent'}, ort={ort_ok}), "
        f"pipewire_aec={'available' if aec['available'] else 'absent'} ({aec['detail']})"
    )
    return [
        _item("Kokoro ONNX", "PASS" if kokoro_ok else "WARN", "model + voices ready" if kokoro_ok else f"missing {k_model.name}/{k_voices.name}"),
        _item("Whisper small.en", "PASS" if whisper_small else "WARN", f"small.en cached={whisper_small}, pkg={importlib.util.find_spec('faster_whisper') is not None}"),
        _item("PipeWire audio", "PASS" if audio_ready else "WARN", audio_detail),
        _item("VAD / Barge-in", vad_status, vad_detail),
    ]


def _check_desktop_utils() -> list[dict[str, Any]]:
    pdf, ff = shutil.which("pdftotext"), shutil.which("ffmpeg")
    cap = detect_capture_adapter(which_fn=shutil.which)
    cap_name = cap.name if cap else "none"
    return [
        _item("PDF KB (pdftotext)", "PASS" if pdf else "WARN", pdf or "missing (PDF indexing disabled)"),
        _item("Vision (spectacle+ffmpeg)", "PASS" if (cap and ff) else "WARN", f"adapter={cap_name}, ffmpeg={bool(ff)}"),
    ]


def _check_knowledge(cfg: Config) -> dict[str, Any]:
    from assistant.knowledge.semantic import CHUNKING_VERSION, DISTANCE_METRIC

    db_path, entries, vectors = cfg.knowledge_db_path, 0, 0
    mismatch_reason = ""
    if db_path.is_file():
        try:
            with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
                entries = int((conn.execute("SELECT COUNT(*) FROM entries").fetchone() or (0,))[0])
                meta = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key, value FROM meta")} if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone() else {}
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_vectors'").fetchone():
                    vectors = int((conn.execute("SELECT COUNT(*) FROM knowledge_vectors").fetchone() or (0,))[0])
                    if vectors > 0 and cfg.knowledge_semantic_enabled:
                        stored_model = meta.get("embedding_model", "")
                        stored_chunk = meta.get("chunking_version", "")
                        stored_metric = meta.get("distance_metric", "")
                        if not stored_model:
                            mismatch_reason = "legacy unlabeled vectors (run Re-index KB / rebuild_vectors)"
                        elif stored_model != cfg.knowledge_semantic_model:
                            mismatch_reason = f"embedding model mismatch ({stored_model} != {cfg.knowledge_semantic_model}; run Re-index KB / rebuild_vectors)"
                        elif stored_chunk and stored_chunk != CHUNKING_VERSION:
                            mismatch_reason = f"chunking_version mismatch ({stored_chunk} != {CHUNKING_VERSION}; run Re-index KB / rebuild_vectors)"
                        elif stored_metric and stored_metric != DISTANCE_METRIC:
                            mismatch_reason = f"distance_metric mismatch ({stored_metric} != {DISTANCE_METRIC}; run Re-index KB / rebuild_vectors)"
        except sqlite3.Error as exc:
            return _item("Knowledge DB", "WARN", f"read error: {exc}")
    sem = semantic_status(enabled=cfg.knowledge_semantic_enabled, model_name=cfg.knowledge_semantic_model)
    detail = f"{entries} entries, {vectors} vectors, semantic={sem['backend']} ({sem['reason']})"
    if mismatch_reason:
        return _item("Knowledge DB", "WARN", f"{detail} | {mismatch_reason}")
    return _item("Knowledge DB", "PASS" if db_path.is_file() else "WARN", detail if db_path.is_file() else f"not initialized ({detail})")


def _check_hardware_profile(cfg: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    snap = probe_hardware()
    ps_info = OllamaClient(cfg.endpoint, cfg.model, keep_alive=cfg.ollama_keep_alive).ps(timeout_s=1.0)
    own_vram = own_vram_mib_from_ps(ps_info)
    prof = resolve_hardware_profile(
        snap,
        override=cfg.hardware_profile_override,
        safe_mode=cfg.hardware_safe_mode,
        reserve_mib=cfg.hardware_vram_reserve_mib,
        own_vram_mib=own_vram,
    )
    tips = prof.get("throttle_guidance") or []
    own_note = f", own Ollama {own_vram} MiB" if own_vram > 0 else ""
    detail = (
        f"{prof['profile']} (usable VRAM {prof['usable_vram_mb']} MiB, "
        f"reserve {prof['reserve_vram_mb']} MiB{own_note}, auto_apply={cfg.hardware_auto_apply})"
    )
    if tips:
        detail += f" | {tips[0]}"
    status = "WARN" if tips else "PASS"
    return _item("Hardware profile", status, detail), prof


def run_diagnostics(*, strict: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = [_check_python()]
    try:
        cfg = load_config(REPO_ROOT)
    except Exception as exc:
        checks.append(_item("Config", "FAIL", f"failed to load config: {exc}", critical=True))
        return {"ok": False, "strict": strict, "checks": checks}
    checks.extend(_check_ollama(cfg, strict=strict))
    checks.append(_check_gpu(cfg))
    hw_item, hw_profile = _check_hardware_profile(cfg)
    checks.append(hw_item)
    checks.extend(_check_voice(cfg))
    checks.extend(_check_desktop_utils())
    checks.append(_check_knowledge(cfg))
    mcp_detail = f"enabled ({len(cfg.mcp_servers)} server(s))" if cfg.mcp_enabled else "disabled (opt-in)"
    checks.append(_item("MCP stdio", "PASS", mcp_detail))
    from assistant.memory.sleep_agent import sleep_agent_status
    sa = sleep_agent_status(cfg)
    sa_detail = (
        f"enabled (idle={sa['idle_minutes']}m, min_conf={sa['min_confidence']:.2f}, pending={sa['pending_count']})"
        if sa["enabled"] else "disabled (opt-in)"
    )
    checks.append(_item("SleepAgent curator", "PASS", sa_detail))
    return {
        "ok": not any(c["status"] == "FAIL" and c.get("critical") for c in checks),
        "strict": strict,
        "hardware_profile": hw_profile,
        "checks": checks,
    }


def _print_table(report: dict[str, Any]) -> None:
    print(f"{'STATUS':<6}  {'CHECK':<26}  DETAIL\n" + "-" * 78)
    for c in report["checks"]:
        print(f"{c['status']:<6}  {c['name']:<26}  {c['detail']}")
    counts = {s: sum(1 for c in report["checks"] if c["status"] == s) for s in ("PASS", "WARN", "FAIL")}
    print("-" * 78 + f"\nSummary: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL (strict={report['strict']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight health check for Personal AI Companion.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    parser.add_argument("--strict", action="store_true", help="Treat unreachable Ollama/model as critical FAIL.")
    args = parser.parse_args(argv)
    report = run_diagnostics(strict=args.strict)
    print(json.dumps(report, indent=2)) if args.json else _print_table(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
