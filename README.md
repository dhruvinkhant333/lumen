# Lumen

Offline-first Fedora desktop AI companion (default starter persona: Aria).

## Quickstart & Bring Your Own Avatar (.vrm)

- **Local LLM:** Install Ollama and pull the default model with `ollama pull qwen3.5:4b`.
- **Avatar (.vrm):** Drop any VRM 0.x/1.0 avatar (e.g. from VRoid Studio) into `data/entities/aria/avatar.vrm`, or add custom companions in `Settings -> Assistant -> Companions`.
- **Optional Hybrid Semantic Search:** Install `fastembed` in `.venv` for CPU-only hybrid semantic search (BM25 + RRF); otherwise search runs cleanly on SQLite FTS5.
- **License:** MIT License ([`LICENSE`](LICENSE)).

## V1.0 Capabilities

- **Local Brain & Voice:** Ollama `qwen3.5:4b` inference with CPU-only Kokoro ONNX (`af_heart`) TTS, local Whisper `small.en` STT, and PipeWire audio.
- **3-Zone Glass Hub UI & VRM Avatar:** Local `127.0.0.1:8765` HTTP/SSE dashboard with offline VRM portrait stage, lip-sync, and expression beats (zero CDN URLs).
- **Multi-Root AST/PDF & Hybrid Semantic KB:** Incremental SQLite FTS5 indexing across Python AST, docs, and PDFs (`pdftotext`), paired with optional CPU-only semantic search (BM25 + RRF).
- **Voice Barge-In:** Immediate interrupt/stop support for live spoken turns over SSE.
- **3-Tier Revocable Approvals:** Code-enforced permission controls (`auto` / `ask` / `off`) with revocable grants and CSRF-protected UI mutations.
- **Async TaskCenter:** Non-blocking background job tracking inside the local companion UI.
- **On-Demand Screen Vision:** Optional local capture via `spectacle` + `ffmpeg`, analyzed only on explicit user request.
- **Hybrid Cloud Preview & Antigravity Context Pack:** Opt-in, secret-redacted cloud handoff and `data/context_pack.md` export with automatic local fallback.
- **Study Mode:** Structured Explore, Quiz, and Debug workflows grounded in local knowledge.
- **Drop-In Custom Tools:** Safe loader for user-defined local tools under repo guardrails.

## Quick Commands

```bash
# Preflight environment & GPU/voice/KB check
.venv/bin/python scripts/doctor.py
.venv/bin/python scripts/doctor.py --json
.venv/bin/python scripts/doctor.py --strict

# Install / preview / remove Fedora desktop launcher (no sudo)
python3 scripts/install_desktop_app.py --dry-run
python3 scripts/install_desktop_app.py
python3 scripts/install_desktop_app.py --uninstall

# Launch or stop the background companion server
./scripts/launch_companion.sh
./scripts/launch_companion.sh --stop

# Run live evaluation & automated test suite
.venv/bin/python scripts/eval_live.py
.venv/bin/python -m unittest discover -s tests
python3 -m unittest discover -s tests
```

## Key Docs & Layout

- `AGENTS.md` — repository rules and safety guardrails.
- `docs/DECISIONS.md` — locked architectural decisions.
- `scripts/doctor.py` — daily-driver preflight diagnostic CLI.
- `scripts/launch_companion.sh` — Fedora one-click app launcher (`OLLAMA_KEEP_ALIVE=5m`, persistent `FASTEMBED_CACHE_PATH`).
- `scripts/install_desktop_app.py` — user-level `.desktop` installer for KDE Plasma/Fedora.
