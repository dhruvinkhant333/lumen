# Lumen

Offline-first Fedora desktop AI companion (default starter persona: Aria).

## Quickstart (Linux) & Bring Your Own Avatar (.vrm)

```bash
# One-command idempotent Linux setup (creates .venv, checks Ollama, runs doctor.py)
./scripts/setup.sh

# Dry check only (no .venv creation or installs), or skip desktop shortcut tip
./scripts/setup.sh --check
./scripts/setup.sh --no-desktop
```

- **Scope:** Tested on **Linux** desktops only (PipeWire preferred, with PulseAudio/ALSA fallbacks; screenshot capture via `spectacle`, `gnome-screenshot`, `grim`, or `scrot`).
- **Local LLM:** Install Ollama and pull the default model manually with `ollama pull qwen3.5:4b` (the setup script never auto-downloads large weights).
- **Avatar & Animations (`.vrm` / `.vrma`):** Drag and drop `.vrm` avatars or `.vrma` animations in `Settings -> Companions` (verified for `glTF` binary header, max 50 MiB, stored safely under `data/entities/`), or place an avatar directly at `data/entities/aria/avatar.vrm`.
- **Optional Hybrid Semantic Search:** Install `fastembed` in `.venv` for CPU-only hybrid semantic search (BM25 + RRF); otherwise search runs cleanly on SQLite FTS5.
- **License:** MIT License ([`LICENSE`](LICENSE)). App icon: [`lumen-icon.png`](src/assistant/ui/static/lumen-icon.png).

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
