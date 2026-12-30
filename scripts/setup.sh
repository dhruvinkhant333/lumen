#!/usr/bin/env bash
set -euo pipefail

# One-command idempotent Linux onboarding for Personal AI Companion (stdlib core).
# Scope: Linux desktop only (Fedora/Debian/Ubuntu/Arch with PipeWire, PulseAudio, or ALSA).
# Does NOT silently download large LLM/voice weights or install system packages.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
OLLAMA_MODEL="${COMPANION_OLLAMA_MODEL:-qwen3.5:4b}"
OLLAMA_URL="${COMPANION_OLLAMA_URL:-http://127.0.0.1:11434}"

CHECK_ONLY=0
NO_DESKTOP=0

usage() {
    cat <<'EOF'
Usage: ./scripts/setup.sh [--check] [--no-desktop]

Options:
  --check       Inspect environment without creating .venv or installing packages.
  --no-desktop  Skip optional desktop launcher instructions.
  -h, --help    Show this help message.
EOF
}

for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --no-desktop) NO_DESKTOP=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

echo "== Personal AI Companion Linux Setup =="
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "WARN: This setup script is tested on Linux only (detected: $(uname -s))."
fi

# 1. Verify Python 3.11+
if ! command -v python3 >/dev/null 2>&1; then
    echo "FAIL: python3 is not installed. Install Python 3.11+ and re-run." >&2
    exit 1
fi
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "FAIL: Python 3.11+ required (found $PY_VER)." >&2
    exit 1
fi
echo "PASS: python3 $PY_VER"

# 2. Create or reuse .venv
if [[ -x "$VENV_PY" ]]; then
    echo "PASS: reusing existing .venv ($VENV_PY)"
elif [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "WARN: .venv not found (would create with python3 -m venv .venv)"
else
    echo "Creating virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
    echo "PASS: created .venv"
fi

# 3. Install project requirements only if present (core runs on pure Python stdlib)
REQ_FILE=""
for cand in "$REPO_ROOT/requirements.txt" "$REPO_ROOT/pyproject.toml"; do
    if [[ -f "$cand" ]]; then
        REQ_FILE="$cand"
        break
    fi
done
if [[ -n "$REQ_FILE" && "$CHECK_ONLY" -eq 0 && -x "$VENV_PY" ]]; then
    if [[ "$(basename "$REQ_FILE")" == "requirements.txt" ]]; then
        echo "Installing dependencies from requirements.txt..."
        "$VENV_PY" -m pip install -r "$REQ_FILE"
    else
        echo "Installing editable package from pyproject.toml..."
        "$VENV_PY" -m pip install -e "$REPO_ROOT"
    fi
elif [[ -z "$REQ_FILE" ]]; then
    echo "PASS: pure Python stdlib core (no required pip dependencies)."
fi

# 4. Check Ollama & required local model (never auto-pull)
if command -v ollama >/dev/null 2>&1; then
    echo "PASS: ollama CLI found ($(command -v ollama))"
else
    echo "WARN: ollama CLI not found. Install Ollama from https://ollama.com before running local chat."
fi
if python3 - "$OLLAMA_URL" "$OLLAMA_MODEL" <<'PY'
import json, sys, urllib.error, urllib.request
url, target = sys.argv[1].rstrip("/") + "/api/tags", sys.argv[2]
try:
    with urllib.request.urlopen(url, timeout=2.0) as resp:
        models = [str(m.get("name") or "") for m in json.loads(resp.read().decode("utf-8")).get("models", []) if isinstance(m, dict)]
except (urllib.error.URLError, TimeoutError, OSError, ValueError):
    print(f"WARN: Ollama daemon unreachable at {url}. Start it (e.g. 'ollama serve'), then run: ollama pull {target}")
    raise SystemExit(0)
found = any(m == target or m == f"{target}:latest" or m.split(":", 1)[0] == target for m in models)
if found:
    print(f"PASS: Ollama model '{target}' is installed.")
else:
    print(f"WARN: Ollama model '{target}' not found. Run manually: ollama pull {target}")
PY
then
    true
fi

# 5. Run preflight diagnostics
DOCTOR_PY="$VENV_PY"
[[ -x "$DOCTOR_PY" ]] || DOCTOR_PY="python3"
echo ""
echo "== Preflight Diagnostics (scripts/doctor.py) =="
"$DOCTOR_PY" "$REPO_ROOT/scripts/doctor.py" || true

# 6. Print next steps
echo ""
echo "== Next Steps =="
echo "Launch UI:            ./scripts/launch_companion.sh"
echo "Stop UI server:       ./scripts/launch_companion.sh --stop"
if [[ "$NO_DESKTOP" -eq 0 ]]; then
    echo "Desktop shortcut:     python3 scripts/install_desktop_app.py  (add --dry-run to preview)"
fi
echo "Avatar/animation UI:  Settings -> Companions (drag & drop .vrm or .vrma)"
