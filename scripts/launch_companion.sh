#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="http://127.0.0.1:8765"
DATA_DIR="$REPO_ROOT/data"
PID_FILE="$DATA_DIR/companion.pid"
LOG_FILE="$DATA_DIR/launcher.log"

export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-5m}"
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$HOME/.cache/fastembed}"

is_ready() {
    if command -v curl >/dev/null 2>&1; then
        curl -sf --max-time 1 "$URL/api/status" >/dev/null 2>&1
    else
        python3 - "$URL/api/status" <<'PY' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen(sys.argv[1], timeout=1).read()
PY
    fi
}

stop_server() {
    if [[ ! -f "$PID_FILE" ]]; then
        echo "No launcher PID file found ($PID_FILE)."
        return 0
    fi
    local pid
    pid="$(tr -d '[:space:]' < "$PID_FILE")"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        if [[ -r "/proc/$pid/cmdline" ]] && ! tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "run_ui.py"; then
            echo "PID $pid is not run_ui.py; removing stale PID file."
            rm -f "$PID_FILE"
            return 0
        fi
        kill -TERM "$pid" 2>/dev/null || true
        for _ in 1 2 3 4 5 6; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
        echo "Stopped Personal AI Companion server (PID $pid)."
    else
        echo "Server PID ${pid:-unknown} is not running; cleaning up PID file."
    fi
    rm -f "$PID_FILE"
}

open_app_window() {
    if command -v brave-browser >/dev/null 2>&1; then
        nohup brave-browser --app="$URL" >/dev/null 2>&1 &
    elif command -v chromium >/dev/null 2>&1; then
        nohup chromium --app="$URL" >/dev/null 2>&1 &
    elif command -v google-chrome >/dev/null 2>&1; then
        nohup google-chrome --app="$URL" >/dev/null 2>&1 &
    elif command -v xdg-open >/dev/null 2>&1; then
        nohup xdg-open "$URL" >/dev/null 2>&1 &
    else
        echo "Open $URL in your browser (no desktop browser launcher found)." >&2
        return 1
    fi
}

if [[ "${1:-}" == "--stop" ]]; then
    stop_server
    exit 0
fi

if ! is_ready; then
    mkdir -p "$DATA_DIR"
    PY_BIN="$REPO_ROOT/.venv/bin/python"
    [[ -x "$PY_BIN" ]] || PY_BIN="python3"
    nohup "$PY_BIN" "$REPO_ROOT/scripts/run_ui.py" --no-browser >> "$LOG_FILE" 2>&1 < /dev/null &
    SERVER_PID=$!
    echo "$SERVER_PID" > "$PID_FILE"

    READY=0
    for _ in $(seq 1 24); do
        if is_ready; then
            READY=1
            break
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            rm -f "$PID_FILE"
            echo "Server exited early. See $LOG_FILE" >&2
            exit 1
        fi
        sleep 0.5
    done
    if [[ "$READY" -ne 1 ]]; then
        echo "Timed out waiting for $URL (see $LOG_FILE)" >&2
        exit 1
    fi
fi

open_app_window
