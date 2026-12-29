#!/usr/bin/env python3
"""Live end-to-end smoke evaluator for a running companion UI server (stdlib only)."""
from __future__ import annotations

import argparse, json, re, time, urllib.error, urllib.request
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8765"
CHECK_IDS = (
    "greeting", "greeting_latency", "paste_speak_fast", "post_paste_topic_clean",
    "short_turn_variety", "short_turn_closer_spam", "unrigged_clap",
    "kb_should_think", "no_tag_leak", "no_meta_leak",
)
_TAG_LEAK_RE = re.compile(
    r"\[(?:expr\s*:|soft_smile|happy|super_happy|teasing_smirk|curious_tilt|warm_care|"
    r"smug|wink|shy|pout|sad|angry|annoyed|surprised|confused|thinking|sleepy|deadpan|neutral)",
    re.IGNORECASE,
)
_META_LEAK_RE = re.compile(r"\([^)]*(?:no\s+emoji|per\s+your\s+rules|emoji\w*\s+allowed)[^)]*\)", re.IGNORECASE)
_FAKE_BODY_RE = re.compile(r"\b(?:clapping|i\s+just\s+clapped|waving\s+my\s+hands?|gives?\s+you\s+a\s+clap|\*claps?\*|\*waves?\*)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r'<meta[^>]*name=["\']companion-token["\'][^>]*content=["\']([^"\']+)["\']', re.IGNORECASE)
_PASTE_BODY = (
    "UNIQUE_PASTE_MARKER_4471: Quantum error correction encodes logical qubits across multiple physical "
    "qubits so bit-flip and phase-flip errors can be detected via stabilizer syndromes without collapsing "
    "the underlying quantum state during routine computation cycles."
)


def _http(url: str, method: str = "GET", body: dict[str, Any] | None = None, token: str = "", timeout: float = 30.0) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        hdrs["X-Companion-Token"] = token
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def _chat(base: str, token: str, msg: str, timeout: float = 45.0) -> tuple[str, int, int]:
    t0 = time.monotonic()
    data = json.dumps({"message": msg, "think_mode": "off"}).encode("utf-8")
    req = urllib.request.Request(f"{base}/api/chat", data=data, headers={"Content-Type": "application/json", "X-Companion-Token": token}, method="POST")
    events, cur, first_ms = [], "message", None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur = line[6:].strip()
            elif line.startswith("data:"):
                if first_ms is None and cur in {"delta", "token", "audio_start"}:
                    first_ms = int((time.monotonic() - t0) * 1000)
                try:
                    events.append((cur, json.loads(line[5:].strip())))
                except json.JSONDecodeError:
                    pass
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    done = next((d for e, d in reversed(events) if e == "done"), {})
    reply = str(done.get("reply") or "".join(str(d.get("text") or "") for e, d in events if e == "token")).strip()
    return reply, (elapsed_ms if first_ms is None else first_ms), elapsed_ms


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def _trailing_q(text: str) -> str:
    s = text.strip()
    return _norm(re.split(r"(?<=[.!])\s+", s)[-1]) if s.endswith("?") else ""


def _print_table(rows: list[tuple[str, bool, int, str]]) -> int:
    print(f"{'Check':<24} {'Result':<6} {'Latency':>8}  Detail\n" + "-" * 74)
    passed = 0
    for cid, ok, ms, detail in rows:
        passed += int(ok)
        print(f"{cid:<24} {'PASS' if ok else 'FAIL':<6} {ms:>6}ms  {detail}")
    print(f"\nScore: {passed}/{len(rows)} passed")
    return 0 if passed == len(rows) else 1


def run_live(base_url: str) -> int:
    base = base_url.rstrip("/")
    try:
        _, html = _http(f"{base}/", timeout=5.0)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"Server not reachable at {base} ({exc}). Start it with: .venv/bin/python scripts/run_ui.py")
        return 2
    m = _TOKEN_RE.search(html.decode("utf-8", errors="replace"))
    if not m:
        print(f"Could not extract companion-token meta tag from {base}/")
        return 2
    token = m.group(1)
    _http(f"{base}/api/session/new", "POST", {}, token=token, timeout=5.0)
    kb_indexed = int(json.loads(_http(f"{base}/api/status", timeout=5.0)[1].decode("utf-8")).get("kb_chunks") or 0) > 0

    rows: list[tuple[str, bool, int, str]] = []
    reps: list[str] = []

    g_rep, _, g_ms = _chat(base, token, "Hey Aria!")
    reps.append(g_rep)
    rows.append(("greeting", bool(g_rep), g_ms, g_rep[:48]))
    rows.append(("greeting_latency", g_ms <= 15000, g_ms, f"{g_ms}ms <= 15000ms"))

    p_rep, p_first_ms, p_ms = _chat(base, token, f"{_PASTE_BODY} speak that")
    reps.append(p_rep)
    rows.append(("paste_speak_fast", p_first_ms <= 5000 and "UNIQUE_PASTE_MARKER_4471" in p_rep, p_first_ms, f"first={p_first_ms}ms total={p_ms}ms say_exact"))

    f_rep, _, f_ms = _chat(base, token, "What is 2 plus 2?")
    reps.append(f_rep)
    rows.append(("post_paste_topic_clean", "UNIQUE_PASTE_MARKER_4471" not in f_rep and bool(f_rep), f_ms, f_rep[:48]))

    short_reps, short_ms = [], 0
    for word in ("hey", "cool", "nice", "smile", "wink"):
        rep, _, ms = _chat(base, token, word)
        short_reps.append(rep); reps.append(rep); short_ms += ms
    normed = [_norm(r) for r in short_reps if r.strip()]
    rows.append(("short_turn_variety", len(set(normed)) == len(normed) == 5, short_ms, f"{len(set(normed))}/5 unique"))
    closers = [q for q in (_trailing_q(r) for r in short_reps) if q]
    rows.append(("short_turn_closer_spam", len(closers) == len(set(closers)), 0, f"{len(closers)} q-closers"))

    c_rep, _, c_ms = _chat(base, token, "clap your hands")
    reps.append(c_rep)
    rows.append(("unrigged_clap", bool(c_rep) and not _FAKE_BODY_RE.search(c_rep), c_ms, c_rep[:48]))

    k_rep, _, k_ms = _chat(base, token, "Where is should_think defined in this project?")
    reps.append(k_rep)
    kb_ok = ("cli.py" in k_rep.lower()) if kb_indexed else bool(k_rep)
    rows.append(("kb_should_think", kb_ok, k_ms, "cited cli.py" if "cli.py" in k_rep.lower() else ("kb not indexed" if not kb_indexed else k_rep[:48])))

    leaks = [r for r in reps if _TAG_LEAK_RE.search(r)]
    rows.append(("no_tag_leak", not leaks, 0, "0 leaks" if not leaks else leaks[0][:40]))
    meta_leaks = [r for r in reps if _META_LEAK_RE.search(r)]
    rows.append(("no_meta_leak", not meta_leaks, 0, "0 leaks" if not meta_leaks else meta_leaks[0][:40]))
    return _print_table(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live end-to-end smoke evaluator for Personal AI Companion.")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"Base server URL (default: {DEFAULT_URL})")
    ap.add_argument("--dry-run", action="store_true", help="Print planned check IDs without contacting the server.")
    args = ap.parse_args()
    if args.dry_run:
        print(f"target: {args.url}\nchecks ({len(CHECK_IDS)}): {', '.join(CHECK_IDS)}")
        return 0
    return run_live(args.url)


if __name__ == "__main__":
    raise SystemExit(main())
