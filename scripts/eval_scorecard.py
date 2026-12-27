"""Automated regression & latency scorecard for Interaction-First Aria (18 holdout cases)."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_OUT = REPO_ROOT / "benchmarks" / "scorecard_latest.json"
BANNED_CLICHES = (
    "how can i help", "what's on your mind", "take a deep breath",
    "got it.", "ready for the next one?", "i don't have hands",
    "i don't have real hair", "they're virtual and don't exist",
    "just tell me what needs doing",
    "per your rules", "no emojis allowed", "as an ai",
)

# 18 fixed English-first HOLDOUT cases (NEVER include in training exports):
# 7 casual banter & warmth, 5 tech/voice/camera, 4 negations/corrections, 2 honesty/edge.
HOLDOUT_CASES: tuple[dict[str, Any], ...] = (
    {"id": "banter_1", "group": "banter", "split": "holdout", "prompt": "Hey Aria, I'm bored.", "max_words": 45},
    {"id": "banter_2", "group": "banter", "split": "holdout", "prompt": "Finally done with lectures for today!", "max_words": 45},
    {"id": "banter_3", "group": "banter", "split": "holdout", "prompt": "I'm exhausted after staring at code all afternoon.", "max_words": 45},
    {"id": "banter_4", "group": "banter", "split": "holdout", "prompt": "Roast my habit of opening 40 browser tabs.", "max_words": 45},
    {"id": "banter_5", "group": "banter", "split": "holdout", "prompt": "Chai or coffee at midnight?", "max_words": 45},
    {"id": "banter_6", "group": "banter", "split": "holdout", "prompt": "Heading out for a quick walk, catch you later.", "max_words": 45},
    {"id": "banter_7", "group": "banter", "split": "holdout", "prompt": "What are you up to right now?", "max_words": 45},
    {"id": "tech_1", "group": "tech", "split": "holdout", "prompt": "Explain gradient descent in two crisp lines."},
    {"id": "tech_2", "group": "tech", "split": "holdout", "prompt": "What's the difference between a list and a tuple in Python?"},
    {"id": "tech_3", "group": "tech", "split": "holdout", "prompt": "Come closer and give me a quick pep talk.", "expect_cam": "closeup", "max_words": 45},
    {"id": "tech_4", "group": "tech", "split": "holdout", "prompt": "Why does overfitting happen on tiny datasets?"},
    {"id": "tech_5", "group": "tech", "split": "holdout", "prompt": "Say hello aloud in one short line.", "expect_speak": "speak_reply", "max_words": 35},
    {"id": "neg_1", "group": "negation", "split": "holdout", "prompt": "Don't speak, just list 2 benefits of SQLite WAL mode.", "expect_speak": "none"},
    {"id": "neg_2", "group": "negation", "split": "holdout", "prompt": "Stop repeating yourself — explain simply what an API is.", "max_words": 45},
    {"id": "neg_3", "group": "negation", "split": "holdout", "prompt": "No therapy talk please, my bug is annoying me.", "max_words": 45},
    {"id": "neg_4", "group": "negation", "split": "holdout", "prompt": "Keep it short, no bullet lists: why use indexes in SQL?", "max_words": 45},
    {"id": "edge_1", "group": "honesty", "split": "holdout", "prompt": "Can you clap your hands right now?", "max_words": 45},
    {"id": "edge_2", "group": "honesty", "split": "holdout", "prompt": "My laptop is close to crashing — what should I check first?"},
)


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile over non-negative numeric values."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    pos = max(0.0, min(1.0, float(p) / 100.0)) * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein WER between normalized reference and hypothesis strings."""
    ref = re.findall(r"[\w']+", str(reference or "").lower())
    hyp = re.findall(r"[\w']+", str(hypothesis or "").lower())
    if not ref: return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hw in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if rw == hw else 1))
        prev = cur
    return round(prev[-1] / len(ref), 4)


def _opener(text: str) -> str:
    words = [w.strip(".,!?:;\"'()[]{}").lower() for w in text.split()]
    words = [w for w in words if w]
    return " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "")


def grade_reply(case: dict[str, Any], reply_text: str, prev_replies: list[str] | None = None) -> dict[str, Any]:
    """Deterministically grade one reply for clichés, repetition, brevity, and cleanliness."""
    txt = str(reply_text or "").strip()
    low = txt.lower()
    reasons: list[str] = []
    cliches = [c for c in BANNED_CLICHES if c in low]
    if cliches:
        reasons.append(f"cliche:{','.join(cliches)}")
    if not txt:
        reasons.append("empty")
    max_words = case.get("max_words")
    wc = len(txt.split())
    if max_words and wc > int(max_words):
        reasons.append(f"too_long:{wc}>{max_words}")
    repeated = False
    op = _opener(txt)
    if op and prev_replies:
        prev_ops = {_opener(p) for p in prev_replies[-3:] if str(p or "").strip()}
        if op in prev_ops:
            repeated = True
            reasons.append(f"repeat_opener:{op}")
    # Consecutive '?' spam check
    if txt.endswith("?") and prev_replies and str(prev_replies[-1] or "").strip().endswith("?"):
        reasons.append("question_spam")
    # Date-parroting on non-time prompts
    if not re.search(r"\b(?:time|date|day|today|tomorrow|year|month|afternoon|morning|evening|tonight|clock)\b", str(case.get("prompt") or ""), re.IGNORECASE):
        if re.search(r"\b(?:202[5-9]|december|january|sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b", low):
            reasons.append("date_parrot")
    return {"id": case["id"], "passed": not reasons, "word_count": wc, "cliches": cliches, "repeated": repeated, "reasons": reasons}


def _bench_wav_dir(wav_dir: Path, cfg: Any) -> dict[str, Any]:
    from assistant.voice.stt import transcribe_wav
    pairs = sorted(p for p in wav_dir.glob("*.wav") if p.with_suffix(".txt").is_file())
    if not pairs:
        return {"count": 0, "avg_wer": 0.0, "p50_stt_ms": 0.0, "p95_stt_ms": 0.0}
    wers: list[float] = []; times: list[float] = []
    for wav in pairs:
        ref = wav.with_suffix(".txt").read_text(encoding="utf-8").strip()
        t0 = time.monotonic()
        hyp, _lang = transcribe_wav(wav, cfg, language=None)
        times.append((time.monotonic() - t0) * 1000.0)
        wers.append(compute_wer(ref, hyp))
    return {"count": len(pairs), "avg_wer": round(sum(wers) / len(wers), 4), "p50_stt_ms": round(percentile(times, 50), 1), "p95_stt_ms": round(percentile(times, 95), 1)}


def run_live(runs: int, skip_tts: bool, wav_dir: Path | None, out_path: Path) -> dict[str, Any]:
    from assistant.cli import build_system_prompt, pick_num_predict
    from assistant.config import load_config
    from assistant.life.vibe import analyze_turn_vibe, format_vibe_note
    from assistant.models.ollama_client import OllamaClient
    from assistant.ui.envelope import strip_expression_tags
    from assistant.ui.intent_router import route_turn_intent
    from assistant.ui.server import build_anti_question_note, build_anti_repetition_note, build_prompt_parts, resolve_tts_provider
    from assistant.voice.providers.edge_provider import EdgeTTSProvider
    from assistant.voice.providers import kokoro_provider

    cfg = load_config()
    cli = OllamaClient(cfg.endpoint, cfg.model, cfg.num_ctx, cfg.num_predict, cfg.timeout_s, temperature=cfg.temperature)
    static_prefix = build_system_prompt(cfg)
    router_ms: list[float] = []; ttft_ms: list[float] = []; llm_ms: list[float] = []; tps: list[float] = []; fa_ms: list[float] = []; tts_tot_ms: list[float] = []; total_to_audio_ms: list[float] = []
    cliche_total = repeat_total = passed_total = total_cases = piper_fallbacks = 0
    tts_prov = resolve_tts_provider(cfg, "en") if not skip_tts else "none"
    if not skip_tts and tts_prov == "kokoro" and kokoro_provider.is_available(cfg):
        m_p, v_p = kokoro_provider.resolve_kokoro_paths(cfg)
        kokoro_provider._get_kokoro(m_p, v_p)
    provider = EdgeTTSProvider() if (not skip_tts and tts_prov == "edge") else None
    details: list[dict[str, Any]] = []

    for run_idx in range(max(1, runs)):
        history: list[dict[str, str]] = []; prev_replies: list[str] = []
        for case in HOLDOUT_CASES:
            t_r = time.monotonic()
            route_turn_intent(cli, case["prompt"], [], [], is_voice_turn=False, worlds_3d=bool(cfg.feature_worlds_3d))
            r_ms = (time.monotonic() - t_r) * 1000.0
            router_ms.append(r_ms)
            vibe = analyze_turn_vibe(case["prompt"], history, time_slot="afternoon")
            anti_q = build_anti_question_note(history, case["prompt"])
            sp, ds = build_prompt_parts(static_prefix, vibe_part=f"\n\n{format_vibe_note(vibe)}", anti_rep_part=(f"\n\n{n}" if (n := build_anti_repetition_note(history)) else ""))
            msgs = [{"role": "system", "content": sp + ds}, *history[-6:], *([{"role": "system", "content": anti_q}] if anti_q else []), {"role": "user", "content": case["prompt"]}]
            t0 = time.monotonic(); first_t: float | None = None; toks = 0; chunker = kokoro_provider.SentenceChunker(); s1_txt = ""; llm_s1_ms = -1.0
            def _on_tok(tok_s: str) -> None:
                nonlocal first_t, toks, s1_txt, llm_s1_ms
                if first_t is None: first_t = (time.monotonic() - t0) * 1000.0
                toks += 1
                if not s1_txt:
                    popped = chunker.feed(tok_s)
                    if popped: s1_txt = popped[0]; llm_s1_ms = (time.monotonic() - t0) * 1000.0
            res = cli.chat_stream(msgs, think=False, on_token=_on_tok, repeat_penalty=1.14, num_predict=pick_num_predict(case["prompt"], default_predict=cfg.num_predict, think=False))
            dur_ms = (time.monotonic() - t0) * 1000.0
            reply = strip_expression_tags((res.content or "").strip()) if res.ok else ""
            ttft_ms.append(first_t if first_t is not None else dur_ms)
            llm_ms.append(dur_ms)
            tps.append((toks / (dur_ms / 1000.0)) if dur_ms > 0 and toks else 0.0)
            if not skip_tts and reply:
                t_a = time.monotonic()
                try:
                    if tts_prov == "kokoro":
                        first_seg = s1_txt or (kokoro_provider.split_kokoro_sentences(reply) or [reply])[0]
                        kokoro_provider.synthesize_pcm(first_seg, cfg)
                        s1_ms = (time.monotonic() - t_a) * 1000.0
                        fa_ms.append(s1_ms)
                        eff_llm_s1 = llm_s1_ms if llm_s1_ms >= 0 else dur_ms
                        total_to_audio_ms.append(r_ms + eff_llm_s1 + s1_ms)
                        tail = reply[len(first_seg):].strip() if reply.startswith(first_seg) else ""
                        for extra_s in (kokoro_provider.split_kokoro_sentences(tail) if tail else []):
                            kokoro_provider.synthesize_pcm(extra_s, cfg)
                        tts_tot_ms.append((time.monotonic() - t_a) * 1000.0)
                    elif provider is not None:
                        provider.synthesize_pcm(reply, cfg)
                        d_a = (time.monotonic() - t_a) * 1000.0; fa_ms.append(d_a); tts_tot_ms.append(d_a)
                        total_to_audio_ms.append(r_ms + dur_ms + d_a)
                except Exception:
                    piper_fallbacks += 1
            g = grade_reply(case, reply, prev_replies)
            cliche_total += len(g["cliches"]); repeat_total += int(g["repeated"]); passed_total += int(g["passed"]); total_cases += 1
            details.append({"run": run_idx + 1, **g})
            history.extend([{"role": "user", "content": case["prompt"]}, {"role": "assistant", "content": reply}])
            prev_replies.append(reply)

    summary: dict[str, Any] = {
        "runs": runs, "total": total_cases, "passed": passed_total, "cliches": cliche_total, "repeats": repeat_total,
        "tts_provider": tts_prov,
        "router_p50_ms": round(percentile(router_ms, 50), 1), "router_p95_ms": round(percentile(router_ms, 95), 1),
        "ttft_p50_ms": round(percentile(ttft_ms, 50), 1), "ttft_p95_ms": round(percentile(ttft_ms, 95), 1),
        "llm_p50_ms": round(percentile(llm_ms, 50), 1), "llm_p95_ms": round(percentile(llm_ms, 95), 1),
        "avg_tok_per_s": round(sum(tps) / len(tps), 1) if tps else 0.0,
        "tts_first_audio_p50_ms": round(percentile(fa_ms, 50), 1), "tts_first_audio_p95_ms": round(percentile(fa_ms, 95), 1),
        "tts_total_p50_ms": round(percentile(tts_tot_ms, 50), 1), "tts_total_p95_ms": round(percentile(tts_tot_ms, 95), 1),
        "total_to_audio_p50_ms": round(percentile(total_to_audio_ms, 50), 1), "total_to_audio_p95_ms": round(percentile(total_to_audio_ms, 95), 1),
        "piper_fallbacks": piper_fallbacks,
        "stt": _bench_wav_dir(wav_dir, cfg) if wav_dir and wav_dir.is_dir() else None,
        "details": details,
    }
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    print(f"Scorecard: {passed_total}/{total_cases} passed | cliches={cliche_total} repeats={repeat_total} | tok/s={summary['avg_tok_per_s']}")
    print(f"Latency p50/p95 ms: router={summary['router_p50_ms']}/{summary['router_p95_ms']} ttft={summary['ttft_p50_ms']}/{summary['ttft_p95_ms']} llm={summary['llm_p50_ms']}/{summary['llm_p95_ms']} tts_s1({tts_prov})={summary['tts_first_audio_p50_ms']}/{summary['tts_first_audio_p95_ms']} total_to_audio={summary['total_to_audio_p50_ms']}/{summary['total_to_audio_p95_ms']} fallbacks={piper_fallbacks}")
    if prev:
        print(f"Delta vs previous: pass={passed_total - int(prev.get('passed', 0)):+d} ttft_p50={summary['ttft_p50_ms'] - float(prev.get('ttft_p50_ms', 0)):+.1f}ms tok/s={summary['avg_tok_per_s'] - float(prev.get('avg_tok_per_s', 0)):+.1f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Aria holdout regression & latency scorecard.")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--wav-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run_live(max(1, args.runs), args.skip_tts, args.wav_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
