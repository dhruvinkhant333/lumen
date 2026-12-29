# Resume Backlog — Post Milestone 13A (188/188 OK)

Checkpoint locked after custom VRoid `avatar.vrm` swap, 16-mood compound expressions, `eyes_closed`, showcase cycle, and removal of `!` -> `surprised` beat hijack.

## Milestone 13B — Core Stability & Routing Fixes
1. ~~**22s Auto-Thinking False Trigger:**~~ **[DONE]** Removed `len(text) > 160` trigger in `should_think`, excluded standalone speech/readback commands, and forced `think=False` in `server.py` for `say_exact` / `repeat_last` turns (including empty-session `repeat_last` fallthrough).
2. ~~**4B Copy-Paste / Mode-Collapse Loop:**~~ **[DONE]** Defaulted `repeat_penalty=1.15` (`think=False`) across `OllamaClient` and `server.py`, added vibe-aware sampling temperature (`_vibe_temperature`: `0.58` casual/playful/curious, `0.45` `warm_care`, `0.30` `focused_sharp`/tools), and added prompt-only `_dedup_history_for_prompt()` (dedups repeated closers, verbatim clones, and repetitive 1–2 word expression-demo turns while keeping full SQLite history untouched).
3. ~~**Voice & Replay Intent Routing:**~~ **[DONE]** Word-boundary cue gating (`_needs_llm_routing`), `_fast_path_intent()` running before LLM routing for `repeat_last` (`"again"`, `"speak it"`, `"one more time"`), `speak_reply` (`"tell me ... by speaking"`, `"explain ... out loud"`, `"answer aloud"`, `"with voice"`), and span-extracted verbatim `say_exact`; guarded empty-session `repeat_last` to fall back to normal chat and modifier-only `speak_reply` to avoid `"Moved over."`.
4. ~~**Kokoro Streamed Whitespace Drop:**~~ **[DONE]** Added `strip_expression_tags_stream()` and `join_stream_chunk()` across `StreamingEnvelopeParser`, `KokoroSentenceStreamer._play_loop`, `_stream_buffered_impl._emit_clean` (tag-gap boundary spacing via `emitted_acc`/`tag_gap`), and `_on_pipe_tok` / `_on_v_tok` (preserving boundary whitespace and `\n`).

## Milestone 13C — Expression & Body Realism
5. **Strict No-Arm-Hallucination Guard:** On `"clap"`, Aria invented `"My hands are waving"` and repeated it for 5 turns while in static A-pose. Block all fake hand/arm motion claims until `.vrma` clips exist.
6. **Fuzzy Typo Tolerance on Triggers:** Typos like `augh`, `close your eys`, `gingle` missed deterministic triggers and caused LLM capability denials.
7. **Voiced Expression Amplitude + `.vrma` Mocap Clips:** Spoken Kokoro turns look noticeably flatter than silent turns, and body stays in A-pose. Tune voiced expression presence and wire `@pixiv/three-vrm-animation` (`.vrma`).
