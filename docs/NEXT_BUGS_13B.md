# Resume Backlog — Post Milestone 13A (188/188 OK)

Checkpoint locked after custom VRoid `avatar.vrm` swap, 16-mood compound expressions, `eyes_closed`, showcase cycle, and removal of `!` -> `surprised` beat hijack.

## Milestone 13B — Core Stability & Routing Fixes
1. **22s Auto-Thinking False Trigger:** `should_think` triggered on pasted text + `"speak that"` (`ttft=22188ms`, `"Thinking budget hit — retrying direct answer"`). Tighten regex/length guards so plain speech/chat commands never enter thinking mode.
2. **4B Copy-Paste / Mode-Collapse Loop:** Short 1–2 word turns caused 7x identical closers (`"Ready to chat whenever we want again."`) and 4x verbatim reply clones. Add lightweight repetition breaking / history deduplication.
3. **Voice & Replay Intent Routing:** `"tell me ... by speaking"` stayed silent; `"again"` / `"speak it"` generated new replies instead of replaying; pasted sentence + `"speak that"` routed to `speak_reply` instead of `say_exact`.
4. **Kokoro Streamed Whitespace Drop:** Voiced streamed bubbles lost spaces at chunk joins (`wavedhappily`, `stillwide`, `andbright`). Fix token/segment join spacing in Kokoro streaming path.

## Milestone 13C — Expression & Body Realism
5. **Strict No-Arm-Hallucination Guard:** On `"clap"`, Aria invented `"My hands are waving"` and repeated it for 5 turns while in static A-pose. Block all fake hand/arm motion claims until `.vrma` clips exist.
6. **Fuzzy Typo Tolerance on Triggers:** Typos like `augh`, `close your eys`, `gingle` missed deterministic triggers and caused LLM capability denials.
7. **Voiced Expression Amplitude + `.vrma` Mocap Clips:** Spoken Kokoro turns look noticeably flatter than silent turns, and body stays in A-pose. Tune voiced expression presence and wire `@pixiv/three-vrm-animation` (`.vrma`).
