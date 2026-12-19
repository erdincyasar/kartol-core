### Faz 3 — Görev B: `kartol-daemon.rs` Entegrasyonu ve `dt` Zamanlayıcısının Kaldırılması

```markdown
# Task: Phase 6 / Faz 3B — Wire `EpistemicPredictionEngine` into `kartol-daemon` and Remove `dt` Curiosity Timer

Work autonomously in `kartol-core` (run AFTER Faz 3A commit). Do NOT ask questions or explain before acting. Read only the listed files, edit cleanly, verify tests, and commit (do NOT `git push`).

## Scope (Read Only These Files)
- `src/cognition/epistemic_prediction.rs`
- `src/bin/kartol-daemon.rs` (lines 450–500 and lines 690–895 only)

## Hard Invariants
- Zero heap allocation in the hot loop.
- Do NOT modify `DentateGate`, `HardwareGovernor`, `LlmRequest`, `KRTLCHK2`, or `tests/policy_discovery_phase5.rs`.
- Keep `--curiosity-cooldown-secs` refractory guard on endogenous `N_SUMMON_LLM`.
- Human messages (`has_human_msg`) must STILL bypass cooldown and summon immediately (`summon_evidence = 2.8`).

## Required Changes (`src/bin/kartol-daemon.rs`)
1. Import `EpistemicPredictionEngine` from `kartol_core::cognition`.
2. Replace `let mut intrinsic_curiosity = 0.0f32;` and `let mut last_cog_us = t_offset_us;` with:
   - `let mut epistemic_engine = EpistemicPredictionEngine::new();`
   - `let mut curiosity_evidence = 0.0f32;` (event-driven only, zero wall-clock `dt` growth!)
3. In step 5 (sensory spike processing where `chunker.observe_sensory_spike(...)` returns `Some(fid)`):
   - Call `let sig = epistemic_engine.on_feature_event(fid, last_surprise_z, &rules);`
   - If `let Some((pre, exp_post)) = sig.violated_rule`, record the refutation evidence in `RuleTable`: `let _ = rules.record_outcome(pre, exp_post, false, ev.t_us);`.
   - Accumulate event-driven curiosity: `curiosity_evidence = (curiosity_evidence + sig.drive * 0.55).min(2.2);`
4. In the periodic cognitive cycle (`tick_count % 8 == 0`):
   - **Remove** the `dt_cog_s * 0.22 * dmn_boost * mod_boost` timer completely!
   - Instead:
     - If `!llm_busy && governor.state != SafetyMachine::Braked && llm_worker.is_some()`:
       - If `!epistemic_engine.is_cold_start_done()` (one-time awakening, no wall-clock timer): `curiosity_evidence = curiosity_evidence.max(epistemic_engine.consume_bootstrap_drive());`
       - Else if `!endogenous_curiosity_ready(last_endogenous_summon_us, now_us, curiosity_cooldown_us)`: `curiosity_evidence *= 0.85;`
       - Else: gentle decay per cognitive cycle `curiosity_evidence *= 0.96;` (so curiosity only rises from real prediction errors / omissions / bootstrap, never from idle wall-clock time!).
     - Else (`llm_busy` or `Braked`): `curiosity_evidence = 0.0;`
   - Compute `explore_evidence = burst_evidence.max(curiosity_evidence.min(0.85));`
   - Compute `intrinsic_summon = if can_summon && endogenous_curiosity_ready(last_endogenous_summon_us, now_us, curiosity_cooldown_us) { (curiosity_evidence - 0.45).max(0.0) * 1.4 } else { 0.0 };`
   - At `worker.try_submit(...)` success: reset `curiosity_evidence = 0.0;` (replacing `intrinsic_curiosity = 0.0;`).
5. Ensure zero unused-variable warnings (e.g., remove `last_cog_us` if no longer used).

## Verify & Commit
1. Run:
   `cargo test --lib && cargo test --bin kartol-daemon && cargo test --test policy_discovery_phase5`
   All must pass with zero  warnings in `src/bin/kartol-daemon.rs`.
2. Stage only `src/bin/kartol-daemon.rs` and commit with:
   `feat(daemon): replace dt curiosity timer with event-driven EpistemicPredictionEngine`
3. Report only: modified files, test summary, and commit hash.
```

---

## Implementation Status — DONE (`938b8b0`)

### Modified file

- `src/bin/kartol-daemon.rs` (only staged/committed file; +73/−26)

### API adaptation (spec deviation)

The spec referenced engine methods that do not exist in the committed Faz 3A API
(`on_feature_event`, `is_cold_start_done`, `consume_bootstrap_drive`). Integration was
adapted to the real Faz 3A API:

- **`observe_transition(prev, post, t_us)`** — called on sensory spikes where the chunker
  promotes a new feature id; returns an `EpistemicSignal`. On `violated_rule = Some((pre, exp_post))`
  the refutation is mirrored into the `RuleTable` via `rules.record_outcome(pre, exp_post, false, ev.t_us)`,
  and curiosity accumulates as `curiosity_evidence = (curiosity_evidence + sig.drive * 0.55).min(2.2)`.
- **`step(now_us)`** — called in the periodic cognitive cycle (`tick_count % 8 == 0`) in place of the removed
  `dt_cog_s * 0.22 * dmn_boost * mod_boost` wall-clock timer; its aggregated `prediction_error` feeds curiosity
  with the same `* 0.55`, capped at `2.2`, and expired-expectation refutations are mirrored into `rules`.
- **`expect(fid, rule.post_feature, ev.t_us)`** — registered after feature promotion via `best_match(fid)`,
  so learned expectations exist to be violated later.
- **Bootstrap** — the daemon-local flag `epistemic_bootstrapped` plus `EPISTEMIC_BOOTSTRAP_DRIVE = 2.2` replaces
  `consume_bootstrap_drive()`. The bootstrap drive is armed at startup and only disarmed after the first
  *endogenous* summon actually submits (`try_submit` success, `!had_human_msg` branch), guaranteeing one
  wall-clock-free awakening regardless of governor backoff decay.

### Delivered changes (`src/bin/kartol-daemon.rs`)

1. Import: `EpistemicPredictionEngine` added to the `kartol_core::cognition::{...}` use block.
2. State: `intrinsic_curiosity` / `last_cog_us` replaced by
   `epistemic_engine = EpistemicPredictionEngine::new(EPISTEMIC_EVENT_WINDOW_US)` (2 s window),
   `curiosity_evidence: f32`, `epistemic_bootstrapped: bool`.
3. Cognitive cycle gating (`!llm_busy && !Braked && llm_worker.is_some()`):
   engine `step` sweep → curiosity accumulation; then bootstrap `max(2.2)` OR (cooldown → `*= 0.85`,
   else gentle `*= 0.96`). In the `else` branch (`llm_busy` or `Braked`): `curiosity_evidence = 0.0`.
   Curiosity now rises **only** from real prediction errors, omissions and the one-time bootstrap — never
   from idle wall-clock time.
4. `explore_evidence = burst_evidence.max(curiosity_evidence.min(0.85))`;
   `intrinsic_summon` additionally gated by `endogenous_curiosity_ready(...)` (`--curiosity-cooldown-secs`
   refractory guard kept). On `try_submit` success: `curiosity_evidence = 0.0`.
5. Human-message bypass untouched: `has_human_msg` still summons immediately with `summon_evidence = 2.8`
   and never stamps `last_endogenous_summon_us`.

### Daemon-side fix (E2E test timing)

First heartbeat is now emitted immediately (`next_report_us = t_offset_us`) instead of after the first
`--report-ms` interval. With event-driven curiosity, endogenous + social discovery complete in ~106 ms;
the E2E test SIGTERMs right after, so previously `daemon.jsonl` was empty ("expected >= 1 heartbeat line").
This is legitimate daemon behavior: a short-lived process must leave at least one telemetry line.

### Invariants honored

- Zero heap allocation in the hot loop (engine is stack-only; no new allocations added).
- `DentateGate`, `HardwareGovernor`, `LlmRequest`, `KRTLCHK2`, `tests/policy_discovery_phase5.rs` untouched.
- Zero warnings in `src/bin/kartol-daemon.rs`.

### Verification

- `cargo test --lib`: 36/36 pass.
- `cargo test --bin kartol-daemon`: 9/9 pass.
- `cargo test --test policy_discovery_phase5`: 3/3 pass (incl. E2E `test_daemon_empty_watch_social_and_endogenous_discovery`).

### Commit

`938b8b0` — `feat(daemon): replace dt curiosity timer with event-driven EpistemicPredictionEngine`
(only `src/bin/kartol-daemon.rs` staged; not pushed).