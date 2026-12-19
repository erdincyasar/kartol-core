# Task: Phase 6 / Faz 3A — Zero-Heap Epistemic Prediction Engine (`epistemic_prediction.rs`)

Work autonomously in `kartol-core`. Do NOT ask questions or explain before acting. Read only the listed files, implement cleanly, run `cargo test --lib`, and commit (do NOT `git push`).

## Scope (Read Only These Files)
- `src/cognition/mod.rs`
- `src/cognition/epistemic_bridge.rs` (lines 109–226 only — `RuleStatus`, `TransitionRule`, `RuleTable`)
- `src/lib.rs` (only the `pub use cognition::...` block)

## Hard Invariants
- Zero new crates in `Cargo.toml`.
- 100% zero-heap (`Copy` / stack structs only).
- Do NOT touch `src/bin/kartol-daemon.rs` in this task.
- Do NOT implement an `if/else` action selector; this module computes bounded numeric epistemic signals (`f32`) that feed the existing Basal Ganglia D1/D2 competition.

## Required Implementation (`src/cognition/epistemic_prediction.rs`)
Export the new module in `src/cognition/mod.rs` and `src/lib.rs`.

1. **Types**:
   ```rust
   #[derive(Clone, Copy, Debug, Default)]
   pub struct EpistemicSignal {
       pub prediction_error: f32, // >= 0.0: surprise excess + violated rule expectation
       pub omission: f32,         // 0.0 or 1.0: learned expectation failed to arrive within event window
       pub uncertainty: f32,      // 0.0..=1.0: 1.0 - confidence of best matching rule
       pub drive: f32,            // 0.0..=2.2: combined event-driven epistemic curiosity drive
       pub violated_rule: Option<(u16, u16)>, // (pre_feature, expected_post_feature) when mismatch/omission occurs
   }
---

## Implementation Status — DONE (`2eabcfe`)

Spec above was truncated after item 1 (types); the engine API was implemented to fit that contract.

### Delivered (`src/cognition/epistemic_prediction.rs`)

- **`EpistemicSignal`** — exactly as specified; `finalize()` clamps `prediction_error` to `[0, DRIVE_MAX]`, `uncertainty` to `[0, 1]`, and `drive = prediction_error + omission + uncertainty` capped at `DRIVE_MAX = 2.2`.
- **`EpistemicPredictionEngine`** — zero-heap state: a `RuleTable` plus fixed `[PendingExpectation; MAX_PENDING_EXPECTATIONS = 16]` stack array; compile-time size assertions enforce the no-heap invariant.
  - `expect(pre, expected_post, now_us)` — register a learned expectation with deadline `now + window_us`; refreshes duplicates, replaces nearest-deadline slot when saturated.
  - `observe_transition(pre, post, t_us)` — records the outcome in the rule table (`matched = true`); exact pending match → satisfied silently; different post → mismatch violation (omission = 1.0, `prediction_error += EXPECTATION_VIOLATION_PENALTY = 1.0`, `violated_rule = Some((pre, expected_post))`, expectation refuted via `record_outcome(false)`).
  - `step(now_us)` — expiry sweep: overdue expectations become omissions and penalize the rule layer; returns the aggregated signal.
  - `uncertainty_for(pre)` / `best_match(pre)` — `1.0 − confidence` of the best non-refuted matching rule (`1.0` when no rule matches).

### Invariants honored

- Zero new crates in `Cargo.toml`; 100% `Copy`/stack structs; `src/bin/kartol-daemon.rs` untouched; no action selector — bounded `f32` signals only, ready for BG D1/D2 competition.
- Exports added in `src/cognition/mod.rs` and the `pub use cognition::{...}` block of `src/lib.rs`.

### Verification

- `cargo test --lib`: 36/36 pass (10 new module tests).
- Full suite: **85/86 pass**; sole failure is the pre-existing env-dependent `regime_phase3::test_regime_50_handovers_no_leak_or_zombie` (`GovernorBraked` on shared-VRAM GPU) — reproduced identically on the parent commit `b18b28d`.

### Caveat

A single failed observation does not immediately set `RuleStatus::Refuted` in the bridge (refutation logic lives past line 226 of `epistemic_bridge.rs`, outside this task's read scope), so tests assert confidence degradation or refutation rather than immediate status change.