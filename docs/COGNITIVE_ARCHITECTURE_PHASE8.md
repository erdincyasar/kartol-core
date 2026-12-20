# Cognitive Architecture — Phase 8

Phase 8 turns the neuromodulator bus from a passive decay target into a live
cognitive state machine: each modulator channel decays on its own biological
timescale, epistemic surprise and calm-stability signals drive the bus
directly, and serotonin gates impulsive exploration noise in the Basal
Ganglia action competition.

Everything in this phase is pure, zero-heap arithmetic on the daemon's hot
loop — no allocation, no decision trees, score-array math only.

## 1. Decoupled per-channel decay (Step 1A)

`NeuromodulatorBus` (`src/modulator/bus.rs`) relaxes every cognitive channel
with its own time constant instead of one shared `tau_ms`:

| Channel | Constant | τ (ms) | Role |
|---|---|---|---|
| Dopamine (DA) | `TAU_DOPAMINE_MS` | 1 500 | Fast reward / go-signal |
| Noradrenaline (NE) | `TAU_NORADRENALINE_MS` | 3 000 | Alerting to surprise |
| Acetylcholine (ACh) | `TAU_ACETYLCHOLINE_MS` | 5 000 | Attention / LLM response |
| Serotonin (5-HT) | `TAU_SEROTONIN_MS` | 20 000 | Slow calm stability |

- [`tick_decoupled(dt_ms)`](../src/modulator/bus.rs) applies the four
  independent exponential relaxations in one O(1) pass; the daemon's cognitive
  cycle calls `bus.tick_decoupled(20.0)`.
- The legacy [`tick(dt_ms, tau_ms)`](../src/modulator/bus.rs) stays intact for
  backward compatibility (checkpoints and older call sites are unaffected).
- The bus remains **cognitive-only**: O(1) incremental Hawkes intensity,
  Welford surprise z-score, and the four channels. Hardware metrics are never
  bound here.

## 2. Live cognitive modulator drivers (Step 1B)

`update_cognitive_modulators(bus, surprise_z, prediction_error, external_event,
refuted)` in [`kartol-daemon.rs`](../src/bin/kartol-daemon.rs) is a pure
helper wired into every daemon cognitive cycle:

- **Noradrenaline (surprise / prediction error).** When
  `external_event || surprise_z > 1.2 || prediction_error > 0.25`:

  ```text
  boost = min(prediction_error * 0.35 + max(surprise_z - 1.2, 0) * 0.12, 0.35)
  NE   ← clamp(NE + boost, 0, 1)
  ```

- **Serotonin (calm stability / patience).**
  - Refutation (`refuted`): `5-HT ← max(5-HT * 0.85, 0)` — refuted
    predictions gently dampen calm stability.
  - Otherwise, sustained verified predictability
    (`prediction_error < 0.15 && |surprise_z| < 1.0`):
    `5-HT ← min(5-HT + 0.03, 1.0)`.

The daemon feeds the helper from live cognitive state only:
`last_surprise_z` (Welford pre-filter), `last_epistemic_err`
(`EpistemicPredictionEngine`), an external-event flag set on
`EventSource::External` dispatch, and a refutation flag set when the epistemic
engine reports `prediction_error > 0` or `omission > 0` (both in the
observe-transition and sweep paths). Both flags reset after each cycle.

`dopamine` (+0.08 on prefilter-passing novelty / external events) and
`acetylcholine` (+0.15 on LLM response) keep their existing daemon-side
semantics and are untouched by this phase.

> [!IMPORTANT] Boundary 1 (CRITICAL)
> Serotonin is driven **purely from cognitive state** — never from
> `HardwareGovernor`, `SafetyMachine`, CPU/GPU temperature, VRAM, or any other
> hardware metric. The governor stays strictly decoupled from
> `NeuromodulatorBus` and always takes priority over every biological
> modulator path.

## 3. Serotonin-gated exploration noise (Step 1B)

The `N_EXPLORE` evidence channel in the D1/D2 competition now carries a
serotonin-modulated noise floor:

```text
explore_noise = clamp(0.40 - 0.35 * clamp(5-HT, 0, 1), 0.05, 0.40)
```

High 5-HT (calm, verified predictability) lowers impulsive exploration; low
5-HT keeps a healthy exploratory floor. The result is strictly bounded to
`[0.05, 0.40]` and only raises the explore evidence (it never subtracts), so
`N_SUMMON_LLM` — whose evidence path (`2.8` for human messages,
`0.05 + intrinsic_curiosity_drive` otherwise) is untouched — can never be
starved by the modulator stack.

## 4. Zero-heap global workspace layer (Step 2A — complete)

`src/cognition/global_workspace.rs` adds three `Clone + Copy`, fixed-array-only
structures — no `Vec`/`String`, no allocation, all O(1):

- **`SpikingGlobalWorkspace`** (`WORKSPACE_FOCUS`) — a fixed 4-slot
  Winner-Take-All competitive global access layer over
  `WorkspaceChannel { Social, EpistemicTransition, OmissionSweep, DmnReplay }`:
  - `submit(channel, salience)` accumulates salience per slot, clamped to
    `[0.0, 2.2]`.
  - `compete_and_broadcast()` runs one competition cycle: the highest slot is
    the winner; if it reaches `ignition_threshold` (default `0.15`) the focus
    is `active`, losing slots are laterally suppressed by `*= 1 - inhibition`
    (default `0.35`), then every slot decays by `*= decay` (default `0.90`).
    Below threshold, only the per-cycle decay applies and the focus stays
    inactive.
  - `WorkspaceFocus { winner, salience, margin, active }` reports the result;
    `margin` is the winning minus second-highest salience (competition
    clarity). `last_focus()`, `slots()`, and `clear()` round out the API.

- **`InternalStateSummary`** (`INTERNAL_STATE`) — a zero-heap snapshot of
  instant cognitive state: the four bus channels (DA, NE, ACh, 5-HT),
  `surprise_z`, `epistemic_err`, and the current `WorkspaceFocus`, built via
  `from_live(&NeuromodulatorBus, surprise_z, epistemic_err, focus)`.

- **`AgentCapabilityModel`** (`AGENT_CAPABILITY_MODEL`) — experimental
  Category B minimal behavioral self-prediction of action outcomes: per-slot
  (`[f32; 4]`, one per `ActionCore` slot) EMA of predicted outcome success
  (initialized to `0.5`, learning rate `alpha = 0.2`) plus observation counts
  and an EMA of absolute action-outcome error. `observe_outcome` returns the
  per-trial `action_outcome_error`; `mean_error()` tracks its EMA. Pure fixed
  arrays — no heap, no traits.

Deterministic unit tests (`src/cognition/global_workspace.rs`):

- `wta_selects_highest_salience_and_suppresses_losers`.
- `wta_stays_inactive_below_ignition_threshold`.
- `agent_capability_model_reduces_action_outcome_error_on_stationary_regime`
  (action-outcome error strictly decreases over 30 deterministic trials).

## 5. Daemon WTA wiring and telemetry (Step 2B — complete)

`SpikingGlobalWorkspace` is wired into the daemon's cognitive loop in
[`kartol-daemon.rs`](../src/bin/kartol-daemon.rs). Four curiosity/salience
channels feed the WTA competition directly, all zero-heap:

| Channel | Source | Salience |
|---|---|---|
| `Social` | `PeerEntered` bus event | `1.35` (fixed priority) |
| `EpistemicTransition` | `observe_transition` surprise | `sig.drive * EPISTEMIC_TRANSITION_GAIN` |
| `OmissionSweep` | epistemic omission sweep | `sweep.prediction_error * EPISTEMIC_TRANSITION_GAIN` |
| `DmnReplay` | DMN replay link count | `DMN_REPLAY_CURIOSITY_GAIN * min(n_links, 4)` |

Competition and feeding rules:

- Every 8th cognitive cycle (`tick_count % 8 == 0`) the daemon runs
  `workspace.compete_and_broadcast()` and snapshots the result plus a live
  `InternalStateSummary::from_live(&bus, surprise_z, epistemic_err, focus)`.
- The winning salience feeds endogenous curiosity **max-only**:
  `curiosity_evidence = max(curiosity_evidence, focus.salience).min(2.2)`,
  gated exactly like the existing epistemic drive (not LLM-busy, not braked,
  worker alive). `PeerEntered` social responsiveness, `epistemic_bootstrapped`,
  and `preserve_curiosity_while_busy` are untouched — the workspace can only
  raise curiosity evidence, never lower it, so Kartol's initiative is never
  starved.
- On a successful `LlmRequest` submit the daemon calls `workspace.clear()`
  alongside `curiosity_evidence = 0.0`, so stale salience cannot re-trigger an
  immediate second summon.

New telemetry fields (cold path only — formatted solely when the
`N_SUMMON_LLM` telemetry string is built or the JSONL heartbeat is written;
the SNN hot loop stays allocation-free):

- **`WORKSPACE_FOCUS={winner}:{salience:.2}`** and
  **`INTERNAL_STATE=da:{DA:.2}/ne:{NE:.2}/ach:{ACh:.2}/ht:{5-HT:.2}/z:{surprise_z:.2}`**
  are appended to the `telemetry_summary` passed to `LlmRequest`, e.g.
  `...,WORKSPACE_FOCUS=social:1.35,INTERNAL_STATE=da:0.42/ne:0.31/ach:0.18/ht:0.07/z:1.24`.
- The `daemon.jsonl` heartbeat carries `workspace_focus`, `workspace_salience`,
  and `internal_state` (same `da/ne/ach/ht/z` compact form) fields.
- All labels are strictly neutral — no self-referential labels anywhere in
  code, logs, or prompt telemetry.

Deterministic offline tests ([`tests/phase8_workspace.rs`](../tests/phase8_workspace.rs),
no `llama-server` required):

- `workspace_channel_provenance_and_wta_competition` — simultaneous input on
  all four channels; the exact winning channel, positive `margin`, and
  lateral suppression of losing slots are asserted.
- `workspace_social_priority_beats_weak_dmn_replay` — `PeerEntered`-level
  `Social` salience (`1.35`) cleanly beats background `DmnReplay` (`0.24`).
- `agent_capability_model_behavioral_gate_l3` — a 200-step deterministic
  multi-action regime with a mid-run regime shift at step 100; the
  `AgentCapabilityModel` tracks the changing success rates (`mean_error`
  below `0.20` in both regimes), with zero heap allocations on the measured
  thread and per-step `p99 < 1000 µs`.

## 6. Verification

Baseline invariants (`tests/phase8_baseline.rs`, Step 1A):

- `neuromodulator_channel_decay_and_isolation` — per-channel τ ordering and
  channel isolation.
- `dmn_replay_does_not_mutate_ruletable_baseline`.
- `curiosity_channel_provenance_baseline`.
- `checkpoint_krtlchk2_backward_compat`.

Workspace WTA and capability-model gate (`tests/phase8_workspace.rs`, Step 2B):
see section 5 above — channel provenance, social priority, and the L3
behavioral gate all run offline.

L3/L4 headless proof (`phase8_stage1b_headless_1000_steps_l3_l4` in
[`kartol-daemon.rs`](../src/bin/kartol-daemon.rs)): a deterministic 1000-step
run over the daemon's exact substrate covering calm predictable cycles,
surprise bursts, refutation events, and recovery.

- **L3:** all four channels (DA, NE, ACh, 5-HT) rise above `0.05` at some
  point and always stay inside `[0, 1]`; the independent decay ordering
  (DA < NE < ACh < 5-HT after an identical tick) is preserved; exploration
  noise stays within `[0.05, 0.40]`; the `ActionSelector` never locks to 100%
  `N_SUMMON_LLM` nor to zero activity.
- **L4:** per-step duration is measured with `Instant` into a fixed-size
  `[u64; 1000]` array (zero heap); the p99 must stay below `1000 µs`.

Run the full Phase 8 gate:

```bash
cargo test --bin kartol-daemon \
  && cargo test --test phase8_baseline --test phase8_workspace --test sensory_phase2 --test persistence_phase3
```