# Cognitive Architecture — Phase 8

Phase 8 turns the neuromodulator bus from a passive decay target into a live
cognitive state machine: each modulator channel decays on its own biological
timescale, epistemic surprise and calm-stability signals drive the bus
directly, and serotonin gates impulsive exploration noise in the Basal
Ganglia action competition.

Everything in this phase is pure, zero-heap arithmetic on the daemon's hot
loop — no allocation, no decision trees, score-array math only.

**Status: complete** — Steps 1A, 1B, 2A, 2B, 3A, 3B, 4A, and 4B are all
landed; the daemon runs the full cognitive stack with metacognitive
calibration telemetry.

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

`dopamine` (+0.08 on prefilter-passing novelty) keeps its existing daemon-side
semantics and is untouched by this phase. Since Phase 10 Step 2A the
unconditional external-event dopamine path was removed: dopamine now rises
only from amplitude surprise (`z > 1.2`) and selective epistemic
learning-progress rewards (`EpistemicSignal::learning_dopamine_delta`:
`+0.12` confirmed prediction mastery, `+0.07` unrefuted novel-transition
discovery spark, `0.0` on refuted/omitted expectations). Monotonous
single-channel spam or constantly refuted Noisy-TV transitions therefore
never saturate dopamine (Boundary 6). `acetylcholine` (+0.15 on LLM
response) keeps its existing daemon-side semantics and is untouched by
this phase.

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

### 4.1 `GlobalWorkspaceV2` — zero-heap 64-slot / 512D workspace (Phase 18 Step 2A)

`GlobalWorkspaceV2` (in `src/cognition/global_workspace.rs`) is the high-
throughput successor of the daemon's 4-slot `SpikingGlobalWorkspace`. It is
built for a continuous, zero-allocation hot loop:

- **One-time allocation.** `Box<[WorkspaceItem; GW_CAPACITY]>` with
  `GW_CAPACITY = 64` is allocated once in `new()` (~134 KiB for
  `WorkspaceItem { features: [f32; 512], .. }`); `submit_item` and
  `compete_and_broadcast` never allocate on the heap afterwards.
- **512D shared space.** `GW_FEATURES = 512` and
  `broadcast_state: [f32; 512]` are the common representation all
  subsystems write into and read from.
- **Acetylcholine-modulated ignition.** The effective threshold
  `θ(ACh) = θ₀ · (1 − κ · clamp(ACh, 0, 1))` with defaults
  `θ₀ = 0.25`, `κ = 0.50` is floored at `0.05`
  (`effective_threshold`). High ACh (attention / novelty) lowers the
  ignition bar; `ACh = 0` yields the default `0.25`.
- **Softmax competition.** `compete_and_broadcast(ach)` scores each
  candidate slot with `salience + 0.35·|prediction_error| + 0.20·novelty`,
  runs a temperature-`0.35` softmax over the candidates, and ignites the
  winner when its score clears `θ(ACh)`. Ignition writes the softmax-
  weighted feature mixture into `broadcast_state`, increments
  `broadcast_count`, applies `salience *= 0.65` to the losers (lateral
  inhibition) and `active *= 0.90` to all slots. Below-threshold rounds
  decay `broadcast_state *= 0.85` and return `None`.
- **Slot policy.** `submit_item` fills the first free slot; when all 64
  are occupied it evicts the lowest-salience item.
- **Provenance.** `WorkspaceSource` (`Sensory` default, `WorldModel`,
  `SelfModel`, `Episodic`, `Social`, `Internal`) tags every item.

Deterministic unit tests (`cargo test --lib cognition::global_workspace`,
7/7 green): ACh lowers the ignition threshold and enables broadcast;
64 slots / 512D softmax competition is zero-heap (cosine > 0.85 against
the expected mixture, eviction targets the lowest-salience slot);
broadcast rate exceeds 95% under a salient stream (measured 100/100).

### 4.2 `SelfModel` — zero-heap live self-model (Phase 18 Step 2C)

`SelfModel` (in `src/cognition/self_model.rs`) is the purely cognitive,
zero-heap live self-model: every field is a fixed-size array (`Copy`, no
heap allocation after construction), so it can be sampled and updated
from the hot loop.

- **64 Beta capabilities.** `CAPABILITY_SLOTS = 64` slots of
  `CapabilityState { alpha, beta, observations, unverified_claims }`
  (prior `α = β = 1`). `expected_success() = α / (α + β)` and
  `uncertainty()` is the Beta distribution's standard deviation.
- **Wireheading lock.** `observe_capability(slot, success, weight,
  externally_verified)` only applies `α += w` / `β += w` (with
  `w = weight.clamp(0.05, 1.0)`) when `externally_verified = true`;
  unverified calls merely increment `unverified_claims` and can never
  raise confidence. This blocks self-reported reward hacking of the
  capability model.
- **Soft forgetting.** Once `α + β > 200.0`, both parameters are scaled
  by `0.95` (floor `1.0` preserved) to track non-stationarity.
- **64 goal slots.** `GOAL_SLOTS = 64` `GoalState` entries (active,
  priority, expected value, uncertainty, progress, persistence,
  capability index) with clamped progress updates.
- **Read-only resources (Boundary 1).** `ResourceState`
  (`cpu_load`, `ram_load`, `metabolic_throttle`, `qwen_available`) is
  purely observational via `sync_resources` (clamped to `0.0..=1.0`);
  it has no coupling to serotonin or any neuromodulator.
- **Calibration tracking.** `UncertaintyState` carries epistemic /
  aleatoric uncertainty plus a 5-bin (`MODEL_ECE_BINS = 5`) ECE tracker:
  verified observations record the pre-update `expected_success()`
  against the binary outcome; `calibration_ece()` is the count-weighted
  expected calibration error.
- **Binary codec.** `KRTLSM01` little-endian `encode_binary` /
  `decode_binary` roundtrip (truncated buffers return `Err`).

Deterministic unit tests (`cargo test --lib cognition::self_model`,
3/3 green): 20 externally verified successes drive
`expected_success()` to `0.9545 > 0.85` while 50 unverified claims leave
it at `0.5` (wireheading blocked); 64-goal lifecycle and resource
clamping; a calibrated 100-observation stream keeps `calibration_ece()`
below `0.10` (measured `0.0009`) and the binary roundtrip is bit-exact.
No `SELF_*` constant or label exists anywhere in `src/`.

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

## 6. Sleep-replay consolidation into the rule table (Step 3A — complete)

`consolidate_replay_into_rules()` in
[`episodic_replay.rs`](../src/dmn/episodic_replay.rs) turns recurring, well-
rewarded episodic traces into *replay-only* evidence inside the epistemic
`RuleTable`, without ever touching external observational evidence.

> **Phase 10 Step 2B — real causal traces.** The `EpisodicBuffer` in
> `kartol-daemon.rs` / `kartol-train.rs` now records *real* exact 2- or 3-node
> `FeatureChunker` promotion chains (`[prev2_fid, prev_fid, fid]` with
> `n_nodes == 3`, or `[prev_fid, fid]` with `n_nodes == 2`, valid
> `FeatureId < 128` and no duplicate intermediate node) captured at genuine feature
> transitions — not the former synthetic `(ev.neuron + 1) % total_neurons`
> neighbor-index placeholders. Sleep replay therefore consolidates lived
> `FeatureId → FeatureId` experiences into `RuleTable` (`tr.first() ->
> tr.last()`), and transitive chains `A -> X, X -> B` synthesize real
> `A -> B` shortcuts.

### Provenance states

Every `TransitionRule` carries a `RuleProvenance` tag
(`src/cognition/epistemic_bridge.rs`):

| State | Meaning |
|---|---|
| `External` (default) | Rule exists purely on external Laplace evidence. |
| `ReplayCandidate` | Seeded by sleep replay only; no external confirmation yet. |
| `Hybrid` | Replay-seeded **and** externally confirmed (`record_outcome` match promotes it); or an `External` rule that later gained replay support. |

### The four locks

1. **Consumed-once.** Only traces with `replay_count == 0` are eligible; a
   successful consolidation increments `replay_count` on every trace of the
   pair, so no trace can seed replay twice.
2. **Recurrence.** The exact `(pre, post)` feature pair must appear in at
   least two distinct traces (distinct `t_us`) inside the quiet window — a
   one-shot episode never becomes a rule.
3. **Refutation / contradiction.** A `Refuted` exact rule blocks consolidation
   (`record_replay_support` returns `false`). A verified rival rule (same
   `pre_feature`, different `post_feature`, `obs_count >= 3` and
   `confidence() >= 0.70`) also blocks it.
4. **Separated evidence.** Replay never mutates `obs_count`,
   `success_count`, or `RuleStatus::Verified`. A contradicting external
   observation (`record_outcome(..., false, ...)`) reverts `replay_support`
   to 0 in O(1).

### Confidence separation

`confidence()` remains the pure external Laplace estimate
`(success_count + 1) / (obs_count + 2)`. Replay contributes only through:

```
effective_confidence() =
    if status == Refuted            { 0.0 }
    else                            { (confidence() + 0.05 * min(replay_support, 4)).min(0.70).max(confidence()) }
```

so replay can nudge a rule up to at most `+0.20` and never past `0.70`, and
never below the external estimate.

### Gates and bounds

| Constant | Value | Role |
|---|---|---|
| `REPLAY_MIN_QUIET_WINDOWS` | 2 | `consolidate_replay_into_rules` returns 0 until the buffer has been quiet this long. |
| `REPLAY_MIN_DOPAMINE` | 0.35 | Trace reward floor (dopaminergic salience). |
| `REPLAY_MIN_SOURCE_CONF_Q8` | 153 | `source_conf_q8` floor (Q8 epistemic confidence at trace time). |
| `MAX_REPLAY_PER_WINDOW` | 2 | At most two pairs consolidated per call. |

All working sets are fixed arrays (`[u32; 64]` candidate pairs, `[u64; 16]`
distinct timestamps) — zero heap allocation on the replay path.

> [!NOTE]
> The `.krtlchk2` binary checkpoint format is unchanged in Step 3A: restored
> traces receive the safe defaults `source_conf_q8 = 204`, `replay_count = 0`.

### Daemon wiring (Step 3B)

The daemon calls `consolidate_replay_into_rules()` inside the periodic
cognitive cycle (`tick_count % 8 == 0`), gated on:

- `quiet_windows >= REPLAY_MIN_QUIET_WINDOWS` — the existing quiet-window
  counter (no inotify accumulation across telemetry report windows), i.e.
  consolidation only fires during genuine quiet periods; and
- `!llm_busy` — never while the LLM worker is mid-request.

The call is bounded by `MAX_REPLAY_PER_WINDOW`, allocates nothing, and
inherits all four replay locks from the Step 3A consolidation path.

## 6B. G0–G3 sleep-replay ablation gate (Step 3B — complete)

[`tests/phase8_replay_ablation.rs`](../tests/phase8_replay_ablation.rs) runs a
deterministic 4-group ablation over the same scripted episodic scenario for
three fixed seeds (`0x5EED_0001..3`, splitmix64 only for scenario jitter and
the sham permutation):

| Group | Treatment | Expected outcome |
|---|---|---|
| **G0** | Control — no consolidation. | Task-A rule stays at the pure external Laplace base `(3+1)/(5+2) ≈ 0.5714`. |
| **G1** | Naive — every rewarding trace is fed to `record_outcome` as external evidence. | Confabulates: the single noise trace `N1→N2` becomes a real rule (eff ≈ 0.667) and Task-A inflates past the replay cap. |
| **G2** | Guarded — `consolidate_replay_into_rules()` with all four locks. | No noise rule ever appears; the refuted `R1→R2` rule stays `Refuted` (eff 0.0, `replay_support == 0`); Task-A lifts to `4/7 + 0.05 ≈ 0.6214` with `obs/success` untouched (5/3) and `provenance == Hybrid`; ops ≤ `MAX_REPLAY_PER_WINDOW`. |
| **G3** | Sham — same consolidation call and budget, but on a seeded Fisher–Yates permutation of node ids into the dummy region (≥ 1000). | Consolidation runs (ops up to 2) yet no real rule gains support: Task-A eff stays at the G0 base. |

Measured results (identical across all three seeds):

| Seed | G0 eff | G1 eff / noise rule | G2 eff / noise / refuted / ops | G3 eff / ops |
|---|---|---|---|---|
| `0x5EED_0001` | 0.5714 | 0.7273 / **0.667 (confabulated)** | 0.6214 / none / held / 1 | 0.5714 / 2 |
| `0x5EED_0002` | 0.5714 | 0.7500 / **0.667 (confabulated)** | 0.6214 / none / held / 2 | 0.5714 / 2 |
| `0x5EED_0003` | 0.5714 | 0.7500 / **0.667 (confabulated)** | 0.6214 / none / held / 2 | 0.5714 / 2 |

The gate asserts, per seed: G1 confabulates the noise pair; G2 never creates
a noise rule (or keeps it below the replay cap and unverified); the refuted
pair is untouched; G2 ops never exceed `MAX_REPLAY_PER_WINDOW`; and Task-A
efficiency satisfies `G0 = G3 < G2 ≤ 0.70` with external evidence unchanged.

The second test, `consolidate_replay_zero_heap_and_p99_under_1ms`, hammers
`consolidate_replay_into_rules()` with 2048 eligible traces (measurement set
built outside the timer), 16 warm-up calls, then 64 measured calls through
`black_box`: **zero heap allocations** on the measuring thread and
**p99 ≈ 330 µs < 1000 µs** (L4 budget, debug build).

## 6C. Metacognitive monitor (Step 4A — complete)

[`src/cognition/metacognitive.rs`](../src/cognition/metacognitive.rs) adds a
lean, zero-heap `MetacognitiveMonitor` that composes the experimental
`AGENT_CAPABILITY_MODEL` (`AgentCapabilityModel`,
[`global_workspace.rs`](../src/cognition/global_workspace.rs)) with
fixed-bin confidence calibration (`CALIBRATION_STATE`) and action-outcome
error tracking (`ACTION_OUTCOME_ERROR`). Purely observational — no blocking
gates, no policy restrictions.

### Calibration (`CALIBRATION_STATE`)

- `CALIBRATION_BINS = 5` fixed bins: `[0.0..0.2)`, `[0.2..0.4)`,
  `[0.4..0.6)`, `[0.6..0.8)`, `[0.8..1.0]`.
- `observe_prediction(predicted_conf, actual_outcome)` clamps both inputs to
  `[0.0, 1.0]`, accumulates per-bin confidence/outcome sums and counts, and
  updates a Brier-score EMA (`(predicted_conf - actual_outcome)^2`,
  `alpha = 0.15`). O(5) over the fixed bins.
- `calibration_state() -> CalibrationState` reports
  `ece = sum_b (n_b / N) * |avg_conf_b - avg_acc_b|` (0.0 when no samples),
  the Brier EMA, the capability model's action-outcome error EMA, and the
  sample count.

### Action-outcome tracking (`ACTION_OUTCOME_ERROR`)

- `observe_action_outcome(action_idx, actual_success)` delegates to the
  composed `AgentCapabilityModel::observe_outcome`, stores the per-trial
  `ACTION_OUTCOME_ERROR` (`last_action_outcome_error()`), and returns it.

All state is `#[derive(Clone, Copy)]` fixed-size arrays — zero heap
allocations, every method O(1) (or O(5) over the calibration bins).

## 6D. Daemon wiring and calibration telemetry (Step 4B — complete)

[`kartol-daemon.rs`](../src/bin/kartol-daemon.rs) instantiates a
`MetacognitiveMonitor` alongside the global workspace and feeds it strictly
observational data — it never gates, throttles, or alters action selection,
speech, or tool initiative:

### Verdict feedback (cold path)

When an LLM verdict lands in the `try_poll` arm, the verdict maps to an
actual outcome — `Supported => 1.0`, `Inconclusive => 0.5`,
`Refuted => 0.0` — and feeds both
`observe_prediction(verdict.confidence, outcome)` and
`observe_action_outcome(ActionSelection::core_index(ActionCore::N_SUMMON_LLM), outcome)`.

### Local action feedback (cognitive cycle)

In the periodic cognitive cycle (`tick_count % 8 == 0`), non-LLM actions
(`N_OBSERVE`, `N_EXPLORE`, `N_CONSOLIDATE`) feed
`observe_action_outcome(core_index(last_action), if refuted_this_cycle { 0.0 } else { 1.0 })`
after the action match — gentle feedback that never blocks or redirects the
selection itself.

### Telemetry surfaces (cold path only)

- The `telemetry_summary` string attached to every `LlmRequest` gains
  `,CALIBRATION_STATE=ece:{:.2}/brier:{:.2}/n:{},ACTION_OUTCOME_ERROR={:.2}`
  from a `calibration_state()` snapshot.
- The compact JSONL heartbeat gains `"calibration_ece":{:.3}` and
  `"action_outcome_error":{:.3}` fields.

All formatting stays on the cold path (`format!` / `writeln!`), so the SNN
hot loop remains zero-heap; `tests/phase8_metacognition.rs` proves the
monitor loop itself allocates zero heap and holds per-step p99 < 1000 µs,
separates calibrated from overconfident predictions, and enforces the
zero `SELF_*` label contract.

## 6E. Spinal-cord integration of motor ensembles & interoceptive tension (Phase 13 Step 1A — complete)

The Basal Ganglia D1/D2 competition now reads the SNN's own spinal cord:

- **Motor population votes.** `REGION_ACTION (352..384)` is partitioned into
  four 8-neuron spiking ensembles — `352..360` = `N_OBSERVE`, `360..368` =
  `N_EXPLORE`, `368..376` = `N_CONSOLIDATE`, `376..384` = `N_SUMMON_LLM`.
  Each spike maps to `idx = ((neuron - 352) / 8)` and charges a stack-only
  bounded EMA (`+0.12`, cap `0.55`), decayed `×0.88` once per ~160 ms
  cognitive cycle. The four votes enter the `evidence` array as continuous
  bounded terms only (`v_0 * 0.5`, `v_1`, `v_2`, `v_3 * 0.5`) — Boundary 7:
  no `if/else` action tree anywhere in the path.
- **Summon gating invariant.** The `N_SUMMON_LLM` vote is added only when
  `summon_gate_open = can_summon && endogenous_summon_allowed(...)` holds,
  so motor spikes never bypass LLM backoff, `--curiosity-cooldown-secs`, or
  `GovernorBraked` safety. The human-message `summon_evidence = 2.8` path is
  untouched and stays dominant (`organ_room_phase4`,
  `policy_discovery_phase5` pass 100%).
- **Interoceptive tension.** `compute_homeostatic_tension(&arena)` averages
  `sigma_est` over active `REGION_HOMEOSTATIC (320..352)` neurons and maps it
  against the $[0.03, 0.35]$ band: hyper-tension (`over_tension`) lifts
  `evidence[2]` (`N_CONSOLIDATE`: self-calming scaling/pruning) by
  `0.25 * over_tension`; hypo-tension (`under_tension`) lifts `evidence[1]`
  (`N_EXPLORE`: epistemic foraging) by `0.18 * under_tension`, with the
  explore channel still capped at `2.2`.
- **Topology.** Fresh-start setup in both `kartol-daemon` and `kartol-train`
  adds deterministic associative → action/homeostatic bridges
  (`src = 80 + (a * 7) % 240` → `352 + a` at $w = 1.8$, `320 + a` at
  $w = 1.5$), so causal STDP sculpts real motor preferences instead of
  reading a static map.

The unit test
`action_population_and_homeostatic_tension_steer_d1_d2_without_if_else`
proves the whole chain: saturated `360..368` votes flip `select_contextual`
from `N_OBSERVE` to `N_EXPLORE`, and a hyper-excited `320..352` band flips
it to `N_CONSOLIDATE` — purely through the evidence vector.

## 6F. Active Inference multi-step Expected Free Energy rollout (Phase 14 Step 1A — complete)

`src/cognition/active_inference.rs` gives the organism a **zero-heap heuristic
Expected Free Energy (EFE) approximation** (not a full probabilistic POMDP):
before every periodic cognitive cycle the daemon runs a bounded 2-step internal
"what-if" rollout over its learned world model and feeds the resulting signed
`[-0.20, +0.30]` policy priors into Basal Ganglia competition
(`combine_bg_evidence` in `kartol-daemon.rs`) — continuous terms only, never
a decision.

- **2-step generative rollout.** `evaluate_expected_free_energy(current_feat,
  rules, capability, over_tension, under_tension)` scans the `RuleTable`
  (bounded two-pass $O(\text{rules.len})$, `MAX_RULES = 128`) for up to
  `MAX_BRANCHES = 4` outgoing transitions $f_0 \to f_1$ of the current
  promoted feature, then one step deeper $f_1 \to f_2$. A continuation is
  "verified" only when `obs_count >= 6`, status is `Verified`, and
  `effective_confidence() >= 0.70`.
- **Epistemic ambiguity $H_{2\text{step}} \in [0, 1]$.** High when $f_0$ has
  unverified/low-observation continuations or competing branching hypotheses;
  low ($\approx 0.1$) when the $f_0 \to f_1 \to f_2$ chain is already
  well-verified. No current feature or no matching rule leaves an open
  frontier: $H_{2\text{step}} = 0.65$.
- **Pragmatic value per policy.** Homeostatic alignment mixes epistemic
  foraging (N_EXPLORE favored by $H_{2\text{step}}$ and under-tension),
  consolidation (N_CONSOLIDATE favored by over-tension), calm observation
  (N_OBSERVE favored when $H_{2\text{step}}$ is low), and a late LLM summons
  prior (N_SUMMON_LLM only when $H_{2\text{step}} > 0.55$); each slot also
  gets the centered capability term $(\text{cap}_i - 0.5) \cdot 0.20$. Every
  entry of `EfeEvaluation::policy_prior` is clamped to $[-0.20, +0.30]$.
- **Boundary 7 preserved.** The daemon adds `efe.policy_prior[i].max(0.0)`
  to `evidence[i]` purely as continuous terms; slot 3 receives its prior
  only when `!has_human_msg && summon_gate_open`, so LLM backoff, curiosity
  cooldown, and offline Regime-A autonomy are untouched. `select_contextual`
  remains the sole action selector.

Unit tests `efe_rollout_prefers_explore_under_epistemic_ambiguity`,
`efe_rollout_prefers_consolidate_under_homeostatic_overload`,
`efe_rollout_open_frontier_without_features_or_matching_rules`, and
`efe_rollout_is_zero_heap_and_under_50us_p99` (1,000 calls on a 64-rule
table, p99 < 50 µs) lock the semantics.

## 6G. Active Metacognitive Precision Weighting & `KRTLCHK3` continuity (Phase 14 Step 1B — complete)

`MetacognitiveMonitor` graduates from a purely observational instrument to an
active participant in the daemon's precision control loop — and the whole
self-model now survives restarts.

- **`apply_metacognitive_precision(&mut bus, cal)` (`src/bin/kartol-daemon.rs`).**
  Called once per cognitive cycle immediately after
  `update_cognitive_modulators(...)`. Gated on `cal.samples >= 4` (no
  trusting an untrained calibration estimate). With
  $m = \max(\text{action\_outcome\_error}, \text{ece})$:
  - **Miscalibrated** ($m > 0.35$): the world/self model is stale —
    $\text{boost} = (m - 0.35) \cdot 0.06$ raises acetylcholine
    (attentional update precision for stale beliefs) and noradrenaline by
    $0.75 \times \text{boost}$ (state-flexibility / exploration readiness),
    both clamped to 1.0.
  - **Well-calibrated** ($m < 0.15$): predictions match reality — serotonin
    gains $+0.008$ calm cognitive confidence.
- **Boundary 1 (critical):** the driver is purely cognitive —
  prediction/outcome error only, **never** hardware CPU/RAM/GPU metrics. The
  function is a pure, zero-heap transform of `CalibrationState` into bounded
  modulator increments.
- **Boundary 7:** precision enters only as continuous neuromodulator terms on
  the shared bus; there is no `if/else` action override anywhere in the path.
- **`KRTLCHK3` full self-model continuity (`src/persistence/checkpoint.rs`).**
  `save_checkpoint_v3_atomic` / `load_checkpoint_v3` persist, on top of the
  complete v2 payload, the `MetacognitiveMonitor` (including the nested
  `AgentCapabilityModel`), the `AstrocyteGate` traces, and the
  `EpistemicPredictionEngine`, via new zero-heap little-endian
  `encode_binary`/`decode_binary` codecs and the
  `ExtendedCognitiveRef<'a>` / `ExtendedCognitiveMut<'a>` bundles. The daemon
  saves and resumes through v3, so calibration state, capability estimates,
  astrocyte traces, and pending epistemic expectations continue seamlessly
  across restarts. Cross-compatibility is bidirectional: the v3 loader accepts
  `KRTLCHK1`/`KRTLCHK2` files (extensions stay default) and the v2 loader
  accepts v3 files (full checksum validated, extension bytes ignored).
- **Tests:** `metacognitive_miscalibration_boosts_acetylcholine_precision`
  (miscalibration raises ACh/NE, `samples < 4` is a no-op, well-calibrated
  raises only serotonin) and
  `krtlchk3_persists_metacognition_astrocytes_and_stays_v2_compatible`
  (bit-exact v3 round-trip + clean v2 backward load).

## 7. Verification

Baseline invariants (`tests/phase8_baseline.rs`, Step 1A):

- `neuromodulator_channel_decay_and_isolation` — per-channel τ ordering and
  channel isolation.
- `dmn_replay_does_not_mutate_ruletable_baseline`.
- `curiosity_channel_provenance_baseline`.
- `checkpoint_krtlchk2_backward_compat`.

Workspace WTA and capability-model gate (`tests/phase8_workspace.rs`, Step 2B):
see section 5 above — channel provenance, social priority, and the L3
behavioral gate all run offline.

Sleep-replay locks (Step 3A, unit tests in
[`episodic_replay.rs`](../src/dmn/episodic_replay.rs)):

- `consolidation_requires_quiet_windows` — gate returns 0 below
  `REPLAY_MIN_QUIET_WINDOWS`.
- `lock1_low_source_confidence_blocked` / `lock1_low_reward_blocked_and_consumed_once`
  — trace-level gates and consumed-once semantics.
- `lock2_single_shot_trace_blocked` — recurrence requirement.
- `lock3_refuted_rule_untouched` — refutation blocks and leaves the rule (and
  the unconsumed trace) intact.
- `lock4_no_external_mutation_and_capped_effective_confidence` — external
evidence untouched; `effective_confidence()` capped at 0.70.
- `matched_false_reverts_replay_support_in_o1` — O(1) revert on contradiction.

Metacognition (Step 4A, unit tests in
[`metacognitive.rs`](../src/cognition/metacognitive.rs)):

- `well_calibrated_predictions_have_low_ece_and_brier` — calibrated sharp
  predictions yield ECE < 0.01 and a Brier EMA converging to 0.25; the empty
  monitor reports a clean zero state.
- `overconfident_predictions_produce_high_ece` — always predicting 0.95 on a
  0.10 outcome yields `ece > 0.70` and a Brier EMA > 0.60.
- `action_outcome_error_tracks_regime_shift` — the composed
  `AGENT_CAPABILITY_MODEL` error decays on a stationary regime, spikes on a
  sudden flip, and converges back down after re-adaptation.

Daemon integration and calibration telemetry (Step 4B,
`tests/phase8_metacognition.rs`):

- `metacognitive_calibration_distinguishes_calibrated_vs_overconfident` —
  conf 0.5 against fair outcomes yields ECE < 0.01 while conf 0.95 against a
  0.10 outcome yields ECE > 0.70, with clean separation and Brier ordering.
- `metacognitive_monitor_zero_heap_and_p99_under_1ms` — a 1000-step
  `observe_prediction` + `observe_action_outcome` + `calibration_state`
  loop allocates **zero heap** on the measuring thread and holds
  **p99 < 1000 µs**.
- `phase8_label_contract_has_no_self_prefix` — every `WorkspaceChannel::as_str`
  identity and the formatted `CALIBRATION_STATE` / `ACTION_OUTCOME_ERROR`
  telemetry tags carry zero `SELF_*` labels.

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
  && cargo test --test phase8_baseline --test phase8_workspace --test phase8_replay_ablation --test phase8_metacognition --test sensory_phase2 --test persistence_phase3
```
## Phase 16 Step 2B — Train–Live Representation Parity (complete)

[`tests/phase16_train_live_parity.rs`](../tests/phase16_train_live_parity.rs) drives a
deterministic Turkish + ASCII fixture through the exact shared pipeline used by both
`kartol-train` and `kartol-daemon` (`PopulationEncoder::encode_ngram_flyhash` →
`project_to_snn_top_k` → `% 62` clamp → `FeatureChunker::observe_spike_with_protection`
with a 500 ms window and min 2 co-spikes → `EpistemicPredictionEngine::observe_transition`)
in two feed shapes — train-style batch loop vs live-style event-queue drain — and asserts
bit-identical top-K sensory IDs (all `< 62`), promoted `(feature_id, generation)`
sequences, chunker generation state, and `RuleTable` transitions.

> Channel caveat: parity covers the **lexical representation channel only**. The 384D
> semantic embedding channel (`SemanticProjector`) is train-only today; the live daemon
> does not embed text, so no embedding parity is claimed.

## Phase 18 Step 3C — Prioritized 1024-Pair DMN Sleep Replay (complete)

Sleep consolidation (`N_CONSOLIDATE` in
[`kartol-daemon.rs`](../src/bin/kartol-daemon.rs)) now replays **prioritized**
episodic pairs instead of consuming the DMN buffer linearly:

- Each `EpisodicTrace` carries four runtime-only scoring fields — `novelty`,
  `prediction_error`, `importance`, `correction` (checkpoint-restored as `0.0`;
  the `KRTLCHK` layout is unchanged).
- `select_top_priority_traces` (in
  [`episodic_replay.rs`](../src/dmn/episodic_replay.rs)) ranks the whole buffer by
  `ReplayPriorityWeights` (defaults `0.25 / 0.35 / 0.25 / 0.15`) and fills a fixed
  `REPLAY_PAIR_BUFFER = 1024` caller slice with the top trace indices — zero heap
  per consolidation tick.
- Each replayed pair strengthens its live `a→b` synapses with
  `dw = replay_eta * protect * (1 - w/w_max)`, where `replay_eta` is the online
  `ThreeFactorStdp` eta scaled by `0.10` and clamped to `[0.05, 0.20]`, and
  `protect = 1 / (1 + kappa_importance * importance)` shields heavily-used synapses
  from catastrophic forgetting (the same `F_ij` importance protection used by the
  live three-factor path).

## Phase 18 Step 6B — Mandatory 6-Component Cognitive Ablation Suite (complete)

[`tests/phase18_ablation.rs`](../tests/phase18_ablation.rs) proves every Phase 18
cognitive component contributes measurable functional value: each of the six
components is disabled in isolation (fixed-seed `StdRng`, offline, 0 MB VRAM,
bit-identical metrics across runs) and compared against the full stack.

| Component ablated | Metric (full → ablated) | Gate | Verdict |
|---|---|---|---|
| `GlobalWorkspaceV2` | salient routing `1.000 → 0.125` (uniform fallback over 8 candidates) | measurable drop | ✅ |
| `WorldModel` | next-event MSE `0.0464` vs persistence baseline `0.6576` → `92.9%` degradation | ≥ `15%` | ✅ |
| `SelfModel` | selection success `0.875 → 0.435`, calibration ECE `0.007 → 0.515`, claim gap `0.214 → 0.558` | ECE advantage lost | ✅ |
| `IntrinsicMotivation` | exploration utility `0.426 → −0.025`, exploration mass `0.156 → 0.125` | utility drop | ✅ |
| Episodic DMN replay | retention `0.700 → 0.000`, forgetting `0.000 → 1.000` | retention drop | ✅ |
| `R-STDP` (3-factor + `F_ij`) | 200-task learning gain `+24.47 → +4.19` puan, interference forgetting `0.72% → 1.61%` | ablated gain < `+10` puan | ✅ |

The seventh test, `full_phase18_stack_200_task_learning_and_forgetting_limits`,
verifies the full stack on the 200-task series: learning gain `≥ +10` puan
(measured `+24.47`) and conflicting-task forgetting `≤ 5%` (measured `0.72%`).
`cargo test --test phase18_ablation` passes `7/7` in debug and release;
`cargo clippy --all-targets --all-features` reports 0 warnings for the file.


---

## Phase 20 Step 1B — `WorkspaceChannel::VisualPerception`

- `WorkspaceChannel::VisualPerception = 4` (`src/cognition/global_workspace.rs`) adds dorsal/foveal visual salience competition to the WTA workspace while preserving `0..3` legacy channel discriminants.
- `VisualEventEncoder` (`src/cognition/visual_event_encoder.rs`) projects 128 visual/proprioceptive channels into `REGION_VISUAL` (`384..512`) and gates top-down `AttentionRequest` emission with a 3-frame spatial persistence filter.

- **Phase 20 Step 4A:** `VisualLatentPredictor` (`src/cognition/visual_latent.rs`) and `VisualMemoryHnsw` (`src/cognition/visual_memory.rs`) add zero-heap latent-space predictive coding (JEPA/iSTDP) and unlabeled multi-prototype 384D INT8 object recall.

---

## Phase 21 — Social Appraisal & Affective Prediction Loop (Design B)

- `SocialAppraisalEngine` (`src/cognition/social_appraisal.rs`, zero-heap `Copy`) computes orthogonal valence SPE (`valence_obs - expected_valence`), timing surprise (`latency_z`), and probe-armed social omission (`poll_omission`), writing 8 normalized affective features into `gw_features[460..468]` (`GW_SOCIAL_OFFSET = 460`).
- Signed SPE replaces blind `bus.dopamine += 0.25` and fixed positive STDP/BTSP credit in `kartol-daemon.rs`, routing positive SPE to phasic `DA` + potentiating credit and negative/correction SPE to `NE/ACh` + D2 depression while keeping `serotonin` strictly isolated (Boundary 1).
- Coupled with negative-feedback `NeuronArena::sigma_gain` homeostasis and `EventClass::Control` social/sensory event injection, verified by the 3-gate 10-scenario suite in [`tests/phase21_social_affect.rs`](../tests/phase21_social_affect.rs).
