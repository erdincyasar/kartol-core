# KARTOL-CC v2.4 — Phase 7 Neuro-plasticity: Astrocytic Gating, Live Neurogenesis & BTSP

Phase 7 adds three 2025–2026-grounded plasticity mechanisms to the SNN core: (7A) AGMP-inspired 4th-factor astrocytic gating with live silent-synapse neurogenesis, and (7B) behavioral-timescale synaptic plasticity (BTSP) that binds events separated by seconds. Everything is zero-heap, pure Rust, CPU-only, and the `KRTLCHK2` checkpoint format is unchanged. Phase 7C (`tests/plasticity_phase7.rs`) proves all three mechanisms deterministically offline.

---

## Scientific Motivation

| Mechanism | Grounding | Problem it solves |
|---|---|---|
| **AGMP 4th factor** | Astrocyte-mediated metaplasticity gating (AGMP, *Frontiers in Neuroscience* 2026) | Millisecond STDP alone lets conflicting Task-2 updates erase Task-1 weights (catastrophic forgetting). Consistently active neurons must suppress their own plasticity. |
| **Live neurogenesis + metaplasticity** | CLP-SNN-style on-demand neurogenesis with a metaplasticity lock | A saturated, locked substrate (`mean_mu > 0.75`) signals that existing circuits cannot explain new input — spawn young neurons and keep only those that earn eligibility. |
| **BTSP** | Behavioral-timescale synaptic plasticity (Madar et al., *Journal of Neuroscience*, Nov 2025) | Classic millisecond STDP cannot bind sensory/behavioral events separated by 1–4 s in one shot. A slow eligibility trace + occasional dendritic plateau bridges the seconds-scale gap. |

All three respect the repo invariants: 100% zero-heap hot loop, zero external crates, zero `if/else` action overrides, and zero changes to the `KRTLCHK2` binary format.

---

## Phase 7A — 4th-Factor Astrocyte Gate (AGMP) & Live Neurogenesis (`src/plasticity/stdp_three_factor.rs`, `bdc33e9`)

### `AstrocyteGate`

Pre-allocated once at construction (`state: Vec<f32>` of length `MAX_ASTROCYTE_NEURONS = NEURON_CAPACITY = 65_536`, 256 KiB total, zero heap allocation in hot loops; `decode_binary` also supports legacy 512-neuron `KRTLCHK3` payloads).

| Item | Exact rule |
|---|---|
| Spike stamp | `on_spike(neuron)`: `state[i] = (state[i] + 0.04).min(1.0)` |
| Decay | `decay_all(dt_ms)`: every trace `*= exp(-dt_ms / tau_astro_ms)`, `tau_astro_ms = 30_000.0` (30 s) |
| Plasticity gate | `plasticity_gate(neuron) = (1.0 - 0.85 * s).clamp(0.15, 1.0)` — saturated traces floor at **0.15**, quiet/new neurons stay at **1.0** |

### `apply_astrocyte_gated` (three-factor + 4th factor)

`ThreeFactorStdp` defaults: `eta = 0.01`, `beta = 0.3`, `w_max = 20.0`, `tau_mu_ms = 5_000.0`, `prediction_error_threshold = 0.5`, `contribution_threshold = 0.1`.

```text
m_eff  = dopamine - beta * noradrenaline
m_gate = if e_ij < 0.0 { m_eff.max(0.0) } else { m_eff }
raw    = eta * m_gate * e_ij * (1.0 - mu) * astro_gate.clamp(0.15, 1.0)
dw     = raw >= 0 ? raw * (1 - w/w_max).max(0) : raw * (w/w_max).max(0)
w      = (w + dw).clamp(0.0, w_max)
```

Reinforced synapses (`|dw| > 0.002`) accumulate a durable metaplasticity lock **before** relaxation: `mu += 0.08` (cap `0.95`), then `mu *= exp(-dt_ms / tau_mu_ms)`. The lock feeds the neurogenesis gate via `mean_alive_metaplasticity` (mean `mu` over alive synapses, `0.0` when empty).

### Silent-synapse neurogenesis lifecycle (512-slot `NeuronArena`)

| Stage | Rule |
|---|---|
| Trigger | `maybe_spawn_neurogenesis`: `prediction_error >= 0.5` **AND** `mean_mu > 0.75` (`MU_NEUROGENESIS_GATE`) → `arena.spawn_neuron(REGION_ASSOCIATIVE, false, false)` (immature) |
| Immature phase | No outgoing spikes; only accumulates eligibility (`accumulate_eligibility`) |
| Evaluation | `evaluate_neurogenesis`: `target_eligibility >= 0.1` (`contribution_threshold`) → `set_mature(id, true)`; otherwise `despawn_neuron(id)` back into the free pool (the daemon then reclaims the incident synapses — zero-heap, see below) |

### Daemon wiring (`src/bin/kartol-daemon.rs`)

- `astro.on_spike(ev.neuron)` on every mature spike; `astro.decay_all(160.0)` in the periodic cognitive cycle (`tick_count % 8 == 0`).
- Fixed-size young-neuron queue `young_neurons: [(u32, u64); 8]` — max 8 concurrent young neurons, each with a **10 s** evaluation window (`now_us + 10_000_000`); expired entries are evaluated with swap-remove.
- A spawn wires the young neuron with 2 incoming sensory synapses (weights `0.5`, delay `1_000 µs`) + 1 outgoing associative synapse (weight `0.4`), then resets `last_epistemic_err = 0.0` (at most one spawn per error burst).
- Telemetry: `"active_neurons"`, `"mean_weight"`, `"mean_mu"` fields in the `daemon.jsonl` heartbeat.
- **Zero-leak orphan-synapse reclamation (`reclaim_neuron_synapses`):** `despawn_neuron` only clears the arena bitmasks, so a despawned young neuron would leave its 2 incoming + 1 outgoing synapse slots alive forever. When `evaluate_neurogenesis` returns `false`, the daemon immediately calls the zero-heap `reclaim_neuron_synapses(&mut slabs, young_id)` helper: it clears `alive`/`weights`/`eligibility`/`metaplasticity` of every incident slot, rebuilds the free-slot stack (`rebuild_free_slots_and_count`), and returns the reclaimed count — the fixed slab pool never accumulates orphan edges over long uptimes. Verification: `reclaim_neuron_synapses_frees_all_incident_edges_on_despawn` (`src/bin/kartol-daemon.rs`).

---

## Phase 7B — Behavioral Timescale Synaptic Plasticity (`src/plasticity/btsp.rs`, `d9e1516`)

### Constants (`BtspRule::default()`: `tau_ms = 3_000.0`, `plateau_threshold = 0.65`, `eta = 0.25`, `w_max = 20.0`)

| Constant | Value | Role |
|---|---|---|
| `BTSP_TAU_ELIGIBILITY_MS` | `3_000.0` | Eligibility trace decay time constant (seconds scale) |
| `BTSP_PLATEAU_THRESHOLD` | `0.65` | Minimum `\|plateau_signal\|` to trigger remodeling |
| `BTSP_LR` | `0.25` | One-shot plateau learning rate (`eta`) |
| `BTSP_ELI_MAX` | `2.0` | Trace saturation cap |
| `BTSP_MIN_ELIGIBLE_TRACE` | `0.05` | Minimum trace to participate in a plateau |
| `BTSP_CONSUME_FRACTION` | `0.25` | Trace retained after a plateau (`elig *= 0.25`) |
| `BTSP_METAPLASTICITY_INCREMENT` / `_MAX` | `0.05` / `0.95` | Per-plateau lock growth and cap |
| `BTSP_MIN_MEANINGFUL_DW` | `0.01` | Meaningful-update threshold |

### Rules

```text
mark_presynaptic_spike: eligibility[s] = (eligibility[s] + strength).min(2.0)   for sources[s] == pre
decay_eligibility:      eligibility[s] *= exp(-dt_ms / 3_000.0)                 for all alive s
apply_plateau:          if |plateau_signal| < 0.65 -> return 0
                        gate = (1.0 - mu).max(0.0) * astro.plasticity_gate(sources[s])
                        raw  = 0.25 * plateau_signal * eligibility[s] * gate
                        dw   = soft-bounded (same sign rule as ThreeFactorStdp, w_max = 20.0)
                        |dw| > 0.01 -> mu += 0.05 (cap 0.95), remodeled += 1
                        eligibility[s] *= 0.25   (partial consumption)
```

The update is gated by **both** the local metaplasticity lock and the Phase 7A astrocyte gate, so heavily reinforced or consistently active neurons change strictly less than fresh ones under the same plateau.

### Plateau triggers in `kartol-daemon.rs`

| Trigger | Signal |
|---|---|
| Mature spike | `btsp.mark_presynaptic_spike(&mut slabs, ev.neuron, 0.5)` inside `if arena.is_mature(ev.neuron)` |
| Genuine high prediction error | `epistemic_engine.observe_transition(...)` with `sig.prediction_error >= btsp.plateau_threshold` → `btsp.apply_plateau(&mut slabs, sig.prediction_error, &astro)` |
| Delayed human social credit | `pending_vocal_tag` resolved by a human utterance → `btsp.apply_plateau(&mut slabs, 0.85, &astro)` |
| Decay cadence | `btsp.decay_eligibility(&mut slabs, 160.0)` in the periodic cognitive cycle (next to `astro.decay_all(160.0)`) |

Telemetry: `"btsp_updates":<u64>` (`btsp_updates_acc`, cumulative remodeled-synapse count) in the `daemon.jsonl` heartbeat.

### Causal active-synapse credit (`ActiveSynapseRing` → `SynapticTagRing`, Phase 10 Step 2B)

Delayed human/world reward no longer tags hardcoded first-4 alive synapses.
`kartol-daemon.rs` maintains a zero-heap `ActiveSynapseRing { buf: [u32; 8], len }`
fed by `active_syns.record(s)` inside the mature spike propagation loop, so
the ring holds the synapses that *actually transmitted spikes* in true LRU
recency order (re-firing synapses move to the newest slot rather than aging out;
slot 0 is evicted when full). When `N_SUMMON_LLM` or `N_EXPLORE` fires,
`snapshot_alive(&slabs, ..)` filters the ring to still-alive synapses and
passes those to `stc.tag_episode(...)`, so delayed social/world credit
(`+0.75` / `-0.55`) modifies the neural circuit that produced the behavior.
A fallback scan of up to 4 alive synapses applies only before any synapse has
fired.

---

## Phase 11 Step 1B — True Temporal Causal STDP (analytic `pre_trace` / `post_trace`)

The blind `e_ij = 2.0` update fired on every presynaptic spike propagated in the daemon and trainer loops.
Phase 11 Step 1B replaces it with genuine temporal causality:

- **Traces:** `EventDrivenAlif::on_event` analytically decays and stamps the pre-allocated
  `arena.pre_trace` / `arena.post_trace` arrays with $\tau_s = 20\,\text{ms}$ and adds $+1.0$ on each spike
  (the dead `arena.s_trace[i] = arena.s_trace[i];` self-assignment was removed).
- **Causal rule (`ThreeFactorStdp::on_spike_causal_stdp`):** when a mature neuron spikes with
  $\text{dopamine} > 0.15$:
  - **`pre` before `post` ⇒ LTP:** incoming synapses (`first_in[post]`, zero-heap intrusive list,
    cap 16) potentiate with $e_{ij}^{\text{LTP}} = \min(2.2 \cdot \text{pre\_trace}_{\text{pre}}, 3.0) > 0$
    when the analytically decayed presynaptic trace exceeds $0.02$.
  - **`post` before `pre` ⇒ anti-causal LTD:** outgoing synapses (`first_out[pre]`, cap 16) depress with
    $e_{ij}^{\text{LTD}} = -\min(0.45 \cdot \text{post\_trace}_{\text{post}}, 1.0) < 0$ when the decayed
    postsynaptic trace exceeds $0.05$ and the postsynaptic spike is not synchronous. The bound is gentle
    so causal bursts still net-potentiate.
  - Both branches route through `apply_astrocyte_gated` (three-factor + astrocyte gate + metaplasticity),
    keeping the $O(\text{degree})$ zero-heap guarantees of Step 1A intact.
- **Housekeeping:** daemon `tick_count % 8` background ticks now use $e_{ij} = 0.0$ (relaxing
  metaplasticity only) instead of randomly inflating weights.

Unit test: `causal_pre_before_post_potentiates_while_post_before_pre_depresses`
(`src/plasticity/stdp_three_factor.rs`) — reciprocal synapses $A \leftrightarrow B$ at $w_0 = 2.0$;
$A$ fires at $1\,\text{ms}$, $B$ at $8\,\text{ms}$ ($+7\,\text{ms}$ causal gap): asserts
$w(A{\to}B) > 2.0$ (LTP) and $w(B{\to}A) < 2.0$ (anti-causal LTD).

## Phase 11 Step 2A — Live Synaptogenesis & Synaptic Pruning (Self-Wiring Topology Turnover)

The connectome is no longer static: the daemon and trainer continuously evolve their own physical connectivity.

- **Pacemaker-safe pruning (`SynapseSlabAllocator::prune_weak_plastic_synapses`, `src/arena/synapse_slab.rs`):**
  frees weak unused synapses ($|w| < \text{threshold}$) back to the fixed `free_slots` stack, but NEVER
  severs an outgoing synapse sourced from an `EndogenousPacemaker` seed neuron (`Boundary 3`: endogenous
  rhythm guaranteed forever). Wired at $0.08$ in the daemon quiet-window sleep consolidation and at $0.05$
  on `N_CONSOLIDATE` (after multiplicative scaling) and in the trainer quiet-window replay block.
- **DMN-guided synaptogenesis (`apply_dmn_synaptogenesis`, `src/dmn/episodic_replay.rs`):** high-salience
  transitive `AssocLink`s ($\text{strength} \ge 0.20$) from DMN replay become **real new physical synapses**
  ($w = 0.45$, $1\,500\,\mu s$ delay) between active associative anchors in `80..320`; endpoints map through
  the lived `FeatureChunker` co-activation hash (or a deterministic modulo fallback), and set-semantics
  `rewire_synapses` guarantees no duplicate `(src, dst)` edges. Max 4 sprouts per call, zero heap.
- **Telemetry:** `daemon.jsonl` heartbeats carry `"alive_synapses":<usize>` (`slabs.alive_count`).

Unit test: `structural_turnover_prunes_weak_non_pacemaker_and_sprouts_dmn_bridges`
(`src/arena/synapse_slab.rs`) — a pacemaker fan-out ($w = 0.01$) survives `prune_weak_plastic_synapses(0.08)`
while a weak non-pacemaker synapse is pruned and its slot recycled; the two high-salience `AssocLink`s
sprout real bridges at $w = 0.45$ and a re-run sprouts nothing (set semantics).

## Phase 7C — Verification (`tests/plasticity_phase7.rs`, `0f6f470`)

Deterministic, **offline** A/B proof suite — no `llama-server`, no GPU VRAM; each test runs on the pure-Rust zero-heap core in milliseconds.

| Test | Proves |
|---|---|
| `test_agmp_astrocyte_gate_reduces_catastrophic_forgetting` | Two identical Task-1 synapses (`w = 15.0`) receive the same conflicting refutation sequence (`dopamine = -1.0`, `noradrenaline = 0.5`, 6 rounds). The astrocyte-gated arm (saturated trace → gate 0.15) retains **strictly more** weight than the unlocked baseline (gate 1.0); both arms leave a metaplasticity footprint (`mean_alive_metaplasticity > 0.0`), and the gated arm's `mu` stays strictly below baseline. |
| `test_neurogenesis_spawn_mature_and_prune_lifecycle` | `NeuronArena::new(512)` with 384 mature neurons + slab `mean_mu > 0.75`: two high-error spawns grow `active_count` 384 → 386 (both immature); earned eligibility (`0.15 >= 0.1`) matures neuron 1, unearned neuron 2 is despawned; final `active_count == 385`. |
| `test_btsp_bridges_seconds_scale_delay_and_respects_lock` | Spikes stamped on a free synapse and a locked one (`mu = 0.8`, saturated astrocyte trace → gate 0.15); after `decay_eligibility(2_500.0)` (trace retains `exp(-2500/3000) ≈ 0.435`), one plateau (`1.0`) yields `dw_free > 0.1` on the free synapse while `dw_locked < dw_free`, and only the free synapse counts as remodeled. |

Unit tests: 3 in `src/plasticity/btsp.rs` (`btsp_one_shot_binds_across_2_5_second_delay`, `btsp_ignores_subthreshold_plateau`, `btsp_respects_astrocyte_and_metaplasticity_protection`), 4 in `src/plasticity/stdp_three_factor.rs`, plus `neurogenesis_spawn_eligibility_mature_despawn_lifecycle` in `kartol-daemon`.

### Reproduce

```bash
cargo test --test plasticity_phase7   # Phase 7 A/B proof suite (offline, no GPU)
cargo test --lib                      # includes the 3 btsp unit tests
cargo test --bin kartol-daemon        # includes the daemon neurogenesis lifecycle test
```

> [!NOTE]
> `tests/regime_phase3.rs` is intentionally **not** part of this suite: it requires a GPU without shared VRAM and fails while a live `llama-server` holds VRAM.
## Phase 16 Step 2B — Train–Live Representation Parity Note

The Phase 16 Step 2B parity suite (`tests/phase16_train_live_parity.rs`) complements
these plasticity proofs at the representation level: it demonstrates that the training
batch feed and the live daemon event-queue feed produce bit-identical sensory IDs,
`FeatureChunker` generations, and `RuleTable` transitions from identical text, so
plasticity learned offline transfers exactly to the live organism.

```bash
cargo test --release --test phase16_train_live_parity
```

## Phase 18 Step 3B — Unified Clipped R-STDP, Decoupled PE Routing, and 30s+ `event_id` Credit

Phase 18 Step 3B unifies the reward pathway and closes the long-delay credit gap
without touching the `KRTLCHK2..5` binary layout or Boundary 1 (HardwareGovernor ↔
serotonin exclusivity) / Boundary 7 (`select_contextual`):

1. **Unified clipped R-STDP** (`src/plasticity/stdp_three_factor.rs`):
   `RewardComponents { r_outcome, r_prediction, r_calibration, r_correction }` and
   `RewardWeights { alpha, beta, gamma, delta }` (defaults 0.50 / 0.15 / 0.15 / 0.20)
   combine via `compute_composite_reward` into a single signal clipped to
   `[-1.0, 1.0]`. `apply_r_stdp_lazy` first flushes the lazy eligibility trace
   (O(1) `flush_eligibility`, τ_e clamped [5 000, 30 000] ms), adds it to the
   composite reward, then applies the soft-bounded three-factor update with the
   astrocyte gate clamped to `[0.15, 1.0]` and metaplasticity damping `(1 - mu)`.
2. **Decoupled prediction-error routing** (`src/modulator/bus.rs`):
   `route_prediction_error(pe)` raises **only** acetylcholine (gain `PE_ACH_GAIN = 0.35`)
   and noradrenaline (gain `PE_NE_GAIN = 0.25`), both clamped to `[0, 1]`, for `pe > 0`.
   There is **no blind dopamine penalty** and serotonin is never touched (Boundary 1).
3. **30s+ `event_id` delayed credit** (`src/cognition/epistemic_bridge.rs`):
   `SynapticTagRing::tag_event` indexes an episode's synapses (≤ 16, zero heap, fixed
   ring slot) under an external `event_id`; `apply_delayed_credit_by_event_id` binds a
   reward that may arrive 30s+ later. The credit is attenuated by the episodic
   re-binding factor `DELAYED_CREDIT_REBIND_FACTOR = 0.25` (≥ 0.25 floor), so even very
   old events bind a weakened but **strictly non-zero** credit through the soft-bounded
   three-factor update; unknown or already-consumed ids credit nothing. The
   `encode_binary`/`decode_binary` codec is unchanged — the event ring is runtime-only.

### Tests

| Test | Proves |
|---|---|
| `composite_reward_clips_to_unit_interval_and_applies_lazy_r_stdp` | Extreme mixtures clip to ±1.0; the lazy path adds the τ_e-decayed eligibility trace to the composite reward and lands exactly on `w + eta·(r + e)·(1 − w/w_max)`. |
| `prediction_error_routes_to_attention_without_blind_dopamine_penalty` | `pe > 0` raises ACh/NE only; dopamine is never penalized, serotonin is untouched, and repeated peaks saturate at 1.0. |
| `delayed_reward_after_45s_binds_via_event_id` | A reward 45s after tagging still binds both synapses (attenuated ≤ 0.25 credit, strictly non-zero); the event is consumed once and unknown ids credit nothing. |

```bash
cargo test --release --lib plasticity::stdp_three_factor
cargo test --release --lib modulator::bus
cargo test --release --lib cognition::epistemic_bridge
cargo test --release --test plasticity_phase7
```

## Phase 18 Step 3C — `F_ij` Importance-Protected `η_eff` and 1024-Pair Prioritized DMN Sleep Replay

Phase 18 Step 3C protects heavily-used synapses from catastrophic forgetting during
DMN sleep replay and prioritizes which episodic pairs get replayed, without touching
the `KRTLCHK` binary layout or Boundary 1 / Boundary 7:

1. **Runtime-only importance field** (`src/arena/synapse_slab.rs`):
   `SynapseSlab` gains `pub importance: Vec<f32>` (~4 MiB @ 1M slots), reset to `0.0`
   in `add_synapse` / `free_slot`. It is **not** part of the `KRTLCHK` layout —
   checkpoints restore it as `0.0`.
2. **Importance-protected effective learning rate** (`src/plasticity/stdp_three_factor.rs`):
   `ThreeFactorStdp` gains `kappa_importance: 4.0` and
   `effective_eta(importance) = eta / (1 + kappa_importance * max(importance, 0))`.
   Both `apply_astrocyte_gated` and `apply_r_stdp_lazy` use `effective_eta` and then
   accumulate `importance += 0.05 * |dw|` capped at `10.0`. The plain `apply` path is
   intentionally untouched. A synapse at `importance = 5.0` learns at `1/21` of the
   base rate, bounding its per-update loss to well under 5% over 1000 updates while an
   unprotected synapse loses far more.
3. **Prioritized 1024-pair replay selection** (`src/dmn/episodic_replay.rs`):
   `EpisodicTrace` gains four runtime-only fields (`novelty`, `prediction_error`,
   `importance`, `correction`, restored as `0.0` from checkpoints).
   `ReplayPriorityWeights { 0.25, 0.35, 0.25, 0.15 }` (defaults) feed
   `replay_priority(trace, weights)`, and `select_top_priority_traces` fills a
   caller-provided `REPLAY_PAIR_BUFFER = 1024` slice with the globally top-ranked
   trace indices via insertion-sorted top-k — **zero heap** in the hot path.
   `replay_learning_rate(online_eta, scale) = scale.clamp(0.05, 0.20) * online_eta`.
4. **Daemon consolidation reinforcement** (`src/bin/kartol-daemon.rs`):
   the `N_CONSOLIDATE` arm selects the top-1024 traces with a hoisted fixed
   `replay_idx_buf`, walks each trace's node pairs and the source's outgoing
   intrusive chain (fan-out capped 64, bounds-checked), and for each alive `a→b`
   synapse applies `dw = replay_eta * protect * (1 - w/w_max)` with
   `protect = 1 / (1 + kappa_importance * importance)`, clamped to `[0, w_max]`.

### Tests

| Test | Proves |
|---|---|
| `importance_protected_eta_limits_catastrophic_forgetting_below_5_percent` | `effective_eta(5.0) = eta/21`; 1000 astrocyte-gated updates cost the protected synapse ≤ 5% of its weight (~2.35%) vs > 5× more for an unprotected one; importance accumulates and caps at 10.0. |
| `prioritized_dmn_replay_1024_buffer_ranks_and_clamps_eta` | Over a 1500-trace buffer the selection returns exactly 1024 indices in descending priority with the global best first; `replay_learning_rate` clamps the scale to `[0.05, 0.20]`. |

```bash
cargo test --release --lib plasticity::stdp_three_factor
cargo test --release --lib dmn::episodic_replay
cargo test --release --test plasticity_phase7 --test phase8_replay_ablation
cargo test --release --lib persistence
```
