# KARTOL-CC v2.4 — System Architecture (`kartol-core`)

## 1. Core Architectural Philosophy

`kartol-core` is a pure-Rust, event-driven Spiking Neural Network (SNN) cognitive core. It operates without a fixed `dt = 1 ms` global tick and without heap allocation inside simulation loops.

### The 8 Invariant Architectural Boundaries
1. **Hardware Safety ≠ Serotonin:** `HardwareGovernor` (`src/governor/mod.rs`) is strictly isolated from `NeuromodulatorBus` (`src/modulator/bus.rs`) and holds absolute priority.
2. **`Qwen4` Is Not the Controller:** Any external LLM (*Implemented — Phase 5 live operation*) is an optional specialist organ, never the executive loop.
3. **Endogenous Autonomy (Regime A):** With external input at `0` and any LLM offline, `EndogenousPacemaker` sustains discrete `EventSource::Internal` waves (`SO = 1.5 Hz`, `Spindle = 12 Hz`, `SEED_COUNT = 16`, no continuous current injection) alongside `DMN` replay and local STDP.
4. **Storage ≠ Learning:** Writing traces into `EpisodicBuffer` is memory storage; learning requires synaptic weight/structural updates (`ThreeFactorStdp`, `rewire_synapses`, neurogenesis).
5. **Gated Silent-Synapse Neurogenesis:** Spawning immature neurons (`mature = false`) is gated by high prediction error AND mean metaplasticity `mean_mu > 0.75` (`MU_NEUROGENESIS_GATE`).
6. **Surprise ≠ Curiosity:** Raw surprise is pre-filtered by $O(1)$ Hawkes intensity and Welford z-scores (`NeuromodulatorBus`) so irreducible noise (*Noisy-TV*) does not hijack `N_EXPLORE`.
7. **Score-Array Basal Ganglia Competition:** Action selection across `N_OBSERVE`, `N_EXPLORE`, `N_CONSOLIDATE`, `N_SUMMON_LLM` uses D1/D2 score arithmetic (`ActionSelection::select`), never a central `if/else` decision tree.
8. **Hardware & Dependency Hygiene:** Pure Rust + AVX2 (`AMD Ryzen 7 7735HS`, no AVX-512). No GPU/CUDA crate dependencies in Phase 1A.

> **Phase 7A — Astrocyte Gating & Live Neurogenesis (`kartol-daemon`):** The daemon now runs the four-factor
> plasticity loop live. An `AstrocyteGate` (AGMP-inspired, $\tau_{\text{astro}} = 30\ \text{s}$, gate
> $0.15..=1.0$) is charged per spike and decayed once per cognitive cycle; every dopamine-gated and periodic STDP
> update goes through `ThreeFactorStdp::apply_astrocyte_gated`, which also accumulates a real metaplasticity lock
> ($\mu_{ij} \leftarrow \min(0.95, \mu_{ij} + 0.08)$ when $|\Delta w| > 0.002$). Silent-synapse neurogenesis is
> wired end-to-end on the pre-allocated 512-slot `NeuronArena`: young neurons accumulate eligibility
> (`release * 0.15`) from immature-target synapses and are held in a zero-heap 8-slot young-neuron queue with a
> 10 s evaluation window (`evaluate_neurogenesis` matures or despawns them); outgoing spike propagation is gated by
> `arena.is_mature`. Spawn rate is bounded by the epistemic error burst ($\ge 0.5$) AND
> $\bar{\mu} > 0.75$ (invariant 5), and both `active_neurons` and the new `mean_mu` heartbeat field are observable
> in `daemon.jsonl`. Zero heap allocation in the hot loop; `KRTLCHK2` checkpoint format unchanged.

> **Phase 7B — Behavioral Timescale Synaptic Plasticity (`kartol-daemon`):** BTSP (Madar et al., Journal of
> Neuroscience, Nov 2025) bridges behavioral delays of 1–4 s that millisecond STDP cannot bind in one shot.
> `BtspRule` (`src/plasticity/btsp.rs`) stamps a slow synapse-local eligibility trace (`slabs.eligibility`,
> $\tau_{\text{elig}} = 3\,000\ \text{ms}$, capped at 2.0) on every mature pre-synaptic spike, and an occasional
> dendritic plateau signal — a genuine high epistemic prediction error ($\ge 0.65$) or delayed human social
> feedback (0.85) — triggers a strong one-shot weight update ($\eta = 0.25$) gated by
> $(1 - \mu_{ij}) \cdot \text{AstrocyteGate.plasticity\_gate}(i)$ with the same soft $w_{\max} = 20$ bound as
> three-factor STDP. Traces are partially consumed ($\times 0.25$) and reinforced synapses accumulate a
> metaplasticity lock ($+0.05$, capped at 0.95); eligibility decays on the ~160 ms cognitive cycle. The
> remodeled-synapse counter is observable as the `btsp_updates` heartbeat field in `daemon.jsonl`. Zero heap
> allocation in the hot loop; `KRTLCHK2` checkpoint format unchanged.

> **Phase 7C — Deterministic Offline Proof Suite (`tests/plasticity_phase7.rs`):** All three Phase 7
> neuro-plasticity mechanisms are verified by a deterministic, offline A/B integration test suite that needs no
> `llama-server` and no GPU VRAM (`cargo test --test plasticity_phase7`): (1) AGMP catastrophic-forgetting
> protection — two identical Task-1 synapses receive the same conflicting negative-dopamine/refutation sequence,
> and the astrocyte-gated arm (saturated trace, gate 0.15) retains strictly more weight than the unlocked
> baseline while both accumulate a real metaplasticity lock; (2) live silent-synapse neurogenesis — on a
> 384-neuron arena with mean $\mu > 0.75$, high prediction error spawns young neurons (384 → 386), earned
> eligibility matures one and the unearned is despawned (final count 385); (3) BTSP seconds-scale binding — a
> single plateau binds a 2.5 s-old eligibility trace in one shot ($\Delta w > 0.1$) while a metaplasticity-locked
> + astrocyte-saturated synapse changes strictly less.

> **Phase 8 — Decoupled Neuromodulator Decay & Baseline Invariants (`tests/phase8_baseline.rs`):** `NeuromodulatorBus`
> gains `tick_decoupled(dt_ms)`, relaxing each cognitive channel with its own time constant (DA = 1.5 s, NE = 3.0 s,
> ACh = 5.0 s, 5-HT = 20.0 s; `TAU_*_MS` constants) while the shared-$\tau$ `tick(dt_ms, tau_ms)` stays intact for
> backward compatibility. An offline deterministic suite locks the four Phase 8 pre-verification invariants:
> per-channel decay ordering and exactness, Boundary 1 (`HardwareGovernor` regime transitions never touch
> `bus.serotonin`), DMN replay never mutating the `RuleTable`, bounded finite epistemic curiosity signals, and exact
> `KRTLCHK2` round-trip of all four modulator channels. Zero heap allocation; `KRTLCHK2` layout unchanged.

---

## 2. Module Map (Exact Phase 1A Implementation)

```
src/
├── lib.rs                        # Public module exports & top-level re-exports
├── arena/
│   ├── neuron_arena.rs           # NeuronArena (SoA, 65,536 cap, default partition_size=512), FreeList
│   └── synapse_slab.rs           # SynapseSlabAllocator (default 16,384 slots, u32 targets, intrusive first_out/next_out + first_in/next_in adjacency, add/prune/rewire — Phase 11 Step 1A)
├── neuron/
│   └── ed_alif.rs                # EventDrivenAlif + Tsodyks-Markram STD + regional sigma homeostasis
├── gate/
│   └── dentate_gate.rs           # DentateGate feed-forward seizure barrier (decoupled from 5-HT)
├── pacemaker/
│   └── endogenous.rs             # EndogenousPacemaker (SO 1.5 Hz + Spindle 12 Hz, SEED_COUNT=16, O(1) advance)
├── plasticity/
│   ├── btsp.rs                   # BtspRule — behavioral-timescale eligibility trace + one-shot plateau remodeling (Phase 7B)
│   └── stdp_three_factor.rs      # ThreeFactorStdp, AstrocyteGate (4th factor), metaplasticity relaxation, silent neurogenesis
├── modulator/
│   └── bus.rs                    # NeuromodulatorBus (DA/NA/ACh/5-HT, O(1) Hawkes, adaptive capped Welford surprise, decoupled per-channel decay — Phase 8/16)
├── governor/
│   └── mod.rs                    # HardwareGovernor & SafetyMachine (Healthy/Warning/Braked/Recovering + GPU thermal hysteresis — Phase 16)
├── dmn/
│   └── episodic_replay.rs        # EpisodicBuffer (RingBuffer<EpisodicTrace, 4096>, invalidate_feature_node), run_dmn_replay_step
├── action/
│   └── basal_ganglia.rs          # ActionSelection & ActionCore (D1/D2 + plastic contextual [context][core])
└── runtime/
    ├── event_queue.rs            # 3-class EventQueue (4-ary Min-Heap, bounds-checked, 90% Telemetry / 10% Control-Reward headroom, observable drop counters)
    ├── developmental_sim.rs      # Phase 6 Faz 4: deterministic offline developmental simulator (virtual t_sim_us clock) + A/B ablation control
    └── mod.rs                    # GpuWorkerController trait, GpuJob, GpuStatus (Phase 3/4 boundary)
└── sensory/                      # Phase 2–3 (Implemented): Linux OS sensory, /proc & dynamic NVML
    ├── proc_observer.rs          # Zero-alloc /proc/stat & /proc/meminfo -> HardwareGovernor
    ├── inotify_transducer.rs     # Raw libc inotify -> FNV-1a sensory neurons (Telemetry, 50 ms coalescing + SensoryLexicon)
    ├── nvml_observer.rs          # Dynamic dlopen NVML GPU VRAM/temp -> HardwareGovernor (zero-alloc sample)
    └── desktop_sensory.rs        # Phase 6: crash-isolated dlopen X11 active-window/idle transducer (no keys/pointer/pixels)
└── persistence/                  # Phase 3.1 / Phase 5 (Implemented): Atomic binary checkpoint & crash recovery
    └── checkpoint.rs             # KRTLCHK1..KRTLCHK6 little-endian format, FNV-1a checksum, .tmp + sync_all + rename (v3: self-model + 65K astrocyte; v4: continuity + URCHIN runtime; v5: 666-byte integrity ext — generations, provenance, chain refs, URCHIN fingerprint; v6: Phase 18 subject state — WorldModel + SelfModel binaries; v1-v6 compatible, error-atomic)
└── regime/                       # Phase 3.2 (Implemented): Regime A <-> B child-process VRAM isolation
    └── mod.rs                    # RegimeManager, RegimeState, RegimeError (SIGTERM + wait + VRAM gate)
└── cognition/                    # Phase 4.1 (Implemented): Inside-Out Contingency & Epistemic Bridge
    ├── active_inference.rs       # Phase 14/15: zero-heap heuristic Expected Free Energy rollout over RuleTable (confidence- & branching-aware H_2step, signed policy priors clamped [-0.20, +0.30], continuous BG evidence terms only)
    ├── contingency.rs            # Corollary discharge ContingencyTracker (Self/Object/Social-Other) + SensoryLexicon
    ├── epistemic_bridge.rs       # BECCA FeatureChunker (generation counters + verified-rule eviction protection), CLARION RuleTable (invalidate_feature + provenance ext codec), STC SynapticTagRing, JSON briefing
    ├── epistemic_prediction.rs   # Phase 6 Faz 3A: zero-heap EpistemicPredictionEngine -> bounded EpistemicSignal (prediction_error/omission/uncertainty/drive) for BG D1/D2; shares the single authoritative RuleTable with epistemic_bridge/KRTLCHK2 (no duplicate rule table — rules are passed in per call)
    ├── global_workspace.rs       # Phase 8 Step 2A: zero-heap SpikingGlobalWorkspace 4-slot WTA (WORKSPACE_FOCUS), InternalStateSummary (INTERNAL_STATE), experimental AgentCapabilityModel (AGENT_CAPABILITY_MODEL); Phase 18 Step 2A: zero-heap GlobalWorkspaceV2 (64 slots, one-time Box<[WorkspaceItem; 64]>, 512D broadcast_state, ACh-modulated ignition threshold, temperature-0.35 softmax competition)
    ├── intrinsic_motivation.rs    # Phase 18 Step 2D: zero-heap 8-action IntrinsicMotivation utility catalog (ExtendedAction: Observe/Explore/Recall/Consolidate/SearchKnowledge/RunCommand/InvokeQwen/Wait), V(a)=V_goal+β·I−λ·R−μ·C + stable max-subtraction temperature softmax, project_to_core_evidence mapping group probability mass onto the 4 core D1/D2 evidence channels (continuous priors via basal_ganglia::select_contextual_with_motivation — Boundary 7 intact); daemon-side verdict_has_independent_evidence wireheading guard
    ├── metacognitive.rs           # Phase 8 Step 4A: zero-heap MetacognitiveMonitor composing AGENT_CAPABILITY_MODEL with fixed-bin calibration CALIBRATION_STATE (5-bin ECE + Brier EMA) and ACTION_OUTCOME_ERROR tracking; Phase 14 Step 1B: encode_binary/decode_binary codec (nested capability) feeding active metacognitive precision weighting in the daemon
    ├── model_loader.rs            # Phase 18 Step 6A: zero-heap pure-Rust binary loaders — student_weights.bin (KWMST01 → WorldModel distilled params + sparse synapse packets), critic_weights.bin (KCRIT01 → RewardCriticHead 512→256→8), calibration_bins.bin (KCALB01 → CalibrationTable O(log 16)); FNV-1a verified, corrupt files → ModelLoadError
    ├── population_encoder.rs     # Phase 6: zero-heap 2048-bit n-gram FlyHash Sdr2048 (64 active bits) + Top-8 projection to neurons 0..62
    ├── semantic_projector.rs     # Phase 9 Step 2A: zero-heap deterministic 384D-to-Sdr2048 FlyHash-style LSH projection (EMBEDDING_DIM=384, FAN_IN=16 splitmix64 taps, stack-only WTA top-k) giving the SNN a cross-lingual semantic input channel independent of PopulationEncoder n-grams
    ├── sequence_organ.rs         # Phase 9 Step 3A: standalone zero-heap URCHIN-style SequencePredictionOrgan (128 LIF neurons, Dale-signed 102E/26I lateral matrix, 8-step settling, URCN1 binary loader, two-pass stack softmax decode; does NOT touch NeuronArena)
    └── world_model.rs            # Phase 18 Step 2B: zero-heap maximum-capacity WorldModel (512D latent z_t, 256D event o_t, 64D action a_t, rank-64 factorized transition, gated update alpha=0.35, next-event readout + online clipped update, KRTLWM01 little-endian binary codec; ~1.4 MiB one-time preallocation, zero-heap hot loop)
└── bridge/                       # Phase 4.2 (Implemented): Autonomous Organ Tools & 2-Stage HTTP Client
    ├── tool_broker.rs            # HostToolBroker (ToolPolicy::Autonomous default: read/write/run_command/fetch_url; optional ReadOnlyJailed); concurrent bounded pipe draining (8 KiB/stream) kills >64 KiB run_command deadlocks; fetch_url = http(s)-only direct curl argv, 256 KiB cap; search_knowledge = Phase 9 Step 1B read-only SQLite FTS5 query via isolated python3 argv sidecar (KARTOL_KNOWLEDGE_DB, 5 s timeout, allowed under both policies)
    └── llm_organ.rs              # Pure-Rust TcpStream 2-stage LlmOrgan + non-blocking LlmWorkerHandle
└── ipc/                          # Phase 4.2 (Implemented): Shared Room Unix Socket
    └── room_socket.rs            # 0600 Unix domain socket RoomServer (SOCIAL_CHANNEL=63) + insights.jsonl
└── bin/
    ├── kartol-daemon.rs          # Headless Regime A daemon: libc::poll, --checkpoint/--resume, --room, --llm-endpoint, --sandbox-readonly, --curiosity-cooldown-secs; event-driven epistemic curiosity (Faz 3B); Phase 18 Step 6A: --student-weights/--critic-weights/--calibration-bins wire the full cognitive loop (WorldModel PE → RewardCriticHead + CalibrationTable evidence → select_contextual_with_motivation)
    ├── kartol-gpu-worker.rs      # Isolated Regime A child worker: --probe-cuda, --checkpoint, --hold-until-signal
    └── kartol-room.rs            # Shared room client: REPL (/status, /quit), auto-reconnect, --insights, --reconnect-retries; legacy --say/--wait-ms
```

### Region Identifiers (`src/arena/neuron_arena.rs`)
- `REGION_SENSORY = 0` ($\sigma_{\text{target}} = 0.70$)
- `REGION_ASSOCIATIVE = 1` — Associative / DMN ($\sigma_{\text{target}} = 0.98$)
- `REGION_HOMEOSTATIC = 2` ($\sigma_{\text{target}} = 0.70$)
- `REGION_ACTION = 3` ($\sigma_{\text{target}} = 0.70$)

### Zero-Heap Synapse Adjacency Graph (`src/arena/synapse_slab.rs`, Phase 11 Step 1A)
- `SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY)` pre-allocates a `1_048_576`-slot connectome (Phase 18 Step 3A; was `16_384` before) plus four intrusive linked-list arrays — `first_out`/`next_out` (outgoing, indexed by source neuron) and `first_in`/`next_in` (incoming, indexed by target neuron) — each `u32` with the `SYNAPSE_NONE = u32::MAX` sentinel. No heap allocation ever occurs inside simulation loops.
- Spike propagation, eligibility accumulation (`first_in` walk), metaplasticity raising and multiplicative scaling (`first_out` walk) traverse these chains in O(degree) instead of scanning all slots; daemon fan-out per spike is capped by `MAX_FAN_OUT = 16`.
- Lists are maintained on `add_synapse`/`free_slot` (via `link_slot`/`unlink_slot`), rebuilt by `rebuild_free_slots_and_count`, and checkpoint loaders accept any allocator with `saved_slab_cap <= slabs.capacity` (Phase 18 Step 3A: the saved prefix is restored, the tail is zeroed and reclaimed by `rebuild_free_slots_and_count`; only `saved_slab_cap > capacity` raises `CheckpointError::CapacityMismatch`).

### Live Synaptogenesis & Synaptic Pruning (`src/arena/synapse_slab.rs`, `src/dmn/episodic_replay.rs`, Phase 11 Step 2A)
- **Pacemaker-safe pruning (`prune_weak_plastic_synapses(&arena, threshold)`):** frees weak unused synapses ($|w| < \text{threshold}$) back to the fixed `free_slots` stack, but never severs an outgoing synapse sourced from an `EndogenousPacemaker` seed (`arena.is_pacemaker(sources[s])` — Boundary 3: the endogenous rhythm is guaranteed forever). The daemon calls it with `0.08` during quiet-window sleep consolidation and with `0.05` on `N_CONSOLIDATE` and in the trainer's quiet-window replay block.
- **DMN-guided synaptogenesis (`apply_dmn_synaptogenesis`, zero heap):** high-salience transitive `AssocLink`s ($\text{strength} \ge 0.20$) discovered during DMN replay are turned into **real new physical synapses** ($w = 0.45$, delay $1\,500\,\mu s$) between active associative anchor neurons in `80..320` — endpoints are mapped through the lived `FeatureChunker` co-activation hash when available, else a deterministic modulo fallback. Set-semantics `rewire_synapses` prevents duplicate `(src, dst)` edges; at most 4 bridges sprout per call.
- **Telemetry:** the `daemon.jsonl` heartbeat now carries `"alive_synapses":<usize>` (`slabs.alive_count`), making structural turnover directly observable.

### Dale's Law E/I Microcircuit & NMDA Working Memory (`src/arena/neuron_arena.rs`, `src/neuron/ed_alif.rs`, Phase 12 Step 1A)
- **80/20 GABAergic split:** `NeuronArena::is_inhibitory(id)` deterministically marks non-pacemaker associative neurons at `id >= 80` with `id % 5 == 4` (~20%) as inhibitory interneurons. Stored `weights[s] >= 0.0` are conductance magnitudes; the sign lives at propagation time — `kartol-daemon.rs` / `kartol-train.rs` compute `sign = -0.60` for inhibitory sources, else `+1.0`, giving `post_drive = sign * release * w * 10.0`. `DentateGate::filter` is linear, so negative currents pass through signed and the `< 80 Hz` epileptic safety is untouched.
- **Reversal clamp & NMDA trace:** inside `EventDrivenAlif::on_event`, inhibitory drive ($\le 0$) is clamped at the biological reversal floor `v = v.max(-1.5)`; excitatory associative neurons receive a bounded NMDA carry-over `nmda_gain * min(s_trace, 2.5)` (`nmda_gain = 0.10`) with the slow `s_trace` window `tau_nmda_ms = 180 ms` (the 20 ms `tau_s_ms` stays reserved for STDP traces). Cell assemblies therefore reverberate for hundreds of milliseconds across inter-event gaps with zero background current (Boundary 3 intact) and no `KRTLCHK2` format change.

### Spinal-Cord Integration: Motor Ensembles & Interoceptive Tension (`src/bin/kartol-daemon.rs`, `src/bin/kartol-train.rs`, Phase 13 Step 1A)
- **Deterministic associative → action/homeostatic bridges:** fresh-start topology in both `kartol-daemon` and `kartol-train` adds 32 sparse "spinal cord" bridges (`src = 80 + (a * 7) % 240`; `rewire_synapses`/`add_synapse` to `352 + a` with $w = 1.8$ and to `320 + a` with $w = 1.5$, delay $2\,000\,\mu s$), so `ActiveSynapseRing` + `SynapticTagRing` + causal STDP genuinely sculpt the SNN's own motor preferences over its lifetime.
- **Motor-population votes (Boundary 7 compliant):** `REGION_ACTION (352..384)` is partitioned into four 8-neuron spiking ensembles (`352..360` = `N_OBSERVE`, `360..368` = `N_EXPLORE`, `368..376` = `N_CONSOLIDATE`, `376..384` = `N_SUMMON_LLM`). Every spike charges a stack-only bounded EMA `action_pop_ema: [f32; 4]` by `+0.12` (cap `0.55`), decayed `×0.88` once per ~160 ms cognitive cycle. The votes enter the Basal Ganglia `evidence` vector purely as continuous terms — `evidence[0] = 0.55 + v_0 * 0.5`, `evidence[1] = (explore + v_1 + 0.18 * under_tension).min(2.2)`, `evidence[2] = base + v_2 + 0.25 * over_tension`, and `v_3 * 0.5` for `N_SUMMON_LLM` — never via `if/else` action overrides. The `N_SUMMON_LLM` vote is gated by the exact `can_summon && endogenous_summon_allowed(...)` boolean (`summon_gate_open`), so motor spikes can never bypass LLM backoff, curiosity cooldown, or `GovernorBraked` safety; the human-message `summon_evidence = 2.8` path stays dominant and untouched.
- **Interoceptive tension (`compute_homeostatic_tension`, zero heap):** averages `arena.sigma_est[320..352]` over active homeostatic neurons and maps it against the $[0.03, 0.35]$ physiological band: `over_tension = ((mean - 0.35) / 0.35).clamp(0, 1)` (hyper-excited → nudges `N_CONSOLIDATE` self-calming scaling/pruning) and `under_tension = ((0.03 - mean) / 0.03).clamp(0, 1)` (stagnant → nudges `N_EXPLORE` epistemic foraging).

### Active Inference & Metacognitive Precision Weighting (`src/cognition/active_inference.rs`, `src/bin/kartol-daemon.rs`, Phase 14 Steps 1A–1B)
- **2-step Expected Free Energy rollout (Step 1A):** `evaluate_expected_free_energy` scans the shared `RuleTable` for up to `MAX_BRANCHES = 4` verified $f_0 \to f_1 \to f_2$ continuations, computes epistemic ambiguity $H_{2\text{step}} \in [0, 1]$ and a pragmatic-value policy prior clamped to $[-0.20, +0.30]$; the daemon adds `prior.max(0.0)` into the BG `evidence` vector as continuous terms only (Boundary 7 intact, `N_SUMMON_LLM` prior gated by `summon_gate_open`).
- **Active metacognitive precision weighting (Step 1B):** `apply_metacognitive_precision(&mut bus, metacog.calibration_state())` runs once per cognitive cycle right after `update_cognitive_modulators(...)`. With $\ge 4$ samples and $m = \max(\text{action\_outcome\_error}, \text{ece})$: $m > 0.35$ raises acetylcholine by $(m - 0.35) \cdot 0.06$ (stale world model → update faster) plus noradrenaline by $0.75\times$ that (state-flexibility); $m < 0.15$ adds $+0.008$ serotonin (calm cognitive confidence). **Boundary 1:** purely cognitive driver — never hardware CPU/RAM/GPU metrics; zero heap, pure function.
- **`KRTLCHK3` full self-model continuity (Step 1B):** `save_checkpoint_v3_atomic` / `load_checkpoint_v3` extend the v2 payload with `MetacognitiveMonitor` (incl. nested `AgentCapabilityModel`, 40-byte LE codec), `AstrocyteGate` traces, and `EpistemicPredictionEngine` via `ExtendedCognitiveRef<'a>` / `ExtendedCognitiveMut<'a>`. Cross-compatible: v3 loader accepts `KRTLCHK1`/`KRTLCHK2` files (cognitive extensions stay default) and the v2 loader accepts v3 files (full checksum validated, trailing extension bytes ignored). Same `.tmp` + `sync_all()` + atomic `rename()` write path.

---

## 3. Three-Class `EventQueue` Design (`src/runtime/event_queue.rs`)

Time-ordered event dispatch uses a pre-allocated **4-ary Min-Heap** keyed on `t_us: u64` (microseconds), avoiding pointer chasing and heap allocations.

| `EventClass` | Delivery Policy | Purpose |
|---|---|---|
| `Control` | **Lossless** (always enqueued while capacity permits) | Pacemaker waves, spikes, safety/control transitions |
| `Reward` | **Lossless** (always enqueued while capacity permits) | Dopamine / reinforcement signals for 3-factor STDP |
| `Telemetry` | **Selective coalescing** (`COALESCE_WINDOW_US = 50_000`, 50 ms per neuron) | High-rate monitoring events; redundant samples within 50 ms for the same neuron are dropped |

Every `Event` also carries `source: EventSource` (`External` vs. `Internal`) so endogenous pacemaker activity is structurally distinguishable from external sensory input.

---

## 4. `HardwareGovernor` Isolation (`src/governor/mod.rs`)

`HardwareGovernor` implements a deterministic 4-state `SafetyMachine`:
- `Healthy` $\rightarrow$ `metabolic_throttle = 1.0`
- `Warning` (any load $> \text{limit} \times \text{warn\_band}$, default `warn_band = 0.75`) $\rightarrow$ `metabolic_throttle = 0.7`
- `Braked` (any load $> \text{limit}$; defaults `cpu_limit = 0.90`, `ram_limit = 0.85`, `gpu_limit = 0.90`) $\rightarrow$ `metabolic_throttle = 0.1`
- `Recovering` (loads back below hard limits) $\rightarrow$ `metabolic_throttle` steps up by `recovery_step = 0.05` per update until `1.0` (`Healthy`).

`NeuromodulatorBus` (`serotonin`, `dopamine`, `noradrenaline`, `acetylcholine`) is never read by `HardwareGovernor`.

**Regime-B admission gate** (`can_enter_regime_b`): admits `N_SUMMON_LLM` only when the governor is not `Braked`, GPU temperature is below the brake threshold, and free VRAM is at least `min_free_vram_bytes` (when telemetry is present). When `regime_b_active` is already true (shared external `llama-server` via `--llm-endpoint`), the free-VRAM check is skipped — the LLM's VRAM is already resident — while the Braked and thermal gates always apply.

---

## 5. Regime A / Regime B Lifecycle *(Implemented — Phases 3–5)*

1. **Regime A (Default Autonomous Operation):**
   - `kartol-core` runs continuously on CPU/AVX2.
   - Optional `kartol-gpu-worker` child process (via `GpuWorkerController`) accelerates heavy batch workloads when available.
   - `EndogenousPacemaker`, `DentateGate`, `ThreeFactorStdp`, and `DMN` replay sustain autonomous cognition with `Qwen4-35B-A3B` offline.
2. **Transition A $\rightarrow$ B (`ActionCore::N_SUMMON_LLM` wins D1/D2 competition):**
   - Host invokes `GpuWorkerController::shutdown()` and waits for child-process `exit` so the OS/driver frees the full 8 GB VRAM.
   - Host invokes `llama.cpp` (`Qwen4-35B-A3B`) with a bounded query context and receives structured output back as `EventSource::External` evidence.
3. **Transition B $\rightarrow$ A:**
   - `llama.cpp` releases VRAM; `kartol-core` integrates the returned evidence via `EventQueue` and resumes Regime A (spawning `kartol-gpu-worker` again only if needed).
   - **Offline resilience:** `LlmBackoff` (regime layer) gates every `N_SUMMON_LLM` submit with exponential backoff (2 s → 4 s → … capped at 60 s, reset on success), and the summon is skipped entirely while `HardwareGovernor` is `Braked` (thermal/RAM). The SNN hot loop keeps running at `< 1 ms` latency with Regime A autonomy unblocked.
   - **Endogenous refractory cooldown & event-driven curiosity (Faz 3B):** curiosity is driven exclusively by the zero-heap `EpistemicPredictionEngine` — sensory transitions (`observe_transition`) and the periodic expectation sweep (`step`) feed a stack-only `curiosity_evidence` from real prediction errors, omissions and a one-time bootstrap drive (`EPISTEMIC_TRANSITION_GAIN = 0.70` per transition/sweep signal); it never grows from idle wall-clock time (the former `dt` growth timer was removed). Endogenous `N_SUMMON_LLM` submits stamp `last_endogenous_summon_us` and hold the accumulated evidence decaying (`×0.85` per cognitive cycle) until `--curiosity-cooldown-secs` (default 45; `0` = off) has elapsed, so autonomous summons cannot cascade during silence; outside cooldown it decays gently (`×0.994`, `CURIOSITY_DECAY_IDLE` — ~18–20 s half-life at ~160 ms cognitive cycles), and `Braked` resets it to `0.0` (an in-flight `llm_busy` window preserves it only while a `PeerEntered` initiative is pending — `preserve_curiosity_while_busy`). Human room messages (`summon_evidence = 2.8`) bypass the cooldown entirely. DMN replay feeds a subtle internal associative curiosity spark: each cognitive cycle whose `run_dmn_replay_step` yields `n_links > 0` adds `0.08 × min(n_links, 4)` (`DMN_REPLAY_CURIOSITY_GAIN`) to `curiosity_evidence` (capped at 2.2), feeding the D1/D2 competition through the same evidence channel; episodic traces for DMN are recorded every `DMN_TRACE_SPIKE_STRIDE = 4` spikes so internal associative replay stays fed even at calm baseline firing. Room `PeerEntered` events add a natural social-curiosity bump (`+1.35`, capped at 2.2) — calibrated so the endogenous summon evidence reaches `0.05 + (1.35 − 0.45) × 1.4 = 1.31`, clearing `N_OBSERVE`'s `0.95` purely through the D1/D2 evidence competition — and let the intrinsic summon compete even during the refractory cooldown (`endogenous_summon_allowed(cooldown_ready, peer_just_entered)`) as well as across an in-flight `llm_busy` window; event-driven initiative with no scripted `if/else` greetings, every action still resolves strictly through `action_sel.select_contextual(...)`. Verification: `kartol-daemon.rs` unit tests (`peer_entered_bump_clears_n_observe_threshold_via_d1_d2`, `curiosity_preserved_while_llm_busy_with_peer_entry_in_flight`).
   - **First-person voice & short-term room memory:** `LlmOrgan` system prompts speak as Kartol in first person; for autonomous endogenous wake-ups the prompt frames a genuinely curious, self-directed mind — it explores `EXPLORE_ROOTS` with tools, writes discoveries/hypotheses into `"evidence_summary"`, and shares a concise Turkish thought in `"utterance"` only when something genuinely new occurred (empty `\"utterance\": \"\"` otherwise). A bounded 6-turn `VecDeque` of recent room turns is injected as a `RECENT_ROOM_HISTORY:` section on the cold path only, alongside a bounded **inner working memory**: a 6-slot `VecDeque` (`INNER_THOUGHTS_CAP = 6`, oldest evicted first, empty summaries ignored) of Kartol's own `evidence_summary` observations rendered as an `INNER_THOUGHT_HISTORY:` section — giving endogenous wake-ups continuity instead of inner amnesia. Empty endogenous utterances are logged silently to `insights.jsonl` (`"from":"insight"`, `RoomServer::record_insight`) instead of being broadcast to the room. **Prompt priority:** when a human utterance is present, `HUMAN_IN_ROOM=<msg>` rides at the very top of the Stage A user content — before `ROOM_CONTEXT`, `EXPLORE_ROOTS`, both history sections and the trailing `EPISTEMIC_STATE={...}` blob — so the model cannot fixate on the large JSON or the silence rule before seeing what the human asked. **Stage A payload:** Qwen4 runs with `"chat_template_kwargs":{"enable_thinking":false},"reasoning_format":"none"` (matching Stage B) and `max_tokens: 1024`, so the model spends its budget on `tool_calls` instead of hidden reasoning. **Stage A → Stage B message-role invariant:** when Stage A emits assistant text without tool calls, a closing `"user"` turn ("Now package YOUR own response as Kartol (first-person Turkish) into ONLY the strict JSON object …") is appended before Stage B — demanding first-person self-packaging instead of a third-person QA critique — so the verdict request never ends on an `"assistant"` turn (strict chat templates like the Qwen4 Jinja template in `llama-server` would otherwise reject it with `HTTP 400 Bad Request`). The invariant is universal: right before Stage B the organ checks whether the last message already starts with `{"role":"user",` and appends the same packaging turn if Stage A exited on an `"assistant"` or `"tool"` message (tool steps exhausted or wall timeout mid-rounds), never duplicating an existing user turn. Stage B requests `"max_tokens":1024`, the `utterance` cap is 2048 bytes, and non-200 HTTP errors carry up to 240 bytes of the (chunk-decoded, trimmed) response body into `daemon.err.log`. **Human-reply safety:** if Stage B returns an empty utterance while a human message was in flight, the session falls back to Stage A's own text (sanitized, truncated to 2048 bytes) so a human request is never silently swallowed. Verification: `llm_organ.rs` unit tests `stage_b_payload_ends_with_user_turn_after_text_only_stage_a`, `human_in_room_precedes_epistemic_state_in_stage_a_body`, `stage_a_body_disables_thinking_and_raises_token_cap`, `inner_thoughts_cap_evict_oldest_and_render_history` (local mock HTTP server).
   - **Embodied `N_EXPLORE` & organ-to-SNN experiential feedback (Phase 10 Step 3A):** `ActionCore::N_EXPLORE` is now a real endogenous substrate effect with zero LLM dependency — `pick_exploration_target` probes the anchor associative neuron of the least-observed unrefuted `RuleTable` entry's chunk (fallback: deterministic rotation `80 + (cursor % 240)`), always landing in the `64..320` associative region, pushing one discrete `EventSource::Internal` control spike (drive 6.0), nudging acetylcholine `+0.03`, and tagging recently active synapses from the zero-heap `ActiveSynapseRing` into `SynapticTagRing`. Symmetrically, when a completed LLM turn carries a non-empty `evidence_summary`, the daemon re-encodes it through `PopulationEncoder` and pushes the Top-4 neurons (`n % 62`, drive `4.0 + 4.0 × confidence`, 5 ms staggered `EventClass::Control` volley) as `EventSource::Internal` sensory-echo spikes — admitted through the `0..62` sensory-feature gate so the SNN's own STDP, `FeatureChunker`, `RuleTable`, and `EpisodicBuffer` learn from Kartol's organ discoveries while `last_sensory_neuron` and `ContingencyTracker` remain external-only; endogenous (`!was_human_initiated`) verdicts additionally close their own STC loop immediately (`Supported`: `+0.35 × confidence`, `Refuted`: `-0.25` delayed credit on the summon's tag), while human-initiated summons still wait for the human social reply via `pending_vocal_tag`. Verification: `pick_exploration_target_stays_in_associative_region_and_rotates`, `organ_room_phase4`, `policy_discovery_phase5`.

---

## 6. `kartol-room` Resilient Interactive Session *(Implemented — Task 07)*

`src/bin/kartol-room.rs` runs as an interactive REPL when invoked without `--say`/`--wait-ms`:

| Feature | Behavior |
|---|---|
| `/status` | Prints the last 3 non-empty lines of the daemon's `insights.jsonl` (default: socket dir; override with `--insights`); `henuz kayit yok` when absent |
| `/quit`, `/exit` | Clean exit (code 0) |
| Auto-reconnect | Re-attempts the `0600` Unix socket every 1 s while the daemon is down (bounded by `--reconnect-retries N`, unbounded by default) and forwards the triggering input line once reconnected |
| Instant daemon output | Reader thread prints every broadcast with its sender label taken from the JSON `from` field (`[kartol]` utterances, `[system]` events; fallback `kartol`), extracting the `text` field when the line starts with `{` |
| Legacy modes | `--say` / `--wait-ms` one-shot and `--say`-only loop preserved byte-for-byte (raw output, no prefix) |

Design notes:
- `RoomServer` remains **broadcast-only** (no request/response protocol); `/status` is resolved client-side by reading the file the daemon already writes, so no protocol change is needed and **Boundary 7** holds (no task/reward remote-control commands; `SOCIAL_CHANNEL = 63`).
- Integration test: `tests/live_organ_phase5.rs::test_kartol_room_interactive_quit_and_status` (REPL `/status` + message round-trip through a live `RoomServer`).

---

## 7. Phase 9 — Knowledge & Pretraining Pipeline *(Implemented — Complete)*

Phase 9 adds an offline-first knowledge and pretraining pipeline that runs identically on laptop CPU, Kaggle 2xT4, and Colab Pro, with zero impact on the pure-Rust SNN hot loop. Full details: [PRETRAINING_AND_KNOWLEDGE_PHASE9.md](PRETRAINING_AND_KNOWLEDGE_PHASE9.md).

- **Python sidecar (`tools/knowledge/`, stdlib-only query path):** `build_knowledge.py` builds the fixed-seed `knowledge.db` (SQLite FTS5; 40% Turkish / 40% EN Cosmopedia / 20% EN BabyLM pilot mix with a `--local-dir` offline fallback; SHA-256 dedup, document-level 90/10 train/test split), `query_knowledge.py` provides read-only hybrid search (FTS5 BM25 + 384D semantic cosine fused via RRF), and `cloud_pilot_runner.py` (Step 4A) is the single-entry Kaggle/Colab/local pilot orchestrator emitting `pilot_manifest.json` (sizes + SHA-256) and the exact laptop integration commands.
- **Rust hot-loop additions (zero heap, no new crates):** `cognition/semantic_projector.rs` (Step 2A: deterministic 384D→`Sdr2048` FlyHash-style LSH projection), `cognition/sequence_organ.rs` (Step 3A: standalone URCHIN-style `SequencePredictionOrgan`, 128 LIF neurons, Dale-signed 102E/26I lateral matrix, 8-step settling, URCN1 loader), the `kartol-train` binary (Step 2B: `train_events.jsonl` → `RuleTable` checkpoint; Phase 10 Step 1A: hybrid `PopulationEncoder`+`SemanticProjector` sensory projection clamped to `0..62` — never desktop-idle 62 / `SOCIAL_CHANNEL` 63 — and daemon-identical newborn topology with the same `SEED_COUNT = 16` pacemaker seeds and fan-out, so `kartol-daemon --resume` is born with a unified sensory eye and a full living pacemaker heart), and the daemon's optional `--urchin-weights <path>` hook (Step 3B; omitted = zero behavior change).
- **Training & equivalence (Steps 3B–4A):** the optional PyTorch trainer `tools/urchin/train_urchin.py` (lazy torch import, structural Dale's Law, surrogate-gradient BPTT) exports URCN1 directly; `tests/phase9_urchin_equiv.rs` proves bit-exact Python↔Rust forward-pass agreement via a stdlib-only fixture generator, so CI never requires PyTorch.

## 8. Phase 16 — Reliability, Parity & Continuity Audit *(Implemented — Complete)*

- **Step 1A–1B:** GPU thermal brake hysteresis in `HardwareGovernor::update`, `O(1)` integer-division `EndogenousPacemaker::advance`, adaptive Welford surprise cap, hardened `EventQueue` (90% Telemetry / 10% Control-Reward headroom + observable drop counters), `FeatureChunker` per-slot `generation` counters with verified-rule eviction protection, URCHIN `model_fingerprint()`, and the unified atomic `KRTLCHK5` checkpoint.
- **Step 2B:** Cold-path autobiographical memory sidecar for `LlmOrgan` (`<checkpoint_path>.memory`, line-based UTF-8 `T\t<role>\t<text>` / `I\t<thought>` records, atomic `.tmp` + `sync_all` + `rename`, loaded on `--resume`, fire-and-forget saved on periodic checkpoints, bounded 2 s ack save at shutdown; missing/corrupt → warn + empty history — never inside the SNN hot loop), the active-chat social quiet window (`--social-quiet-secs`, default `120`; pure predicate `social_quiet_allows_endogenous` ANDed into the endogenous LLM summon gate; human messages always bypass), and `tests/phase16_train_live_parity.rs` proving bit-identical parity between the train-style batch feed and the live-style event-queue feed through the shared `PopulationEncoder` → `FeatureChunker` → `RuleTable` pipeline (lexical channel only; the 384D semantic embedding channel is train-only).

## 9. Phase 17 — IPC Hardening, Efference Copy, Hybrid/Dynamic Knowledge, `URCN2` & `KCC-GATE-1` *(Implemented — Complete)*

- **Step 1A–1B (IPC & Endogenous URCHIN Loop):** `RoomServer` replaces silent 8192 B truncation with `MAX_LINE_BYTES = 8192`, `dropped_oversize_lines`, a per-peer `discarding_oversize` tail-discard state machine, and explicit peer + `insights.jsonl` + `stderr` warnings. `kartol-daemon` adds zero-heap `feed_urchin_efference_copy` (self-utterance/summary updates URCHIN context without counting as external surprise) and `apply_external_urchin_surprise` (bounded external `prediction_error` → `last_epistemic_err` / `bus.noradrenaline`, Boundary 1 strictly preserved).
- **Step 2A–2B (0-VRAM Hybrid & Dynamic Knowledge):** `query_knowledge.py` defaults to `--device cpu` with `CUDA_VISIBLE_DEVICES=""` set before lazy import and graceful FTS5 fallback; `HostToolBroker::search_knowledge` exposes `mode` (`hybrid`/`fts`) and forwards `--dynamic-db` when `dynamic_knowledge.db` exists. `tools/knowledge/dynamic_knowledge.py` manages writable TTL-bound memories (`source`, `created_at`, `ttl_secs`, `confidence`, `superseded_by`), `query_knowledge.py` returns unified `[ÇEKİRDEK]` + `[DİNAMİK · YYYY-MM-DD · TTL=... · güven=...]` results capped at `--limit`, `HostToolBroker` adds Autonomous-only `record_dynamic_knowledge`, and `kartol-daemon` triggers non-blocking 300 s rate-limited TTL pruning during `ActionCore::N_CONSOLIDATE`.
- **Step 3A–3B (`pro-curriculum` & 256-Neuron `URCN2`):** `build_knowledge.py --profile pro-curriculum` + `cloud_pilot_runner.py --mode pro-curriculum` build a license-clean 65M–100M token curriculum (6 verified HF datasets + `src/`/`docs/` self-repo ingest, 64-bit SimHash near-dedup, real token counting). `SequencePredictionOrgan` adds zero-heap 256-neuron `URCN2` (205E/51I Dale's Law, `< 0.5 ms/token` release CPU budget, `load_urcn_auto`), `KRTLCHK4`/`KRTLCHK5` persist runtime state via tag `1` (128-neuron) / tag `2` (256-neuron), and `train_urchin.py` adds `--neurons 256` and `--event-stream <train_events.jsonl>`.
- **Step 4A (Evaluation & Graduation Gate):** Pure-stdlib `tools/eval/forecast_ledger.py` (dated probabilistic theses, Brier + 5-bin ECE matching `MetacognitiveMonitor`) and `tools/eval/kcc_gate_1.py` (5-metric automated `KCC-GATE-1` graduation suite with offline `--mock-server` CI mode).

## 10. Phase 18 — Pre-Plasticity Baseline Lock *(Steps 1A + 1B + 2A–2D — Implemented)*

Phase 18 Steps 1A + 1B (`u-18-1-a` / `u-18-1-b`, HEAD `8de16f3`) lock the current hot-structure behavior with `tests/phase18_baseline.rs` (6 tests) before any plasticity / self-layer work lands. Zero `src/` changes, zero new dependencies, 0 MB VRAM.

- **Struct sizes & predicted heap:** `NeuronArena` 392 B struct / 3.76 MB pre-allocated heap (65 536 neurons, SoA `Vec` fields + bitmask words + free list); `SynapseSlabAllocator` 320 B / 1.13 MB heap at `DEFAULT_SYNAPSE_CAPACITY = 16_384` *(historical Phase 18 Step 1A baseline; after Step 3A: 344 B / 39.32 MB heap at `DEFAULT_SYNAPSE_CAPACITY = 1_048_576`)*; `ActionSelection` 180 B (stack-only, `< 512 B` asserted); `EpisodicBuffer` 40 B and `NeuromodulatorBus` 72 B (both zero heap). `spawn_neuron` verified zero-realloc: 1 000 spawns leave every backing `Vec` capacity unchanged.
- **SNN tick baseline:** 384-neuron / 2 048-synapse topology, 200 ticks @ 10 ms with zero-heap hot loop (queue + activity flags allocated once): p50 = 1 µs, p95 = 18 µs, p99 = 21 µs (budget 10 000 µs), firing rate 2.29 Hz/neuron, 2 045/2 048 synapses carry activity. Mirrored as `bench_snn_tick_active_synapses` in `benches/core_bench.rs`.
- **`KRTLCHK5` roundtrip:** save → load fidelity asserted bit-exact for neuron state, synapse fields, all four neuromodulator channels + Hawkes state, and DMN traces.
- **Neuromodulator audit (1B):** `tick_decoupled(1_500 ms)` relaxes the four channels by their exact time constants — DA τ = 1 500 ms (e⁻¹), NE τ = 3 000 ms (e⁻⁰·⁵), ACh τ = 5 000 ms (e⁻⁰·³), 5-HT τ = 20 000 ms (e⁻⁰·⁰⁷⁵) within 1e-3; Hawkes kernel is O(1) incremental (`lambda = 0.1 + 0.5 · accum`, `alpha = 0.01/ms`, `beta = 0.5`); the Welford surprise estimator stays finite and regime-responsive past its 1 024-sample cap. Boundary 1 locked: `HardwareGovernor::update` braking never touches `bus.serotonin`.
- **DMN replay audit (1B):** `run_dmn_replay_step` bridges first→last nodes across traces sharing an intermediate node (strength = (|rᵢ|+|rⱼ|+0.5)/(Δtₛ+1), hypothesis evidence accumulated); `consolidate_replay_into_rules` enforces all four Phase 8 locks — Lock 1 consumed-once (`replay_count`), Lock 2 ≥ 2 distinct timestamps, Lock 3 refuted rule blocks the tick leaving traces unconsumed, Lock 4 external `obs_count`/`success_count` never mutated (confidence stays pure external Laplace).
- **Eligibility & 3-factor audit (1B):** `SynapseSlabAllocator.eligibility: Vec<f32>` is read through the intrusive O(degree) `source_eligibility`/`target_eligibility` chains (exact after `remove_synapse` unlink); `AstrocyteGate::plasticity_gate` floor 0.15 confirmed (25 spikes saturate the trace); `ThreeFactorStdp::apply_astrocyte_gated` soft bound caps weight at `w_max = 20.0`, meaningful updates (|dw| > 0.002) add the metaplasticity lock +0.08 (capped 0.95) before `exp(-dt/τ_μ)` unlock, and the astro gate scales dw by exactly its clamped value.
- **Intrinsic Motivation & Qwen Wireheading Guard (2D):** zero-heap `IntrinsicMotivation` scores 8 extended actions with `V(a)=V_goal+β·I−λ·R−μ·C` (β=0.5, λ=0.3, μ=0.2) plus a stable max-subtraction temperature softmax; `project_to_core_evidence` folds the 8 action probabilities into the 4 core D1/D2 evidence channels (group probability mass + small mean-value bonus, clamped to [0,1]) as *continuous priors only* — `ActionSelection::select_contextual_with_motivation` merges them elementwise into the evidence array before the untouched `select_contextual` competition, so no central if/else action tree is introduced (Boundary 7 intact, `encode_binary`/`decode_binary` KRTLCHK1..5 untouched). A braked governor deterministically raises `RunCommand`/`InvokeQwen` risk to 0.95 and cost to 0.90, suppressing them in the softmax. Daemon-side `verdict_has_independent_evidence` (requires `tool_calls_made > 0` AND a non-empty `evidence_summary`) gates `reinforce_context` and positive delayed STC credit, so unverified LLM text can never earn reward (wireheading guard; `SelfModel::observe_capability`'s verified-only lock stays consistent with it).

### Phase 18 Steps 4A–4D — Knowledge Pipeline & Three-Layer Memory *(Implemented)*

Steps 4A–4C (see [PRETRAINING_AND_KNOWLEDGE_PHASE9.md](PRETRAINING_AND_KNOWLEDGE_PHASE9.md)) deliver the semantic memory layer: permanent 6/6 pro-curriculum sources (`build_knowledge.py`), the full `1024D` `Qwen3-Embedding-0.6B` blockwise-INT8 ONNX semantic eye (`semantic_eye.py`, cosine gate > 0.99, 0 MB VRAM), and the pure-Rust `1024D INT8 HNSW` (`hnsw_int8.rs`, `M=32`, `efC=256`, `efS=128`, measured `Recall@10 = 1.0000`, `p95 = 5.95 ms`) fused with FTS5 via RRF plus the governor-gated CPU INT8 reranker (`reranker.py`).

**Step 4D — three-layer memory (`u-18-4-d`):** the episodic + autobiographical layers complete the triad (Semantic `1024D`+Reranker / Episodic SQLite / Autobiographical sidecar):

- **Episodic store (`tools/knowledge/episodic_store.py`, stdlib-only):** SQLite (WAL) `episodic_events` table (observation, prediction, confidence, action, outcome, `prediction_error`, `user_correction`, delayed-reward resolution, `evidence_verified`) with a contentless FTS5 index (`content=''`, explicit rowid inserts) for full-text query. CLI subcommands `record`, `resolve-reward`, `query`, `recent`, `summary` (all `--db <PATH>`). `resolve_delayed_reward` upgrades `evidence_verified` with `MAX(evidence_verified, ?)` — verification can only be added, never erased.
- **Autobiographical layer (`src/bridge/llm_organ.rs`):** `AUTOBIO\t<summary>` sidecar line type (`AUTOBIO_SUMMARY_CAP = 4096`) with `set_autobio_summary` / `autobio_summary()` / `append_autobio_history` (appends `\nAUTOBIO_MEMORY:` block to LLM context, no-op when empty); `save_memory_sidecar` writes the summary first, then preserves unknown/legacy sidecar lines verbatim (`PRESERVED_LINES_CAP = 32`); `load_memory_sidecar` parses `AUTOBIO\t` (unescape + truncate) and keeps non-empty unknown lines. `sidecar_roundtrips_autobiographical_summary_and_legacy_lines` proves the roundtrip.
- **Autobiographical summary generation:** `build_autobiographical_summary` emits a header `otobiyografik özet (verified=V, unverified=U)` and per-event lines tagged `- [verified]` / `- [unverified]` (verified = `evidence_verified=1` OR non-empty `user_correction`). **Wireheading guard:** unverified entries are never counted or tagged as verified successes.
- **Daemon cold path (`src/bin/kartol-daemon.rs`):** optional `--episodic-db <PATH>` (default off = zero behavior change). For each causally verified local outcome (`evaluate_local_action_outcome` → `Some`), a non-blocking child `episodic_store.py record` is spawned with `--verified 1` — null stdio, single in-flight child (`episodic_child.is_none()` gate), `CUDA_VISIBLE_DEVICES=""` (0 MB VRAM red line), and never inside the SNN hot loop. Unverified LLM output is never recorded.

Verification (Step 4D): `python3 -m unittest tools.knowledge.test_knowledge` → `33/33`; `cargo test --release --lib bridge::llm_organ` → `22/22`; `cargo test --release --bin kartol-daemon` → `36/36`; `cargo clippy --all-targets --all-features` → 0 new warnings in touched files; 0 MB VRAM throughout.


---

## Phase 20 Step 1B — `REGION_VISUAL` (`384..512`) Extension

- `REGION_VISUAL = 4` (`src/arena/neuron_arena.rs`) reserves neurons `384..512` (128 neurons: `384..448` 8×8 dorsal saliency, `448..480` 32 TTC/ToF sectors, `480..512` 32 ego-motion/gaze/proto-ROI) with zero overlap against `0..384`.
- Enabled only when `--vision-sock <PATH>` is passed to `kartol-daemon` (privacy-locked OFF by default); legacy 384-neuron `KRTLCHK6` files upgrade deterministically to 512 neurons via `ensure_visual_neuron_band`. See `docs/VISUAL_CORTEX_PHASE20.md`.
- **Phase 20 Step 2B:** External `kartol-vision/crates/vision-dorsal` feeds `REGION_VISUAL` (`384..512`) over bidirectional `KOBS/1` (`vision.sock` ↔ `vision_ctrl.sock`) with zero-heap log-luma time-surface and V2 border-ownership proto-objects (Experiments 1, 2, 6, 8, 10 verified detector-off). Heavy experts (`DINOv2 ViT-S/14`, `YuNet+SFace`, `YOLOX-S`) remain strictly event-triggered via `AttentionRequest` (`20 B` legacy / `24 B` extended with `expert_mask`, `modality_id`, `request_id`), gated by 8×8 IOR and `HardwareGovernor::evaluate_expert_budget`.

---

## Phase 21 — Social & Affective Cognitive Circuits (Design B) *(Implemented)*

- **Root-cause infrastructure fixes:**
  - `NeuronArena::sigma_gain` (`src/arena/neuron_arena.rs`): replaced inverted `(target / est).clamp(0.1, 10.0)` with biological negative-feedback homeostasis `(est / target).clamp(0.80, 3.0)` calibrated to the physiological per-event spike-probability band (`sigma_target = 0.20` associative, `0.15` elsewhere; `spawn_neuron` initializes `theta = 1.0`, `sigma_est = sigma_target(region)`). Quiet sensory/social neurons stay excitable without death-spiraling to threshold `10.0`, ambient silence produces strictly `0` false-positive spikes, and hyper-active Pacemaker/DMN neurons are damped back into the `~1–3 Hz` physiological band.
  - `EventQueue` (`src/bin/kartol-daemon.rs`): live `HumanUtterance` social (`SOCIAL_CHANNEL = 63`, valence-coded sub-neurons `48..62`) and Top-4 FlyHash sensory (`0..48`) spikes are pushed as `EventClass::Control` so they bypass the 50 ms `EventClass::Telemetry` coalescing window.
- **Zero-heap `SocialAppraisalEngine` (`src/cognition/social_appraisal.rs`):** replaces unconditional `bus.dopamine += 0.25` and fixed `+0.75/+0.85` STDP/BTSP credit with orthogonal valence Social Prediction Error (`SPE = valence_obs - expected_valence`), timing surprise (delayed reply ≠ negative valence), and explicit social omission (ambient silence ≠ neglect). Drives phasic `DA/NE/ACh` and signed D1/D2 `ActionSelection::reinforce_context` while preserving Boundary 1 (`serotonin` isolated). Populates `gw_features[460..468]`.
- **Verification (`tests/phase21_social_affect.rs`):** 3 independent gates — Gate 1 (excitability, synaptic propagation to associative cortex, 0 silence false positives), Gate 2 (distinct neuronal & neuromodulator signatures across 10 social scenarios), Gate 3 (Design B measurably beats Baseline and Ablation on next-turn `ActionSelection` and `GlobalWorkspaceV2`/`WorldModel` predictions).

---

## Phase 22 Step 1 — Structured Inner Thought Reservoir & Causal Broadcast Guard *(Implemented)*

- **Motivation:** Single-slot `proactive_text_is_repetitive` (`Jaccard >= 0.55`) in `kartol-daemon.rs` was bypassed 100% by A/B topic ping-pong and lacked structured thought lifecycle, persistent claim memory across restarts, verified delivery tracking, or distinct causal IDs.
- **Hot-path / Cold-path separation (`src/cognition/inner_thought.rs`):**
  - **Zero-heap hot-path (`Copy`, `10,032 B` total, `~138 ns/op` in release):**
    - `ThoughtReservoir<64>` (`7,184 B`): strictly separates `topic_hash` (grouping only; never suppresses), `thought_id` + `claim_hash` (distinct claims on the same topic allowed), `evidence_hash` (raw evidence churn alone does not force re-speech), and `revision_id` (increments only on claim shift, contradiction/refutation, or `|Δconfidence| >= 0.15`).
    - `ActiveBroadcastRing<32>` (`2,328 B`) + `EventIdempotencyRing<64>` (`520 B`): wired into live `RoomServer::poll_inbound_with_ids` source events (`eid:<u64>:` explicit source ID or deterministic `(peer_session_id, peer_event_seq)`) with five strictly distinct IDs (`EventId` ≠ `ThoughtId` ≠ `SummonId` ≠ `GenerationId` ≠ `BroadcastId`).
  - **Cold-path outreach gate & `KIT1` persistence (never called inside the SNN hot-loop):**
    - `ClaimFingerprint` (`3,352 B`): **pure-Rust 384D signed feature-hash vector** over Turkish 5-char stemmed unigrams/bigrams (`lead` + `full`) + 64-bit lead SimHash + `O(32)` lead stem overlap (`0.55·cos384_lead + 0.30·cos384_full + 0.15·ov_lead >= 0.40`). *Explicit scope note:* this is deterministic lexical/morphological feature hashing (0 extra crates, 0 MB VRAM), NOT a neural `SemanticProjector` dense sentence embedding; pure synonym paraphrases with zero shared stems are outside its detection scope. Reproducible evaluation harness: `python3 tools/eval/calibrate_inner_thought.py` (separate from the small deterministic unit test in `inner_thought.rs`).
    - `ExpressedClaimArchive`: topic/claim-indexed bounded retrieval (`O(1)` exact `claim_hash` + `O(<=16)` `topic_index` bucket + `O(<=32)` `recency_band`; capped at `MAX_ARCHIVE_ENTRIES = 2048`, measured `~8.6 µs/op` at `N = 2048`).
    - **Versioned atomic `KIT1` sidecar (`inner_thought_archive.kit1`):** `libc::flock(LOCK_EX)` + PID/nonce `.tmp` + per-line FNV-1a checksum + `tmp.sync_all()` + atomic `rename` (cleans `.tmp` on rename failure) + parent dir `fsync` (errors propagated); corrupt/truncated lines and orphan `.tmp` files are safely skipped/cleaned on startup (`KRTLCHK6` untouched). *Data-loss window:* bounded by `--checkpoint-secs` between periodic saves on sudden `SIGKILL`/power loss. *Persisted IDs:* `next_thought_id`, `next_broadcast_id`, `next_event_id`, archived `CLAIM` records, and 32-slot hot-ring seed; *ephemeral:* `EventIdempotencyRing`, `SummonId`, `GenerationId`, covert `ThoughtReservoir` slots.
- **Verified delivery & daemon integration (`src/ipc/room_socket.rs`, `src/bin/kartol-daemon.rs`):** `RoomServer::broadcast_utterance_verified` separately reports `delivered_to_user()` (connected peers > 0) and `recorded_internally()` (`insights.jsonl` flush); `InnerThoughtGuard::record_verified_broadcast` marks `Expressed` and archives ONLY when delivery succeeded, allowing retries after failed delivery. Existing `ActionCore`, `BasalGanglia`, `GlobalWorkspaceV2`, `SocialAppraisalEngine`, and `KRTLCHK6` behaviors remain untouched.

---

## Phase 22 Step 2 — Zero-Heap Autonomous `SocialParticipationLayer` *(Implemented)*

- **Module:** `src/cognition/social_participation.rs` (`40 B`, `Copy`, zero-heap, `~59 ns/op` in release).
- **Two-stage Boundary-7 decision & live outreach gate (`execute_proactive_outreach_pipeline`):**
  1. First-class silence (`OBSERVE`, `WAIT`) competes with positive conservation/deferral utilities against `THINK`, `BACKCHANNEL`, `CONTRIBUTE`, `QUESTION`, and `INTERRUPT` via max-subtracted temperature softmax (`T = 0.45`).
  2. Outreach winners must additionally clear adaptive thresholds (`θ_speak ∈ [0.25, 0.85]` + `0.20·ECE`, `θ_interrupt ∈ [0.45, 0.92]`) and minimum probability margin (`0.18`), falling back continuously to `OBSERVE` or `WAIT` otherwise. `WAIT`/`OBSERVE`/`THINK` hold proactive external broadcasts; `INTERRUPT` requires explicit critical alert conditions (`SafetyMachine::Braked` or `ContactIntent::Alert`; `VerdictKind::Refuted` alone is not an emergency interrupt).
- **Omission-distinguished & reply-correlated calibration (`KSP1` sidecar):** `theta_speak` persists atomically in `social_participation.state` (`KSP1`, `flock` + FNV-1a + parent `fsync`; `KIT1`/`KRTLCHK6` untouched). `BenignOmission` leaves `θ_speak` untouched (`Δθ = 0.0`); human feedback attribution requires explicit `reply_to_broadcast_id`, active pending probe, topical overlap (`>= 0.15`), or strong immediate reaction (`<= 10 s`, `|valence_pe| >= 0.35`) — explicitly documented as a bounded heuristic when no `reply_to_broadcast_id` is supplied.
- **Continuous prior only:** `project_to_core_evidence_deltas` feeds bounded `[-0.20, +0.20]` priors into `ActionSelection::select_contextual_with_motivation` when `!has_human_msg`; `ActionCore` remains 4 channels and Boundary 1 (`serotonin` / `HardwareGovernor`) is untouched.

---

## Phase 22 Step 3 — `LlmOrgan` Structured Thought Bridge & Hardened `kartol.chk.memory` *(Implemented)*

- **Live `ThoughtReservoir` → `LlmOrgan` sync (`src/bridge/llm_organ.rs`, `src/bin/kartol-daemon.rs`):** Real `ThoughtRecord` lifecycle transitions (`Covert` → `Candidate` → `Expressed` → `Revised` → `Contradicted`, preserving exact `thought_id` and `revision_id`) flow through `LlmWorkerHandle::sync_structured_thought` into `LlmOrgan`'s `INNER_THOUGHT_STATE:` prompt block alongside legacy `INNER_THOUGHT_HISTORY:`.
- **Concurrent-safe atomic sidecar (`kartol.chk.memory` & `KIT1`):** Both `save_*` and `load_*` acquire `libc::flock(LOCK_EX)` on the shared `.lock` file BEFORE cleaning orphan `.tmp.*` crash files, verifying per-line FNV-1a checksums on `THOUGHT\t` records, flushing (`sync_all()`), atomically renaming (cleaning `.tmp` on error), and `fsync`ing the parent directory (`KRTLCHK6` untouched).
- **Backward-compatible causal telemetry (`src/ipc/room_socket.rs`, `src/bin/kartol-daemon.rs`):** `RoomServer::broadcast_utterance_with_causal_ids` appends optional `thought_id` and `broadcast_id` JSON fields to outbound frames and `insights.jsonl`. Verified end-to-end with `200/200` release lib tests and `47/47` release daemon tests.
