# AGENTS.md — Engineering Constitution for `kartol-core`

This document is the binding reference for all coding agents and human contributors working in the `kartol-core` (KARTOL-CC v2.4) repository.

## 1. Project Identity
- **KARTOL-CC** is an event-driven, developmental Spiking Neural Network (SNN) cognitive core written in pure Rust (Phase 1A).
- It is **not** an LLM orchestration framework, RAG pipeline, or prompt router.
- `Qwen4-35B-A3B` (`llama.cpp`, *Implemented — Phase 5 live operation*) is an external specialist organ invoked only when `ActionCore::N_SUMMON_LLM` wins basal-ganglia competition — never the central controller.
- Do not claim subjective consciousness; the engineering goal is functional autonomy and continuous structural adaptation.
- **Phase 9 (Implemented — Pretraining & Knowledge Pipeline, complete):** offline-first knowledge pipeline — `tools/knowledge/` Python sidecar (SQLite FTS5 builder, hybrid FTS5+384D semantic search, `cloud_pilot_runner.py` Kaggle/Colab/local pilot orchestrator) plus zero-heap Rust cognition (`SemanticProjector`, standalone URCHIN `SequencePredictionOrgan` with URCN1 format, `kartol-train` binary, optional daemon `--urchin-weights` hook). The pure-Rust core stays GPU-free and crate-free; heavy Python packages (`datasets`, `torch`) are lazy-imported and never required for CI. See [docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md](docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md).
- **Phase 10 (Implemented — Organismic Continuity & Embodied Loop):** closes the remaining organism-level loops — unified hybrid sensory projection (`PopulationEncoder` + `SemanticProjector`), universal lossless 256-byte UTF-8 URCHIN tokenizer parity between `train_urchin.py` and `kartol-daemon`, selective learning-progress dopamine gating (no unconditional external reward), causal DMN/STC tracking (real `FeatureChunker` feature chains in `EpisodicBuffer` + zero-heap `ActiveSynapseRing` → `SynapticTagRing` credit), and embodied `ActionCore::N_EXPLORE` (zero-LLM endogenous associative probe via `pick_exploration_target`) plus the organ-to-SNN experiential feedback loop (completed turns re-encode their `evidence_summary` as `EventSource::Internal` Top-4 spikes on neurons `0..62` with verdict-gated delayed STC credit).

## 2. Eight Invariant Architectural Boundaries
1. **Hardware Safety ≠ Serotonin:** `HardwareGovernor` / `SafetyMachine` (`src/governor/mod.rs`) is strictly decoupled from `NeuromodulatorBus` (`src/modulator/bus.rs`) and always takes priority over every biological modulator path.
2. **LLM Is Not Controller:** No control loop may depend on an external LLM to remain alive, regulate homeostasis, or select baseline actions.
3. **Endogenous Autonomy (Regime A):** With external input at zero and any LLM offline, the core sustains discrete `EventSource::Internal` rhythm via `EndogenousPacemaker` (`SO = 1.5 Hz`, `Spindle = 12 Hz`, `SEED_COUNT = 16`), DMN replay, and local plasticity. Continuous current injection is forbidden.
4. **Storage ≠ Learning:** Retaining episodic traces in `EpisodicBuffer` does not constitute learning; learning requires synaptic modification (`ThreeFactorStdp`) or structural adaptation (`rewire_synapses`, silent-synapse neurogenesis).
5. **Gated Neurogenesis:** New neurons are spawned immature (`mature = false`) only when regional prediction error is high (`>= prediction_error_threshold`) AND mean metaplasticity `mean_mu > 0.75` (`MU_NEUROGENESIS_GATE`). Immature neurons emit no outgoing spikes (`EventDrivenAlif::on_event` returns `None`) and only accumulate eligibility until `evaluate_neurogenesis`.
6. **Surprise ≠ Curiosity:** Novelty/surprise is pre-filtered via `NeuromodulatorBus` ($O(1)$ incremental Hawkes intensity + Welford surprise z-score) and learning-progress gating (*Noisy-TV* resistance).
7. **No Central `if/else` Action Tree:** Action selection across `N_OBSERVE`, `N_EXPLORE`, `N_CONSOLIDATE`, `N_SUMMON_LLM` must use score-array D1/D2 competition (`ActionSelection::select`), never a central `if/else` decision tree.
8. **Hardware & Dependency Hygiene:** Target CPU is AMD Ryzen 7 7735HS (Zen 3+, **AVX2 only — NO AVX-512**). Never add unverified crates or hardware-incompatible SIMD dependencies. Phase 1A has **no GPU/CUDA dependency**; `GpuWorkerController` (`src/runtime/mod.rs`) is a child-process isolation trait only.

## 3. Hard Runtime Rules
- **Zero Heap Allocation in Simulation Loops:** All neuron (`NEURON_CAPACITY = 65_536`) and synapse (`DEFAULT_SYNAPSE_CAPACITY = 16_384`) pools, `EventQueue`, and `EpisodicBuffer` (`4096`) are pre-allocated at construction. `malloc`/`free` or dynamic `Vec` growth inside hot simulation loops is forbidden. Synapse adjacency uses the zero-heap intrusive graph (`first_out`/`next_out`, `first_in`/`next_in`, `SYNAPSE_NONE = u32::MAX` sentinel) — walk chains, never scan all slots.
- **32-bit Synapse Addressing:** Synapse `sources` and `targets` in `SynapseSlabAllocator` must be `u32` (`u16` is forbidden).
- **3-Class Event Queue:** Telemetry is capped at 90% heap capacity with `COALESCE_WINDOW_US = 50_000` (50 ms) per-neuron coalescing (updated only after acceptance) and neuron-ID bounds validation; the top 10% headroom is reserved exclusively for `EventClass::Control` and `EventClass::Reward` (never coalesced), and any overflow is tracked via `dropped_control_reward` / `dropped_telemetry` counters.
- **No Fixed `dt = 1 ms` Stepping:** `EventDrivenAlif::on_event` uses analytic exponential integration over event gaps.

## 4. Module Map (`src/`)
| Module | File(s) | Responsibility |
|---|---|---|
| `arena` | `src/arena/neuron_arena.rs`, `synapse_slab.rs` | Cache-aware SoA `NeuronArena` (default `partition_size = 512`), bitset lifecycle, `SynapseSlabAllocator` (16,384 slots) with zero-heap intrusive outgoing/incoming adjacency (`first_out`/`next_out`, `first_in`/`next_in`) |
| `neuron` | `src/neuron/ed_alif.rs` | `EventDrivenAlif` + Tsodyks-Markram STD + regional $\sigma$ homeostasis |
| `gate` | `src/gate/dentate_gate.rs` | Feed-forward `DentateGate` seizure barrier (decoupled from serotonin) |
| `pacemaker` | `src/pacemaker/endogenous.rs` | `EndogenousPacemaker` (discrete `Internal` SO + spindle waves; Phase 16 `O(1)` integer-division `advance(t)`) |
| `plasticity` | `src/plasticity/stdp_three_factor.rs`, `btsp.rs` | `ThreeFactorStdp`, `AstrocyteGate` (AGMP 4th factor), `BtspRule` (behavioral-timescale plasticity), metaplasticity relaxation, silent-synapse neurogenesis — see `docs/NEUROPLASTICITY_PHASE7.md` |
| `modulator` | `src/modulator/bus.rs` | `NeuromodulatorBus` (cognitive signals + $O(1)$ Hawkes + adaptive Welford surprise with `WELFORD_COUNT_CAP = 1024.0`); Phase 8 decoupled per-channel decay via `tick_decoupled` (DA 1.5 s, NE 3 s, ACh 5 s, 5-HT 20 s) — see `docs/COGNITIVE_ARCHITECTURE_PHASE8.md` |
| `governor` | `src/governor/mod.rs` | `HardwareGovernor` / `SafetyMachine` (`metabolic_throttle` in `0.1..=1.0`, Phase 16 GPU thermal brake hysteresis in `update()`) |
| `dmn` | `src/dmn/episodic_replay.rs` | `EpisodicBuffer` (`RingBuffer<EpisodicTrace, 4096>`, `invalidate_feature_node`) + `run_dmn_replay_step` |
| `action` | `src/action/basal_ganglia.rs` | `ActionSelection` D1/D2 competition + plastic contextual `[context][core]` D1/D2 reinforcement |
| `runtime` | `src/runtime/event_queue.rs`, `mod.rs` | 4-ary Min-Heap `EventQueue` (90% Telemetry / 10% Control-Reward headroom, bounds-checked, `dropped_control_reward` / `dropped_telemetry` counters) + `GpuWorkerController` trait |
| `sensory` | `src/sensory/proc_observer.rs`, `inotify_transducer.rs`, `nvml_observer.rs`, `desktop_sensory.rs` | Zero-alloc `/proc` & dynamic `dlopen` NVML (`HardwareGovernor` only) + raw `libc` `inotify` transducer + crash-isolated `dlopen` X11 `DesktopSensoryHandle` (active window/idle → neurons `48..62`/`62`; no keystrokes, pointer, or pixels) |
| `persistence` | `src/persistence/checkpoint.rs` | Atomic little-endian binary checkpoint (`KRTLCHK1`..`KRTLCHK5`, FNV-1a checksum, `.tmp` + `sync_all` + `rename`; v3 adds full self-model + 65,536-neuron `AstrocyteGate`; v4 adds `DaemonContinuityState` + optional URCHIN runtime state; v5 appends fixed 666-byte integrity extension — `FeatureChunker.generation` + `evicted_count`, `RuleTable` `replay_support`/`provenance`, generation-validated feature chain, URCHIN `model_fingerprint()` — with full v1–v5 compatibility and error-atomic loads) |
| `regime` | `src/regime/mod.rs` | `RegimeManager` (`RegimeAOffline` $\leftrightarrow$ `RegimeBLlmActive`, zero-zombie worker shutdown, VRAM gate) |
| `cognition` | `src/cognition/active_inference.rs`, `src/cognition/contingency.rs`, `epistemic_bridge.rs`, `epistemic_prediction.rs`, `population_encoder.rs`, `global_workspace.rs`, `metacognitive.rs` | Zero-heap Phase 14/15 heuristic Expected Free Energy rollout (`evaluate_expected_free_energy`: bounded $f_0 \to f_1 \to f_2$ `RuleTable` scan, confidence- and branching-aware ambiguity $H_{2\text{step}}$, signed policy priors clamped to $[-0.20, +0.30]$ preserved in BG evidence as continuous terms only), Inside-Out `ContingencyTracker`, `SensoryLexicon`, BECCA `FeatureChunker` (saturation eviction of lowest-`co_count` unpromoted slot), CLARION `RuleTable`, STC `SynapticTagRing`, zero-heap Phase 6 `EpistemicPredictionEngine` (`EpistemicSignal`: bounded prediction error / omission / uncertainty / drive ≤ 2.2 feeding BG D1/D2 competition), zero-heap 2048-bit n-gram FlyHash `PopulationEncoder` (`Sdr2048`, 64 active bits, Top-8 projection onto sensory neurons `0..62`), zero-heap Phase 8 4-slot WTA `SpikingGlobalWorkspace` + `AgentCapabilityModel`, and zero-heap `MetacognitiveMonitor` (5-bin `CALIBRATION_STATE` ECE + Brier EMA + `ACTION_OUTCOME_ERROR`; Phase 14 Step 1B: binary codec + active precision weighting — miscalibration raises ACh/NE, calibration supports 5-HT, purely cognitive Boundary-1 driver) — see `docs/COGNITIVE_ARCHITECTURE_PHASE8.md` |
| `bridge` | `src/bridge/tool_broker.rs`, `policy.rs`, `llm_organ.rs` | Autonomous `HostToolBroker` (`ToolPolicy::Autonomous` default + pure-Rust `PolicyConfig` via `--policy` / `~/.config/kartol/policy.conf`, see `docs/policy.conf.example`) + non-blocking 2-stage `LlmOrgan` (`daily_budget = 500`, `0` = unlimited, `max_tool_steps = 12`, Phase 16 Step 2B cold-path autobiographical memory sidecar `<checkpoint_path>.memory`); resilient Stage B parsing via `sanitize_llm_json_payload` + strict HTTP status rejection |
| `ipc` | `src/ipc/room_socket.rs` | Non-blocking `0600` Unix domain socket `RoomServer` (`SOCIAL_CHANNEL = 63`) + `insights.jsonl` |
| `bin` | `src/bin/kartol-daemon.rs`, `kartol-gpu-worker.rs`, `kartol-room.rs` | Headless daemon (`--room`/`--llm-endpoint`/`--policy`/`--sandbox-readonly`/`--no-desktop-sensory`/`--social-quiet-secs`), isolated GPU worker, and shared room client |

## 5. Mandatory Verification Before Commit
Every change must pass (Phase 16 Step 2B verified: `151/151` `--lib --bins` + all 17 release integration suites — `daemon_phase2`, `sensory_phase2`, `persistence_phase3/5`, `contingency_phase4`, `organ_room_phase4`, `policy_discovery_phase5`, `plasticity_phase7`, `phase8_baseline/workspace/replay_ablation/metacognition`, `phase9_pretrain`, `phase9_urchin_equiv`, `phase16_train_live_parity`, `experiments`, `soak_phase5` — `46/46` passing, `python3 -m unittest tools/knowledge/test_knowledge.py` 25/25, and `cargo clippy --all-targets --all-features` with 0 errors and 0 new warnings vs baseline):
```bash
cargo check
cargo test -- --nocapture
```
For performance-sensitive changes in `arena`, `neuron`, or `runtime`, also run:
```bash
cargo bench --bench core_bench
```
