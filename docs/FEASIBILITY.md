# KARTOL-CC v2.4 — Technical, Scientific & Hardware Feasibility Study

## 1. Executive Summary & Verdict

**Verdict: Conditionally Feasible (Phase 1A Verified; Phases 1B–4 Gated by Stage-Gate Criteria).**

Phase 1A (`commit f38a077`) demonstrates that a pure-Rust, zero-heap, event-driven Spiking Neural Network (SNN) cognitive core (`kartol-core`) runs within the L2/L3 cache envelope of an AMD Ryzen 7 7735HS (AVX2) with **36.15 ns** single-neuron ED-ALIF+STD updates and **885.97 µs** per 10,000 events at the default `partition_size = 512`, while passing all six Phase 1A verification experiments (`Exp A`–`Exp F`).

Feasibility for Phases 1B–4 is **conditional** on:
1. Soft-bounded STDP weight calibration in Phase 1B (motivated by `Exp B` unbounded weight growth `w = 50.000`).
2. Strict child-process VRAM isolation (`kartol-gpu-worker` exiting before Regime B) to operate within the 8 GB VRAM ceiling of the NVIDIA RTX 4060 Laptop GPU.
3. Maintaining all 8 architectural boundaries (no LLM-as-controller drift, no hardware-safety coupling to serotonin, no unverified/AVX-512 dependencies).

*Epistemic Boundary:* This document strictly separates **measured Phase 1A telemetry** (`commit f38a077`) from **analytical estimates** for Phases 1B–4. No claim of subjective consciousness or absolute risk elimination is made.

---

## 2. Target Hardware Envelope

| Resource | Specification | Engineering Implication |
|---|---|---|
| **CPU** | AMD Ryzen 7 7735HS (Zen 3+, 8C/16T) | **AVX2 only (no AVX-512)**. `512 KiB` L2 per core, `32 MiB` shared L3. |
| **RAM** | 48 GB DDR5-4800 | Ample host memory for pre-allocated SoA arenas, slab pools, and host-side `llama.cpp` KV/layer offload (*Implemented — Phase 4/5*). |
| **GPU** | NVIDIA RTX 4060 Laptop (8 GB VRAM, 75 W) | Not used in Phase 1A. Tight 8 GB ceiling requires strict Regime A/B process-level VRAM handoff (*Implemented — Phases 3–5*). |
| **OS** | Pop!_OS 22.04 LTS | Linux `inotify` / `/proc` sensory feeds and NVML telemetry (*Implemented — Phase 2*). |

---

## 3. Byte-Level RAM & 512 KiB L2 Working-Set Analysis

### 3.1 `NeuronArena` (`NEURON_CAPACITY = 65_536`, `src/arena/neuron_arena.rs`)

All arrays are pre-allocated at construction time (zero heap allocation in the simulation loop):

| Field(s) | Element Type | Count | Bytes |
|---|---|---|---|
| `v, theta, s_trace, x_resource, sigma_est, pre_trace, post_trace` (7 arrays) | `f32` (4 B) | `65,536 × 7` | `1,835,008 B` (`1.75 MiB`) |
| `t_last, t_spike, spike_count` (3 arrays) | `u64` (8 B) | `65,536 × 3` | `1,572,864 B` (`1.50 MiB`) |
| `region_id` (1 array) | `u8` (1 B) | `65,536` | `65,536 B` (`64 KiB`) |
| `active_mask, mature_mask, pacemaker_mask` (3 bitsets) | `u64` (8 B) | `1,024 × 3` | `24,576 B` (`24 KiB`) |
| `FreeList.ids` | `u32` (4 B) | `65,536` | `262,144 B` (`256 KiB`) |
| **Total `NeuronArena`** | — | **65,536 neurons** | **`3,759,128 B` (~`3.59 MiB`)** |

**Per-neuron footprint:** `~57.4 bytes/neuron` (including free-list and bitsets).

**L2 Cache Working Set (`512 KiB` L2/core on Zen 3+):**
- At default `partition_size = 512` neurons: `512 × 57.4 B ≈ 29.4 KiB` per partition — fits comfortably inside L1d (`32 KiB`) / L2 (`512 KiB`) with headroom for synapse slabs and the 4-ary `EventQueue` heap.
- **Measured Phase 1A validation (`benches/core_bench.rs`):** Sweeping 10,000 events across `{256, 512, 1024, 2048}` confirmed `partition_size = 512` as the fastest point (`885.97 µs` vs. `900.13 µs` at 256, `906.96 µs` at 1024, `899.23 µs` at 2048).

### 3.2 `SynapseSlabAllocator` (`SLAB_SIZE = 32`, `src/arena/synapse_slab.rs`)

Per synapse slot (`u32` sources & targets; `u16` forbidden):
- `sources (4 B) + targets (4 B) + weights (4 B) + eligibility (4 B) + metaplasticity (4 B) + delays_us (4 B) + alive (1 B) + free_slots (4 B) = 29 B/synapse`.
- At `1,048,576` (`1M`) synapses (*analytical scaling estimate*): `~29.0 MiB` — fits within the `32 MiB` L3 cache alongside the `3.59 MiB` `NeuronArena`.
- At `16,777,216` (`16M`) synapses (*analytical scaling estimate*): `~464 MiB` — < 1% of the 48 GB DDR5-4800 RAM budget.

### 3.3 Runtime Structures (`EventQueue` & `EpisodicBuffer`)
- `EventQueue` (`src/runtime/event_queue.rs`): `Event` is `24 B` (aligned); `last_tel_us` is `65,536 × 8 B = 512 KiB`. A 65,536-event queue occupies `~2.0 MiB`.
- `EpisodicBuffer` (`RingBuffer<EpisodicTrace, 4096>`, `src/dmn/episodic_replay.rs`): `EpisodicTrace` is `48 B` (`4096 × 48 B = 192 KiB`).

---

## 4. 8 GB VRAM & Regime A / B Isolation Analysis *(Implemented — Phases 3–5)*

An NVIDIA RTX 4060 Laptop GPU provides **8 GB (8,192 MiB) VRAM**. Running both an SNN CUDA context and a quantized `Qwen4-35B-A3B` (`llama.cpp`, MoE partial GPU offload) inside the same process risks `~300–500 MiB` of persistent CUDA context fragmentation and OOM contention.

**Architectural Mitigation (Child-Process Isolation):**
- **Phase 1A (Current):** Zero GPU/CUDA dependencies in `Cargo.toml`. `GpuWorkerController` (`src/runtime/mod.rs`) defines the trait boundary (`submit`, `poll`, `shutdown`) for an isolated child process.
- **Regime A (Autonomous SNN — Implemented Phase 3):** `kartol-gpu-worker` runs as a separate OS child process for optional batch acceleration while `llama.cpp` is offline.
- **Regime B (Specialist Summon — Implemented Phases 4–5):** When `ActionCore::N_SUMMON_LLM` wins D1/D2 competition, the host calls `GpuWorkerController::shutdown()`, waiting for `kartol-gpu-worker` to `exit` so the OS/driver reclaims 100% of its CUDA context before invoking `llama.cpp`.

---

## 5. P0 / P1 / P2 Architectural Decision Table

| Priority | Decision | Status | Code Reference |
|---|---|---|---|
| **P0** | Decouple `HardwareGovernor` (`SafetyMachine`) from `NeuromodulatorBus` (`serotonin`); hardware safety always overrides | **Implemented (1A)** | `src/governor/mod.rs`, `src/modulator/bus.rs` |
| **P0** | 3-class `EventQueue` (4-ary Min-Heap): lossless `Control`/`Reward`, 50 ms coalesced `Telemetry` | **Implemented (1A)** | `src/runtime/event_queue.rs` |
| **P0** | Zero heap allocation in simulation loops; pre-allocated SoA `NeuronArena` (65,536) & 32-slot `SynapseSlabAllocator` (`u32` targets) | **Implemented (1A)** | `src/arena/neuron_arena.rs`, `synapse_slab.rs` |
| **P0** | Pure-Rust CPU/AVX2 core (no AVX-512, no Phase 1A GPU/CUDA deps); `GpuWorkerController` trait only | **Implemented (1A)** | `Cargo.toml`, `.cargo/config.toml`, `src/runtime/mod.rs` |
| **P1** | Soft-bounded STDP weight calibration (`w_max = 20.0`) + zero-heap `apply_multiplicative_scaling` | **Implemented (1B)** | `src/plasticity/stdp_three_factor.rs` |
| **P1** | Linux sensory/telemetry daemon (`inotify`, `/proc`, `kartol-daemon`) | **Implemented (2)** | `src/sensory/`, `src/bin/kartol-daemon.rs` |
| **P1** | Atomic binary checkpoint & crash recovery (`KRTLCHK1`, FNV-1a checksum, daemon `--resume`) | **Implemented (3.1)** | `src/persistence/checkpoint.rs`, `src/bin/kartol-daemon.rs` |
| **P1** | Dynamic NVML GPU telemetry feed (`NvmlObserver`) + `HardwareGovernor::can_enter_regime_b` | **Implemented (3.2)** | `src/sensory/nvml_observer.rs`, `src/governor/mod.rs` |
| **P2** | Child-process `kartol-gpu-worker` & `RegimeManager` VRAM handoff (50-handover `0 MiB` delta verified) | **Implemented (3.2)** | `src/bin/kartol-gpu-worker.rs`, `src/regime/mod.rs` |
| **P2** | Regime-aware `HardwareGovernor` (`7.5 GB` Regime B VRAM thermal-only exemption; sticky when daemon shares `--llm-endpoint`, `ea19b82`) | **Implemented (4.2)** | `src/governor/mod.rs`, `src/regime/mod.rs` |
| **P2** | Autonomous `HostToolBroker` (`ToolPolicy::Autonomous` default: `write_file`/`append_file`/`run_command`, optional `--sandbox-readonly`), non-blocking 2-stage `LlmOrgan`, `0600` Unix room socket (`kartol-room`) | **Implemented (4.2)** | `src/bridge/`, `src/ipc/`, `src/bin/kartol-room.rs` |
| **P2** | Inside-Out `ContingencyTracker`, BECCA `FeatureChunker`, CLARION RER `RuleTable`, STC `SynapticTagRing` | **Implemented (4.1)** | `src/cognition/` |

---

## 6. Stage-Gate Exit Criteria

| Gate | Entry | Required Exit Evidence | Status |
|---|---|---|---|
| **Gate 1A** | Core spec & P0 rules | `cargo check` clean; 6/6 experiments (`Exp A`–`F`) PASS; Criterion single-neuron & partition sweep recorded | **PASSED (`f38a077`)** |
| **Gate 1B** | Gate 1A | Soft-bounded STDP (`w_max = 20.0`) + `apply_multiplicative_scaling` + 10-minute stability (`Exp G`, `6.72 Hz`, `mean_w = 5.053`, 0 reallocs) | **PASSED (`28aa61b`)** |
| **Gate 2** | Gate 1B | Live `/proc` + `inotify` storm test (`1000 -> 32` coalesced, `20/20` Control & Reward lossless) + `kartol-daemon` JSONL & `SIGTERM` shutdown (11/11 PASS) | **PASSED (`8824d5c`)** |
| **Gate 3.1** | Gate 2 | Atomic binary checkpoint (`< 1000 ms` load: measured `58 ms`), 1-byte corruption guard, daemon `--checkpoint`/`--resume` lifecycle (13/13 PASS) | **PASSED (`318eaa3`)** |
| **Gate 3.2** | Gate 3.1 | Dynamic NVML (`8188 MiB` RTX 4060, `7805 MiB` free) + 50 consecutive Regime A $\leftrightarrow$ B CUDA handovers (`after_5 = 7805 MiB`, `after_50 = 7805 MiB`, **`delta = 0 MiB`**, 0 zombies; 15/15 PASS) | **PASSED** |
| **Gate 4** | Gate 3.2 | Inside-Out Contingency (`Exp H` PASS), autonomous `HostToolBroker` (`write_file`/`append_file`/`run_command` + optional sandbox), `7.55 GB` Regime B VRAM exemption + `93 C` thermal brake, non-blocking 2-stage `LlmOrgan` + `0600` `kartol-room` E2E & `< 1 ms` SNN offline autonomy lock (**20/20 PASS**) | **PASSED** |

---

## 7. FMEA-Style Risk & Residual-Risk Matrix

| Failure Mode | Impact | Mitigation | Residual Risk |
|---|---|---|---|
| **Runaway epileptic excitation** | Network saturation, loss of selectivity | Tsodyks-Markram STD (`u_se`, `x_resource`) + feed-forward `DentateGate` (`r_seizure = 80 Hz` cutoff) + regional $\sigma$ homeostasis | **Low** (verified in `Exp A`; multi-cluster recurrence to be stress-tested in 1B) |
| **Unbounded STDP weight growth** | Synaptic saturation (`Exp B` Phase 1A observed `w = 50.0`) | Phase 1B soft-bounded STDP (`w_max = 20.0`) + `apply_multiplicative_scaling` | **Low** (verified in `Exp B` `18.461` & `Exp G` `5.053`) |
| **Metaplasticity lock (plasticity freeze)** | Inability to learn new tasks | Exponential `mu_ij` decay (`tau_mu_ms = 5_000.0`) + silent-synapse neurogenesis when `mean_mu > 0.75` | **Low** (verified in `Exp D`) |
| **Noisy-TV curiosity trap** | Exploration wasted on irreducible random noise | $O(1)$ Hawkes + Welford surprise pre-filter + dopamine-gated learning progress | **Low–Medium** (verified in `Exp F`; real OS noise streams to be tested in Phase 2) |
| **8 GB VRAM OOM / CUDA context leak** | Crash during Regime B LLM summon | Child-process `kartol-gpu-worker` `exit` before `llama.cpp` launch | **Low** (verified on live RTX 4060: 50 CUDA handovers, `0 MiB` delta) |
| **Hardware thermal/RAM overload** | Host instability | Independent `HardwareGovernor` (`SafetyMachine`) with `metabolic_throttle` (`0.1..=1.0`) overriding all biological paths | **Low** (logic implemented; live NVML/OS sensors in Phase 2) |
