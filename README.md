# KARTOL-CC v2.4 (`kartol-core`)

**KARTOL-CC** (*Evolvable Artificial Cognitive Core*) is an event-driven, developmental Spiking Neural Network (SNN) cognitive core implemented in pure Rust (Phase 1A, CPU/AVX2).

> **What KARTOL-CC is NOT:** It is not an LLM orchestration framework, RAG pipeline, or prompt router. External language models (`Qwen4-35B-A3B` via `llama.cpp`, *Planned — Phase 3/4*) are treated strictly as an external specialist organ invoked only when `ActionCore::N_SUMMON_LLM` wins basal-ganglia competition. No claim of subjective consciousness is made; the engineering target is functional autonomy and continuous structural adaptation.

---

## Architecture & Regime A / B Dataflow

```mermaid
flowchart LR
    EXT["External Events (Sensory / OS)"] --> EQ["EventQueue (4-ary Min-Heap)<br/>Control & Reward: lossless<br/>Telemetry: 50 ms coalescing"]
    PM["EndogenousPacemaker<br/>SO 1.5 Hz + Spindle 12 Hz<br/>(Discrete Internal Spikes)"] --> EQ
    EQ --> ARENA["NeuronArena (SoA, 65,536)<br/>EventDrivenAlif + STD"]
    ARENA <--> SLAB["SynapseSlabAllocator<br/>32-slot slabs, u32 targets"]
    ARENA --> GATE["DentateGate<br/>Feed-forward seizure barrier"]
    ARENA --> STDP["ThreeFactorStdp<br/>Metaplasticity + Silent Neurogenesis"]
    MOD["NeuromodulatorBus<br/>DA / NA / ACh / 5-HT<br/>O(1) Hawkes + Surprise"] --> STDP
    MOD --> BG["ActionSelection (D1/D2)<br/>N_OBSERVE | N_EXPLORE<br/>N_CONSOLIDATE | N_SUMMON_LLM"]
    ARENA --> DMN["DMN EpisodicBuffer (4096)<br/>Associative Replay"]
    DMN --> ARENA
    GOV["HardwareGovernor (SafetyMachine)<br/>CPU / RAM / GPU -> metabolic_throttle<br/>(Independent of 5-HT, highest priority)"] -.-> ARENA

    subgraph REGIME_A["Regime A — Autonomous Core (LLM Offline)"]
        ARENA
        DMN
        GPUW["kartol-gpu-worker<br/>(Planned — Phase 3/4, child process)"]
    end

    subgraph REGIME_B["Regime B — Specialist Summon (Planned — Phase 3/4)"]
        LLM["Qwen4-35B-A3B (llama.cpp)<br/>Full 8 GB VRAM after worker exit"]
    end

    BG -- "N_SUMMON_LLM wins<br/>(gpu-worker exits first)" --> LLM
```

---

## Verified Phase 1A Results (`commit f38a077`)

### Scientific Verification Experiments (`tests/experiments.rs`)

| Experiment | Objective | Observed Result | Status |
|---|---|---|---|
| **Exp A** | Endogenous rhythm (`1.0..=15.0 Hz`, 0 external input, 60 s) vs. epilepsy without STD + `DentateGate` | Control: `8.42 Hz` (809 waves); Epilepsy: `100.0 Hz` (`> 80 Hz`) | **PASS** |
| **Exp B** | Temporal sequence learning (`A -> B -> C`) with delayed dopamine & soft-bound STDP | `w(A->B) = 18.461`, `w(B->C) = 18.461` (`< 0.98 * w_max = 19.6`); `A` predicts `B +1`, `C +1` | **PASS** |
| **Exp C** | DMN associative replay (`A -> X`, `X -> B` $\Rightarrow$ `A -> B`, no external input) | `1` link (`A -> B`) synthesized; `hypo[X] > 0` | **PASS** |
| **Exp D** | Silent-synapse neurogenesis vs. fixed topology on over-capacity task | Fixed error `0.50` $\rightarrow$ Neurogenesis error `0.00` | **PASS** |
| **Exp E** | 20% lesion tolerance (`despawn_neuron`) & homeostatic + STDP recovery | Pre `1.00` $\rightarrow$ Post-lesion `0.00` $\rightarrow$ Recovery `1.00` | **PASS** |
| **Exp F** | Noisy-TV resistance: learnable pattern vs. random noise channel | `w_pat = 0.976 > w_noisy = 0.00`; selection: `N_EXPLORE` | **PASS** |
| **Exp G** | Phase 1B 10-minute (600 s) stability, multiplicative scaling & zero reallocation | `6.72 Hz` (`1.0..=15.0 Hz`), `mean_w = 5.053 < 0.85 * w_max`, 32 consolidations, 0 reallocs | **PASS** |
| **Exp H** | Phase 4.1 Inside-Out Contingency & social timing without labels or `if/else` | `Self=0.936`, `Obj=1.000`, `Social=0.745` (`vocal_c=0.75`); busy $\rightarrow$ `N_OBSERVE`, receptive $\rightarrow$ `N_SUMMON_LLM` | **PASS** |

*Note on Exp B:* Unbounded additive weight growth (`w = 50.000`) is intentionally documented as the calibration driver for Phase 1B soft-bounded STDP (see [EXPERIMENTS_PHASE1A.md](docs/EXPERIMENTS_PHASE1A.md)).

### Criterion Benchmarks (`benches/core_bench.rs`)

Measured on AMD Ryzen 7 7735HS (Zen 3+, AVX2, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `target-cpu = native`):

| Benchmark | Parameter | Median Time | 95% CI |
|---|---|---|---|
| `ed_alif_std_single_neuron` | 1 neuron (`on_event`) | **36.15 ns** | `[36.054 ns, 36.249 ns]` |
| `cache_aware_partition_10k_events` | `partition_size = 256` | `900.13 µs` | `[896.04 µs, 907.20 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 512` *(default)* | **`885.97 µs`** | `[883.73 µs, 887.99 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 1024` | `906.96 µs` | `[897.59 µs, 925.12 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 2048` | `899.23 µs` | `[895.97 µs, 902.58 µs]` |

---

## Target Hardware Envelope

- **CPU:** AMD Ryzen 7 7735HS (Zen 3+, 8C/16T, **AVX2 only — no AVX-512**, 512 KiB L2/core, 32 MiB L3)
- **RAM:** 48 GB DDR5-4800
- **GPU:** NVIDIA RTX 4060 Laptop (8 GB VRAM, 75 W) — *not used in Phase 1A; isolated child-process worker planned for Phase 3/4*
- **OS:** Pop!_OS 22.04 LTS

---

## Build, Test & Benchmark

```bash
# Type-check core library
cargo check

# Run all 20 verification & integration tests (Phase 1A/1B + Phase 2 + Phase 3 + Phase 4)
cargo test -- --nocapture

# Run Criterion benchmarks (single-neuron ED-ALIF+STD & cache-partition sweep)
cargo bench --bench core_bench

# Build all 3 release binaries (kartol-daemon, kartol-gpu-worker, kartol-room)
cargo build --release --bins
./target/release/kartol-daemon --watch . --report-ms 1000 --checkpoint /tmp/kartol.chk --checkpoint-secs 60 --resume --room --llm-endpoint 127.0.0.1:8080
# In another terminal (shared room presence):
./target/release/kartol-room
```

---

## Roadmap (Phases 1–5)

- **Phase 1A (Implemented — `commit f38a077`):** Pure-Rust CPU/AVX2 zero-heap neural engine, 10 core modules, 6 verification experiments, Criterion benchmarks.
- **Phase 1B (Implemented):** Soft-bounded STDP (`w_max = 20.0`), zero-heap `apply_multiplicative_scaling` for `N_CONSOLIDATE`, and 10-minute stability verification (`Exp G`, 7/7 tests PASS, `36.05 ns` single-neuron latency).
- **Phase 2 (Implemented — Linux Sensory & Headless Daemon):** Zero-alloc `/proc` observer (`ProcObserver`) feeding `HardwareGovernor`, raw `libc` `inotify` transducer (`InotifyTransducer`) with 50 ms telemetry coalescing, and `kartol-daemon` (`libc::poll` event loop, `SIGINT`/`SIGTERM` graceful shutdown, JSONL heartbeats; 11/11 tests PASS). NVML GPU telemetry feed remains planned for Phase 3.
- **Phase 3 (Implemented — Atomic Persistence, Dynamic NVML & Isolated GPU Worker):** Pure-Rust little-endian binary checkpointing (`KRTLCHK1`, FNV-1a checksum, `37–58 ms` load), dynamic `dlopen` `NvmlObserver` feeding `HardwareGovernor` (`can_enter_regime_b`), isolated child-process `kartol-gpu-worker` (`--probe-cuda` 32 MiB VRAM), and `RegimeManager` verified across **50 consecutive Regime A $\leftrightarrow$ B handovers on RTX 4060 with `0 MiB` VRAM delta** (`7805 MiB -> 7805 MiB`, 0 zombies; **15/15 tests PASS**).
- **Phase 4 (Implemented — Inside-Out Autonomy, Open Effector Tools, 2-Stage `LlmOrgan` & Shared Room):**
  - *Part 1:* Zero-heap `ContingencyTracker` + `SensoryLexicon`, plastic contextual D1/D2 matrices, BECCA `FeatureChunker`, CLARION RER `RuleTable`, STC `SynapticTagRing`, verified via `Exp H`.
  - *Part 2:* Regime-aware `HardwareGovernor` (`7.5 GB` Regime B VRAM exemption with thermal/RAM braking preserved), autonomous `HostToolBroker` (`ToolPolicy::Autonomous` default: open filesystem navigation, `write_file`, `append_file`, `run_command`, wired to `ActionKind::SelfWrite` corollary discharge; optional `--sandbox-readonly`), pure-Rust non-blocking 2-stage OpenAI `LlmOrgan` (`LlmWorkerHandle`, `enable_thinking: false` + `json_schema`), `0600` Unix domain socket `RoomServer` + `kartol-room` (`SOCIAL_CHANNEL = 63`), and E2E mock Qwen + fast `< 1 ms` SNN offline autonomy (**20/20 tests PASS**).
- **Phase 5 (Implemented — `KRTLCHK2` Cognitive Continuity):** Pure-Rust atomic checkpoint v2 (`KRTLCHK2`, FNV-1a checksum, `.tmp` + `sync_all()` + `rename()`) extending the `KRTLCHK1` core payload with the six Phase 4 cognitive structures; `kartol-daemon` `--checkpoint` / `--resume` lifecycle now persists and restores the full Phase 4 cognitive state (`ContingencyTracker`, `SensoryLexicon`, `FeatureChunker`, `RuleTable`, `SynapticTagRing`, contextual D1/D2) with monotonic `t_ms` continuation and backward-compatible v1 loading (**4/4 tests PASS**).

---

## Documentation

- [AGENTS.md](AGENTS.md) — Engineering constitution and invariant rules for contributors and coding agents
- [docs/FEASIBILITY.md](docs/FEASIBILITY.md) — Full technical, scientific, and hardware feasibility study
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map, 8 architectural boundaries, 3-class event queue, Regime A/B lifecycle
- [docs/MATHEMATICS.md](docs/MATHEMATICS.md) — Exact equations mapped to source variables
- [docs/EXPERIMENTS_PHASE1A.md](docs/EXPERIMENTS_PHASE1A.md) — Phase 1A experimental protocol, results, and calibration findings
- [docs/DAEMON_AND_SENSORY_PHASE2.md](docs/DAEMON_AND_SENSORY_PHASE2.md) — Phase 2 Linux `/proc` observer, `inotify` transducer, `kartol-daemon` usage, and storm test results
- [docs/PERSISTENCE_PHASE3.md](docs/PERSISTENCE_PHASE3.md) — Phase 3.1 `KRTLCHK1` binary checkpoint format, atomic crash recovery, and daemon `--resume` lifecycle
- [LICENSE](LICENSE) — MIT License
