# KARTOL-CC v2.4 (`kartol-core`)

![KARTOL-CC](image/kartol-cc.jpeg)

> **Experimental Research Prototype:** This repository is an active **experimental trial and research prototype** (*deneysel bir araştırma ve deneme projesidir*). Architectures, pretraining pipelines, and cognitive experiments are under continuous iteration and are **not** intended for production deployment.

**KARTOL-CC** (*Evolvable Artificial Cognitive Core*) is an event-driven, developmental Spiking Neural Network (SNN) cognitive core implemented in pure Rust (CPU/AVX2, zero heap allocation in hot simulation loops).

> **What KARTOL-CC is NOT:** It is not an LLM orchestration framework, RAG pipeline, or prompt router. External language models (`Qwen4-35B-A3B` via `llama.cpp`) are treated strictly as an external specialist organ (**Regime B**) invoked only when `ActionCore::N_SUMMON_LLM` wins basal-ganglia D1/D2 competition. When the LLM is offline (**Regime A**), the core sustains autonomous endogenous rhythm, associative replay, and continuous structural adaptation. No claim of subjective consciousness is made; the engineering target is functional autonomy and continuous developmental learning.

---

## Quick Start

```bash
# Type-check all targets
cargo check --all-targets

# Run full verification & integration test suite
cargo test -- --nocapture

# Run Criterion benchmarks (single-neuron ED-ALIF+STD & cache-partition sweep)
cargo bench --bench core_bench

# Build all 3 release binaries (kartol-daemon, kartol-gpu-worker, kartol-room)
cargo build --release --bins

# Run the headless cognitive daemon (full autonomous tools by default; add --sandbox-readonly to restrict)
./target/release/kartol-daemon \
  --watch . \
  --report-ms 1000 \
  --checkpoint /tmp/kartol.chk \
  --checkpoint-secs 60 \
  --resume \
  --room \
  --llm-endpoint 127.0.0.1:8080 \
  --llm-model qwen4-35b \
  --llm-api-key "$OPENAI_API_KEY" \
  --policy ~/.config/kartol/policy.conf   # optional; omitted = open autonomous discovery (example: docs/policy.conf.example)

# In another terminal, join the shared room (SOCIAL_CHANNEL = 63)
# Interactive REPL: /status (tail of insights.jsonl), /quit
# Auto-reconnects to the daemon socket every 1 s if it restarts (--reconnect-retries N)
# Labels: [kartol] Kartol's utterances (LLM speech), [system] peer join/leave + filter notices, [user] your echo
# Degenerate LLM output (pseudo-token runs like ⟨5⟩⟨6⟩...) is filtered before broadcast
# Silent endogenous observations (empty utterance) are logged to insights.jsonl as "from":"insight" — never broadcast
./target/release/kartol-room
```

> **Phase 7C — Deterministic offline proof suite (`tests/plasticity_phase7.rs`):** All three Phase 7
> neuro-plasticity mechanisms are verified without `llama-server` or GPU VRAM: AGMP astrocyte-gate
> catastrophic-forgetting protection (A/B retention under conflicting refutation updates), live silent-synapse
> neurogenesis/pruning lifecycle (spawn → eligibility → mature/despawn on a 384-neuron arena), and BTSP
> multi-second one-shot binding (a plateau binds a 2.5 s-old trace while locks suppress it). Run with
> `cargo test --test plasticity_phase7`.

> **LLM Auth & Model Defaults (Task 09):** When `--llm-model` is omitted, `qwen4-35b-a3b` is used by default.
> When `--llm-api-key` is omitted, the key is resolved from `KARTOL_LLM_API_KEY` → `OPENAI_API_KEY`;
> if neither is set, requests are sent without an auth header (compatible with local `llama-server` / Ollama).
> The key is sent only in the `Authorization: Bearer` header and is never leaked to logs, JSONL output, or error messages.
> Details: [docs/LIVE_OPERATION_PHASE5.md](docs/LIVE_OPERATION_PHASE5.md).

> **Sticky VRAM Exemption (`ea19b82`):** When `--llm-endpoint` is provided, Regime B's ~7.5 GB VRAM
> exemption remains active for the full session so a shared `llama-server` instance does not lock the core
> into `Braked`. The `can_enter_regime_b` gate also skips the free-VRAM check while `regime_b_active` is
> true; thermal braking (`>= 92 C`) and CPU/RAM protections remain strictly enforced.
> Verification: `tests/governor_sticky.rs` + `src/governor/mod.rs` unit tests.

> **Autonomous Discovery & `policy.conf` (Task 12):** All tools and roots are open by default
> (`daily_budget = 0` = unlimited locally; `max_tool_steps = 12`, `http_timeout = 60 s`,
> `wall_timeout = 180 s`), allowing endogenous curiosity-driven discovery even on an empty `--watch` directory.
> Endogenous curiosity summons obey `--curiosity-cooldown-secs <N>` (default: 45; `0` = disabled);
> human messages (`summon_evidence = 2.8`) bypass this cooldown and are always handled immediately.
> Optional path/command restrictions can be configured via `~/.config/kartol/policy.conf` or `--policy <PATH>`
> (template: [docs/policy.conf.example](docs/policy.conf.example)).
> Verification: `tests/policy_discovery_phase5.rs`.

---

## Architecture & Regime A / B Dataflow

```mermaid
flowchart LR
    EXT["External Sensory & OS<br/>inotify | /proc | NVML | kartol-room (Ch 63)"] --> EQ["EventQueue (4-ary Min-Heap)<br/>Control & Reward: lossless<br/>Telemetry: 50 ms coalescing"]
    PM["EndogenousPacemaker<br/>SO 1.5 Hz + Spindle 12 Hz<br/>(Discrete Internal Spikes)"] --> EQ

    EQ --> ARENA["NeuronArena (SoA, 65,536)<br/>EventDrivenAlif + STD"]
    ARENA <--> SLAB["SynapseSlabAllocator<br/>32-slot slabs, u32 targets"]
    ARENA --> GATE["DentateGate<br/>Feed-forward seizure barrier"]
    ARENA --> STDP["ThreeFactorStdp<br/>Soft-Bound + Metaplasticity + Neurogenesis"]
    ARENA --> DMN["DMN EpisodicBuffer (4096)<br/>Associative Replay"]
    DMN --> ARENA

    MOD["NeuromodulatorBus<br/>DA / NA / ACh / 5-HT<br/>O(1) Hawkes + Welford Surprise"] --> STDP
    MOD --> BG["ActionSelection (Contextual D1/D2)<br/>N_OBSERVE | N_EXPLORE<br/>N_CONSOLIDATE | N_SUMMON_LLM"]

    COG["Inside-Out Cognition (Phase 4)<br/>ContingencyTracker (Self/Obj/Social)<br/>SensoryLexicon | FeatureChunker | RuleTable | STC"] <--> BG
    COG <--> ARENA

    CHK["Atomic Persistence (KRTLCHK1..6)<br/>Core + Cognitive + Self-Model + Continuity + Integrity + Phase 18 Subject<br/>FNV-1a + .tmp + sync_all + rename"] <--> ARENA
    CHK <--> COG

    GOV["HardwareGovernor (SafetyMachine)<br/>CPU / RAM / GPU -> metabolic_throttle<br/>(Independent of 5-HT, highest priority)"] -.-> ARENA
    GOV -.-> RM

    subgraph REGIME_A["Regime A — Autonomous Core (LLM Offline)"]
        ARENA
        DMN
        GPUW["kartol-gpu-worker<br/>Isolated child process"]
    end

    RM["RegimeManager<br/>Zero-zombie SIGTERM + wait<br/>0 MiB VRAM delta handover"] --> GPUW

    subgraph REGIME_B["Regime B — Specialist Organ (On Demand)"]
        LLM["LlmOrgan (2-Stage HTTP)<br/>Qwen4-35B-A3B via llama.cpp"]
        TOOLS["HostToolBroker (Autonomous)<br/>read | write_file | append_file | run_command"]
        LLM <--> TOOLS
    end

    BG -- "N_SUMMON_LLM wins" --> RM
    RM -- "Worker exits -> 8 GB VRAM free" --> LLM
    TOOLS -- "ActionKind::SelfWrite<br/>(Corollary Discharge)" --> COG
    LLM -- "External Evidence & Room Reply" --> EQ
```

---

## Verified Experimental & Hardware Results

### Scientific Verification Suite (`tests/experiments.rs`)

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

### Criterion Benchmarks (`benches/core_bench.rs`)

Measured on AMD Ryzen 7 7735HS (Zen 3+, AVX2, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `target-cpu = native`):

| Benchmark | Parameter | Median Time | 95% CI |
|---|---|---|---|
| `ed_alif_std_single_neuron` | 1 neuron (`on_event`) | **36.15 ns** | `[36.054 ns, 36.249 ns]` |
| `cache_aware_partition_10k_events` | `partition_size = 256` | `900.13 µs` | `[896.04 µs, 907.20 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 512` *(default)* | **`885.97 µs`** | `[883.73 µs, 887.99 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 1024` | `906.96 µs` | `[897.59 µs, 925.12 µs]` |
| `cache_aware_partition_10k_events` | `partition_size = 2048` | `899.23 µs` | `[895.97 µs, 902.58 µs]` |

### Live Hardware & Systems Verification

- **RTX 4060 8 GB VRAM Handoff (`tests/regime_phase3.rs`):** 50 consecutive Regime A (`--probe-cuda`, 32 MiB VRAM) $\leftrightarrow$ B transitions measured `7805 MiB -> 7805 MiB` (**`0 MiB` delta**, `0` zombie processes).
- **Linux `inotify` Burst Storm (`tests/sensory_phase2.rs`):** `1000` raw file events coalesced to `32` (`968` coalesced, `0` kernel overflows) while preserving `20/20` `Control` and `20/20` `Reward` events losslessly.
- **Autonomous Organ & Room E2E (`tests/organ_room_phase4.rs`):** Default `ToolPolicy::Autonomous` (`write_file`, `append_file`, `run_command`) wired to `ContingencyTracker::record_action(ActionKind::SelfWrite, now_us)` corollary discharge, optional `--sandbox-readonly` lock, `0600` Unix socket `kartol-room`, and `< 1 ms` SNN offline autonomy.

---

## Target Hardware Envelope

- **CPU:** AMD Ryzen 7 7735HS (Zen 3+, 8C/16T, **AVX2 only — no AVX-512**, 512 KiB L2/core, 32 MiB L3)
- **RAM:** 48 GB DDR5-4800
- **GPU:** NVIDIA RTX 4060 Laptop (8 GB VRAM, 75 W) — isolated child-process worker (`kartol-gpu-worker`) in Regime A; full 8 GB VRAM handed off to `llama-server` (`Qwen4-35B-A3B` MoE offload) in Regime B
- **OS:** Pop!_OS 22.04 LTS

---

## Roadmap & Current Status

- **Phase 1A (`f38a077` — Implemented):** Pure-Rust CPU/AVX2 zero-heap neural engine, 10 core modules, `Exp A–F`, Criterion benchmarks.
- **Phase 1B (`28aa61b` — Implemented):** Soft-bounded STDP (`w_max = 20.0`), zero-heap `apply_multiplicative_scaling`, 10-minute stability (`Exp G`).
- **Phase 2 (`8824d5c` — Implemented):** Zero-alloc `/proc` observer, raw `libc` `inotify` transducer (50 ms coalescing), headless `kartol-daemon` with JSONL heartbeats and `SIGINT`/`SIGTERM` shutdown.
- **Phase 3 (`318eaa3`, `d5f8ce0` — Implemented):** Atomic `KRTLCHK1` binary checkpointing (`58 ms` load, FNV-1a checksum), dynamic `dlopen` NVML observer, isolated `kartol-gpu-worker`, and `RegimeManager` (`0 MiB` VRAM delta across 50 handovers).
- **Phase 4 (`c2e005d` — Implemented):** Inside-Out `ContingencyTracker` + `SensoryLexicon`, contextual D1/D2 reinforcement, BECCA `FeatureChunker`, CLARION `RuleTable`, STC `SynapticTagRing` (`Exp H`), regime-aware `HardwareGovernor`, autonomous `HostToolBroker` (`ToolPolicy::Autonomous` default + optional `--sandbox-readonly`) with `SelfWrite` corollary discharge, 2-stage non-blocking `LlmOrgan`, and `0600` Unix socket `kartol-room`.
- **Phase 5 (Implemented — Cognitive Continuity & Live `Qwen4-35B-A3B` Operation):**
  - *Part 1 (Implemented):* `KRTLCHK2` pure-Rust binary persistence extending atomic checkpoints and `kartol-daemon --resume` to preserve all Phase 4 cognitive structures (`ContingencyTracker`, `SensoryLexicon`, `FeatureChunker`, `RuleTable`, `SynapticTagRing`, contextual D1/D2) with `KRTLCHK1` backward compatibility.
  - *Part 2 (Implemented):* Live `llama-server` (`Qwen4-35B-A3B`) parser resilience (`sanitize_llm_json_payload`: `<think>`/fence/prose stripping, HTTP error/timeout handling — `3998f52`), Regime B exponential `LlmBackoff` + `Braked` guard (`64bf0ec`), resilient interactive `kartol-room` session (`/status`, `/quit`, auto-reconnect with line resend — `00438ab`), 10 s endurance soak test with `KRTLCHK2` resume continuity (`tests/soak_phase5.rs`), sticky Regime-B VRAM exemption for shared `--llm-endpoint` (`ea19b82`, `tests/governor_sticky.rs`), and autonomous discovery limits + pure-Rust `policy.conf` guardrails (`--policy` / `~/.config/kartol/policy.conf`, `tests/policy_discovery_phase5.rs`). Hardening: endogenous curiosity refractory cooldown (`--curiosity-cooldown-secs`, default 45 s; human messages bypass it) and Regime-B shared-VRAM admission exemption (`can_enter_regime_b` skips the free-VRAM check while `regime_b_active`; unit tests in `src/governor/mod.rs` and `src/bin/kartol-daemon.rs`). Phase 5 historical snapshot: **45/46 tests passing** (1 env-dependent failure: `regime_phase3` `GovernorBraked` on a GPU with shared VRAM loaded). Live operation guide: [docs/LIVE_OPERATION_PHASE5.md](docs/LIVE_OPERATION_PHASE5.md).
- **Phase 6 (Implemented):** *Part 1* crash-isolated passive X11 desktop sensory transducer (`src/sensory/desktop_sensory.rs`, `--no-desktop-sensory`) + `PeerEntered` social spike on `SOCIAL_CHANNEL = 63`. *Part 2* zero-heap 2048-bit n-gram FlyHash SDR (`src/cognition/population_encoder.rs`: `Sdr2048`, `PopulationEncoder`, WTA 64 active bits, Top-8 block projection) wired into the daemon — window-focus labels drive Top-8 sensory neurons (`0..62`, drive 0.65) and room utterances drive Top-4 content neurons (drive 0.55) so lexically similar inputs share SNN populations; `FeatureChunker` now evicts the weakest unpromoted chunk at saturation instead of dropping new pairs (`KRTLCHK2` codec unchanged). *Part 3A* zero-heap epistemic prediction engine (`src/cognition/epistemic_prediction.rs`: `EpistemicPredictionEngine`, `EpistemicSignal`) — learned transition expectations with event-window expiry (omission), mismatch detection against the CLARION `RuleTable`, and per-feature uncertainty produce bounded curiosity signals (`prediction_error`, `omission`, `uncertainty`, `drive ≤ 2.2`) ready to feed the Basal Ganglia D1/D2 competition; no action selection in-module. Guide: [docs/DESKTOP_SENSORY_PHASE6.md](docs/DESKTOP_SENSORY_PHASE6.md).
- **Phase 8 (Implemented — Cognitive Architecture, Complete):** Decoupled 4-channel neuromodulator decay (DA 1.5 s / NE 3 s / ACh 5 s / 5-HT 20 s), live NE surprise & 5-HT calm-stability drivers, serotonin-gated exploration noise, zero-heap 4-slot WTA global workspace with daemon telemetry, sleep-replay consolidation into the CLARION `RuleTable` with G0–G3 ablation gate, zero-heap `MetacognitiveMonitor` (5-bin `CALIBRATION_STATE` ECE + Brier EMA + `ACTION_OUTCOME_ERROR`) wired observationally into the daemon with cold-path calibration telemetry, and the L3/L4 headless 1000-step proof. Guide: [docs/COGNITIVE_ARCHITECTURE_PHASE8.md](docs/COGNITIVE_ARCHITECTURE_PHASE8.md).
- **Phase 9 (Implemented — Pretraining & Knowledge Pipeline, Hardened for Local RTX 4060 & Kaggle 2×T4):** Offline-first deterministic knowledge pipeline with hardware-aware `--profile auto|local-gpu|kaggle-2xt4|cpu` (`cloud_pilot_runner.py`), SQLite WAL + multi-threaded CPU preprocessing (`--workers`), adaptive `--shuffle-buffer`, FP16 + length-sorted `--device cuda:all` multi-GPU embedding (`build_knowledge.py`), VRAM-staged / `DataParallel` URCHIN training (`train_urchin.py`), and multi-threaded `kartol-train --threads` (`std::thread::scope`) with zero external crates. Guide: [docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md](docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md).
- **Phase 10 — Organismic Continuity & Embodied Loop (Implemented):** unified hybrid sensory projection, lossless 256-byte UTF-8 URCHIN byte-parity tokenizer, selective learning-progress dopamine gating, causal DMN episodic traces + `ActiveSynapseRing`→`SynapticTagRing` credit, embodied zero-LLM `N_EXPLORE` (`pick_exploration_target` probes the highest-uncertainty associative target and tags recent active synapses), and the organ-to-SNN experiential feedback loop: completed LLM turns re-encode their `evidence_summary` through `PopulationEncoder` back into the SNN as `EventSource::Internal` Top-4 spikes (neurons `0..62`), with endogenous verdicts closing their own delayed STC credit loop — so Kartol's own discoveries train its own synapses without ever being misattributed as external events.
- **Phase 11 (Implemented — Structural Synapse Graph & Self-Wiring, Complete):** zero-heap intrusive outgoing/incoming synapse adjacency lists (`first_out`/`next_out`, `first_in`/`next_in`) with `DEFAULT_SYNAPSE_CAPACITY = 16_384` and `O(degree)` wiring, true temporal causal `pre_trace`/`post_trace` STDP (causal LTP / anti-causal LTD), and live synaptogenesis & pruning (pacemaker-safe weak-synapse pruning + DMN-replay-driven sprouting into real physical bridges).
- **Phase 12 (Implemented — Cortical Microcircuit, Complete):** deterministic 80/20 Dale's Law inhibitory interneurons for lateral E/I competition and a bounded NMDA-like slow `s_trace` working-memory conductance (`tau_nmda_ms = 180.0`) enabling reverberating cell assemblies — with zero change to the checkpoint binary format.
- **Phase 13 (Implemented — Spinal Cord, Complete):** `REGION_ACTION 352..384` spiking motor ensembles cast bounded population votes into the Basal Ganglia evidence vector, and `REGION_HOMEOSTATIC 320..352` firing deviation becomes an interoceptive tension signal nudging `N_CONSOLIDATE` / `N_EXPLORE`.
- **Phase 14 (Implemented — Active Inference & Metacognitive Precision, Complete):** zero-heap heuristic 2-step Expected Free Energy rollout (`src/cognition/active_inference.rs`) feeding a bounded signed policy prior into the Basal Ganglia, active metacognitive precision weighting (miscalibration boosts ACh/NE gain, calibration rewards serotonin calm), and the `KRTLCHK3` checkpoint format persisting the full self-model (cognition + metacognition + astrocyte gates + epistemic engine) with bidirectional v2/v3 compatibility.
- **Phase 15 (Implemented — Core Hardening, Signed EFE & `KRTLCHK4` Continuity, Complete):** `unlink_slot` `SYNAPSE_NONE` guard, STDP double-negative anti-causal LTD fix + `w_max` clamp, `AstrocyteGate` scaled to `NEURON_CAPACITY = 65_536` (256 KiB pre-allocated, zero-heap hot loop), `DentateGate` signed GABAergic inhibition preservation, excitatory spinal-cord bridges, signed EFE priors preserved in Basal Ganglia competition + confidence/branching-aware `H_2step`, and `KRTLCHK4` full continuity (`young_neurons` neurogenesis queue, curiosity bootstrap/cooldown, optional URCHIN runtime state) across `kartol-daemon` and `kartol-train`.
- **Phase 16 Step 1A–1B (Implemented — Reliability, Numerical Stability & `KRTLCHK5` Integrity):** GPU thermal brake hysteresis in `HardwareGovernor::update`, `O(1)` integer-division `EndogenousPacemaker::advance`, adaptive Welford surprise cap (`WELFORD_COUNT_CAP = 1024.0`), hardened `EventQueue` (bounds check, accept-before-timestamp coalescing, 90% Telemetry / 10% Control-Reward headroom, observable `dropped_control_reward` / `dropped_telemetry` counters), `FeatureChunker` per-slot `generation` counters + verified-rule eviction protection + `RuleTable`/`EpisodicBuffer` invalidation, `RuleTable` `replay_support`/`provenance` persistence, URCHIN `model_fingerprint()` (`fnv1a_64`), and unified atomic `KRTLCHK5` (fixed 666-byte extension block, v1–v5 backward compatible, error-atomic load; `141/141` `--lib --bins` + persistence/soak/daemon suites green).
- **Phase 16 Step 2B (Implemented — Train–Live Parity, Autobiographical Memory & Social Quiet Window):** Atomic cold-path autobiographical memory sidecar for `LlmOrgan` (`<checkpoint_path>.memory`, line-based UTF-8 with `.tmp` + `sync_all` + `rename`; loaded on `--resume`, saved on checkpoint/shutdown only — missing/corrupt files warn and continue with empty history), the active-chat social quiet window (`--social-quiet-secs`, default `120`; pure predicate `social_quiet_allows_endogenous` suppresses endogenous curiosity LLM summons during an active human conversation while human messages always bypass), and `tests/phase16_train_live_parity.rs` proving bit-identical parity between the train batch feed and the live event-queue feed through the shared sensory pipeline (lexical channel only; `151/151` `--lib --bins` + `46/46` integration tests across 17 suites green).
- **Phase 17 (Implemented — IPC Overflow Observability, URCHIN Efference Copy, 0-VRAM Hybrid & Dynamic Knowledge, `pro-curriculum`, `URCN2` 256-Neuron & `KCC-GATE-1`):**
  - *Step 1A–1B:* Observable `RoomServer` line-buffer overflow (`MAX_LINE_BYTES = 8192`, `dropped_oversize_lines`, tail-discard state machine, peer + `insights.jsonl` + `stderr` warning); URCHIN efference copy (`feed_urchin_efference_copy` advances membrane context on self-utterance/summary without external surprise) and bounded external URCHIN `prediction_error` → `last_epistemic_err` / `bus.noradrenaline` coupling (Boundary 1 intact).
  - *Step 2A–2B:* 0 MB VRAM CPU-only hybrid RRF search (`--device cpu` + `CUDA_VISIBLE_DEVICES=""`, graceful FTS5 fallback) wired into `HostToolBroker::search_knowledge`; writable `dynamic_knowledge.db` (`tools/knowledge/dynamic_knowledge.py`: SQLite FTS5 with `source`, `created_at`, `ttl_secs`, `confidence`, `superseded_by`), unified `[ÇEKİRDEK]` + `[DİNAMİK · YYYY-MM-DD · TTL=... · güven=...]` output capped at `--limit`, Autonomous-only `record_dynamic_knowledge` tool, and non-blocking rate-limited `N_CONSOLIDATE` TTL pruning in `kartol-daemon`.
  - *Step 3A–3B:* License-clean 65M–100M token `pro-curriculum` builder (`build_knowledge.py --profile pro-curriculum` + `cloud_pilot_runner.py --mode pro-curriculum`, 6 verified HF datasets + `src/`/`docs/` self-repo ingest, 64-bit SimHash near-dedup, real token counting); zero-heap 256-neuron `URCN2` (`SequencePredictionOrgan`, 205E/51I Dale's Law, `< 0.5 ms/token` release CPU budget, `load_urcn_auto`, `KRTLCHK5` tag `1`/`2` runtime persistence, `--event-stream` training mode, Python↔Rust parity in `tests/phase9_urchin_equiv.rs`).
  - *Step 4A:* Pure-stdlib `tools/eval/` suite — dated probabilistic `forecast_ledger.py` (Brier + 5-bin ECE matching `MetacognitiveMonitor`) and automated 5-metric `kcc_gate_1.py` (`KCC-GATE-1`: tool-call %, trap resistance %, error recovery %, Brier/ECE, and `llama-server` p50/p95/p99 latency with offline `--mock-server` CI mode). Verified: `161/161` `--lib --bins`, `26/26` `test_knowledge.py`, `4/4` `test_eval.py`.
- **Phase 18 (Pre-Plasticity Baseline Lock & Cognitive Foundations — COMPLETE, all 20 subtasks 1A–6C):** Baseline behavior locks (`tests/phase18_baseline.rs`: struct sizes, zero-heap spawn, SNN tick p50/p95/p99, `KRTLCHK5` roundtrip, neuromodulator decay + Boundary 1 audit, DMN replay locks, eligibility + 3-factor audit), zero-heap `GlobalWorkspaceV2` (64 slots, 512D, ACh-modulated ignition), zero-heap `WorldModel` (512D latent / 256D event / 64D action, rank-64 factorized transition, `KRTLWM01` codec — 99.6% periodic-sequence MSE improvement), and the live `SelfModel` (64 Beta capability slots with wireheading-locked `observe_capability`, `KRTLSM01` codec). *Step 2D (Intrinsic Motivation & Qwen Wireheading Guard):* zero-heap 8-action `IntrinsicMotivation` utility catalog (`V(a)=V_goal+β·I−λ·R−μ·C` + temperature softmax) projected as continuous priors into the Basal Ganglia evidence (`select_contextual_with_motivation`, Boundary 7 intact — prior only, never a central if/else action tree), braked-governor risk/cost penalties (0.95/0.90) on `RunCommand`/`InvokeQwen`, and the daemon-side `verdict_has_independent_evidence` guard ensuring unverified LLM text (`tool_calls_made == 0` or empty `evidence_summary`) never earns positive reward (`173/173` `--lib --bins` serial). *Steps 3A–6C (Plasticity, Knowledge, Training & Graduation):* 1M-synapse slab with lazy O(1) eligibility decay (p99 = 5 µs), unified clipped R-STDP + discrete PE + 30 s+ `event_id` delayed credit, permanent 6/6 knowledge sources + full 1024D `Qwen3-Embedding-0.6B` INT8 (`cosine > 0.99`, 0 MB VRAM) + pure-Rust 1024D INT8 HNSW (`Recall@10 = 1.0000`, `p95 = 5.95 ms`) + 3-layer memory, leak-free dataset splits + three A100 training scripts (`KEMB1024`/`KWMST01`/`KCRIT01`+`KCALB01`, calibrated ECE `0.0152`, Brier improvement `21.2%`), Rust weight loaders + `KRTLCHK6` full cognitive loop, mandatory 6-component ablation suite (`tests/phase18_ablation.rs` `7/7` debug+release), and the graduation tooling: 12-metric `tools/eval/kcc_gate_2.py` (`KCC-GATE-2` — PASS on measured values: broadcast 100%, WM MSE improvement 92.9%, ECE 0.007, Recall@10 1.000, nDCG@10 0.94, learning gain +24.47, forgetting 0.72%, tick p99 4.1 ms, 0 MB VRAM) and `tools/eval/endurance_72h.py` (3×24h unattended phases with `KRTLCHK6` continuity, delayed-reward windows and the wireheading guard: 20 unverified claims → confidence delta 0.0, reward 0.0; `test_eval.py` `7/7`).

---

## Documentation

- [AGENTS.md](AGENTS.md) — Engineering constitution and 8 invariant rules for contributors and coding agents
- [docs/FEASIBILITY.md](docs/FEASIBILITY.md) — Full technical, scientific, and hardware feasibility study
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module map, 8 architectural boundaries, 3-class event queue, Regime A/B lifecycle
- [docs/MATHEMATICS.md](docs/MATHEMATICS.md) — Exact equations mapped to source variables
- [docs/EXPERIMENTS_PHASE1A.md](docs/EXPERIMENTS_PHASE1A.md) — Phase 1A experimental protocol, results, and calibration findings
- [docs/DAEMON_AND_SENSORY_PHASE2.md](docs/DAEMON_AND_SENSORY_PHASE2.md) — Phase 2 Linux `/proc` observer, `inotify` transducer, `kartol-daemon` usage, and storm test results
- [docs/PERSISTENCE_PHASE3.md](docs/PERSISTENCE_PHASE3.md) — Atomic `KRTLCHK1`..`KRTLCHK5` binary checkpoint formats, crash recovery, and daemon `--resume` lifecycle
- [docs/LIVE_OPERATION_PHASE5.md](docs/LIVE_OPERATION_PHASE5.md) — Live `Qwen4-35B-A3B` + `kartol-daemon` + `kartol-room` runbook (RTX 4060 flags, troubleshooting)
- [docs/NEUROPLASTICITY_PHASE7.md](docs/NEUROPLASTICITY_PHASE7.md) — Phase 7 neuro-plasticity: AGMP 4th-factor astrocyte gating, live silent-synapse neurogenesis, BTSP behavioral-timescale plasticity, and the deterministic offline A/B proof suite
- [docs/COGNITIVE_ARCHITECTURE_PHASE8.md](docs/COGNITIVE_ARCHITECTURE_PHASE8.md) — Phase 8 cognitive architecture: decoupled 4-channel modulator decay (DA 1.5 s / NE 3 s / ACh 5 s / 5-HT 20 s), live noradrenaline surprise & serotonin calm-stability drivers, serotonin-gated exploration noise, and the L3/L4 headless 1000-step proof
- [docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md](docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md) — Phase 9 & Phase 17 pretraining & knowledge pipeline: FTS5 knowledge builder (`--hf-pilot` & 65M–100M `--profile pro-curriculum`), 0-VRAM hybrid & writable `dynamic_knowledge.db` unified search, URCHIN sequence prediction (`URCN1` 128-neuron & `URCN2` 256-neuron, `--event-stream`), Kaggle/Colab cloud runner, and `tools/eval/` (`KCC-GATE-1`)
- [docs/PHASE18_COGNITIVE_CORE.md](docs/PHASE18_COGNITIVE_CORE.md) — Phase 18 & 18.1 maximum-capacity autonomous cognitive core (`1,048,576` bitset-accelerated synapses, `64×512D GlobalWorkspaceV2`, `512D WorldModel`, `64×64 SelfModel`, `1024D INT8 HNSW M=32` + CPU INT8 Reranker, A100 binary cross-parity, `KCC-GATE-2`, and live `endurance_72h.py`)
- [LICENSE](LICENSE) — MIT License


---

## Phase 20: `Kartol Visual Cortex v1` & Robotic Embodiment

Kartol now includes a hardware-independent biological visual perception and embodiment architecture (`docs/VISUAL_CORTEX_PHASE20.md`) while keeping `kartol-core` strictly pure Rust (`3` runtime crates, zero-heap hot loop, `0 MB` additional VRAM):
- **Core:** `KOBS/1` binary protocol (`--vision-sock`, privacy-locked OFF by default), `REGION_VISUAL` (`384..512`), `VisualLatentPredictor` (JEPA/iSTDP), `384D INT8` multi-prototype `VisualMemoryHnsw`, and `KVIS0001` atomic sidecar checkpoint (`KRTLCHK1..6` preserved).
- **External `kartol-vision/` Workspace:** Pure-Rust Linux V4L2 (`YUYV`/`NV12`), Dorsal Time-Surface & V2 Proto-Objects, 4-stage 3D VIO parallax separation, selective Foveal encoder (`DINOv2 ViT-S/14` Linear-INT8 / `RepViT-M1.0`), Apache-2.0/MIT Expert Gateway + `Swap: 0B` `MemoryGuard`, Android SD845 adapter, and ESP32-S3 450 ms watchdog spinal cord.
- **Acceptance Gate:** `python3 tools/eval/kcc_gate_3_vision.py --mock` (`12/12 PASS`).

### Phase 22 Step 1 — Structured Inner Thought & Causal Broadcast Guard *(Implemented)*
- **Module:** `src/cognition/inner_thought.rs` + `RoomServer::broadcast_utterance_verified` (`src/ipc/room_socket.rs`) wired into `src/bin/kartol-daemon.rs` cold-path outreach gate without altering `ActionCore`, `BasalGanglia`, `GlobalWorkspaceV2`, `SocialAppraisalEngine`, or `KRTLCHK6`.
- **Hot-path (zero-heap, ~9.8 KiB, `~138 ns/op`):** `ThoughtReservoir<64>` separating `topic_hash`, `thought_id`/`claim_hash`, `evidence_hash`, and meaningful `revision_id`, plus `ActiveBroadcastRing<32>` and live-wired `EventIdempotencyRing<64>` with five distinct causal IDs (`EventId` ≠ `ThoughtId` ≠ `SummonId` ≠ `GenerationId` ≠ `BroadcastId`).
- **Cold-path (indexed & bounded, `~8.55 µs/op` at `N=2048`):** Pure-Rust 384D signed feature-hash `ClaimFingerprint` (Turkish 5-char stems, NOT a neural sentence embedding) + topic/claim-indexed `ExpressedClaimArchive` persisted atomically via versioned `KIT1` sidecar (`flock` + FNV-1a checksums + `sync_all` + `rename` + parent dir `fsync`). Archiving occurs only after verified delivery.

### Phase 22 Steps 2 & 3 — Autonomous Social Participation & Structured Thought Bridge *(Implemented)*
- **Step 2 (`src/cognition/social_participation.rs`):** Zero-heap (`40 B`, `~59 ns/op`) 7-action `SocialParticipationLayer` (`OBSERVE`, `THINK`, `WAIT`, `BACKCHANNEL`, `CONTRIBUTE`, `QUESTION`, `INTERRUPT`) with first-class silence, live `WAIT`/`OBSERVE` outreach gating, `KSP1`-persisted adaptive `θ_speak` (`BenignOmission` never penalized, reply-correlated feedback attribution), and Boundary-7 continuous prior projection into `ActionSelection`.
- **Step 3 (`src/bridge/llm_organ.rs`, `src/ipc/room_socket.rs`, `src/bin/kartol-daemon.rs`):** Live `ThoughtReservoir` → `LlmOrgan` `INNER_THOUGHT_STATE:` sync (`Covert → Candidate → Expressed → Revised → Contradicted`), `flock`-synchronized (save & load) FNV-1a/parent-`fsync` hardened `kartol.chk.memory` sidecar, and backward-compatible `thought_id`/`broadcast_id` JSON fields on `RoomServer` broadcasts (`200/200` release lib + `47/47` release daemon tests PASS).
