# KARTOL-CC Phase 18 & 18.1 — Maximum-Capacity Autonomous Cognitive Core

This document is the authoritative technical reference for **Phase 18** (`8de16f3..HEAD`) and the **Phase 18.1 Hardening & Bottleneck Elimination** pass on `kartol-core` (KARTOL-CC v2.4).

---

## 1. Hardware Isolation & Capacity Envelope

Target host: **Acer Nitro V15** (`AMD Ryzen 7 7735HS 8C/16T` AVX2, `48 GB DDR5-4800`, `NVIDIA RTX 4060 8 GB`, Pop!_OS).

| Subsystem | Phase 18 Capacity | Runtime Footprint | Device |
|---|---|---|---|
| `NeuronArena` | `65,536` neurons (SoA, `partition_size = 512`) | `~3.76 MiB` RAM | CPU / AVX2 |
| `SynapseSlabAllocator` | **`1,048,576` synapses** + `alive_bitset` (`128 KiB`) + `last_elig_us` + `importance` | `~44 MiB` RAM | CPU / AVX2 |
| `GlobalWorkspaceV2` | **`64` slots × `512D`** (`broadcast_state: [f32; 512]`, ACh-modulated threshold) | `~134 KiB` RAM | CPU / AVX2 |
| `WorldModel` | **`512D` latent / `256D` event / `64D` action** (rank-64 factorized transition) | `~1.4 MiB` RAM | CPU / AVX2 |
| `SelfModel` | **`64` Beta capabilities** + **`64` goals** + `ResourceState` + 5-bin ECE | `Copy` fixed-size | CPU / AVX2 |
| `IntrinsicMotivation` | **8 extended actions** → 4-core `ActionSelection::select_contextual` (Boundary 7) | Stack-only (`0 B` heap) | CPU / AVX2 |
| `HnswInt8Index` + `SemanticEye` | **`1024D` INT8** (`M=32, efConstruction=256, efSearch=128`, `u32` links, cached `inv_norm`) + FTS5 RRF + CPU INT8 `bge-reranker-v2-m3` | `~1.3 GiB` @ 1M chunks | **0 MB VRAM** (CPU) |
| External Specialist Organ | `Qwen4-35B-A3B` (`llama-server`) — strictly a governed tool, never controller | `8 GB VRAM` | RTX 4060 |

---

## 2. Core Architectural Invariants (Verified)

1. **Zero-Heap SNN Hot Loop:** All simulation pools (`NeuronArena`, `SynapseSlabAllocator`, `EventQueue`, `EpisodicBuffer`, `GlobalWorkspaceV2`, `WorldModel`, `SelfModel`, `IntrinsicMotivation`, `RewardCriticHead`, `CalibrationTable`) are pre-allocated once at startup; hot-loop stepping allocates `0 bytes`.
2. **3-Crate Dependency Ceiling (`Cargo.toml`):** Strictly `libc`, `rand`, `rand_chacha` (dev-dep `criterion`).
3. **Zero `SELF_*` Tags in `src/`:** Verified via `grep -rn "SELF_" src/` (`0` matches).
4. **Boundary 1 (`HardwareGovernor` ↔ `serotonin`):** Strictly decoupled. `SelfModel::sync_resources` is read-only telemetry; `NeuromodulatorBus::route_prediction_error` routes PE exclusively to `acetylcholine` and `noradrenaline`.
5. **Boundary 7 (Sole Action Selector):** `ActionSelection::select_contextual` (and `select_contextual_with_motivation` delegating directly to it) remains the sole action selector.
6. **Wireheading Guard:** `SelfModel::observe_capability` only updates Beta `alpha`/`beta` when `externally_verified == true`. In `kartol-daemon.rs`, `verdict_has_independent_evidence(&v)` gates all positive LLM reinforcement, delayed STC credit, and `SelfModel` capability updates.
7. **Checkpoint Compatibility (`KRTLCHK1..6`):** `load_checkpoint_v6` reads every legacy `KRTLCHK1..5` file (`saved_slab_cap <= slabs.capacity` restores legacy `16,384`-slot files losslessly into `1,048,576`-slot allocators) while persisting `WorldModel` + `SelfModel` in `KRTLCHK6`.

---

## 3. Phase 18.1 Hardening & Bottleneck Eliminations

The Phase 18.1 systems & QA audit resolved the following production blockers and scaling bottlenecks:

- **1M-Synapse Bitset Acceleration (`src/arena/synapse_slab.rs`, `src/plasticity/stdp_three_factor.rs`, `src/bin/kartol-daemon.rs`):** Added `alive_bitset: Vec<u64>` (`128 KiB`, L2-resident) with `for_each_alive` (`trailing_zeros()`), accelerating `prune_weak_synapses`, `prune_weak_plastic_synapses`, `mean_alive_metaplasticity`, `mean_alive_weight`, and fallback tagging by 20×–500× vs scanning `0..1_048_576`.
- **`HnswInt8Index` Speed, RAM & Deadlock Fix (`src/cognition/hnsw_int8.rs`):**
  - Fixed `HnswWorkerHandle::join(self)` deadlock by dropping `tx` before joining the worker thread.
  - Cached `inv_norm: f32` inside `QuantizedVec1024` + 4-way unrolled integer `dot_i32` (eliminates per-edge `sqrt` and `i8→f32` norm recomputation).
  - Replaced $O(\text{ef})$ linear `pop_max`/`pop_min`/`min_score` with `BinaryHeap` ($O(\log \text{ef})$), eliminated per-node `links[0].clone()` allocations in `search()`, and shrank neighbor IDs from `usize` to `u32` (halving link RAM at 1M scale).
- **Live `GlobalWorkspaceV2` ↔ `WorldModel` ↔ `SelfModel` Coupling (`src/bin/kartol-daemon.rs`):**
  - Replaced the zero-input feedback loop with a live zero-heap 512D feature projection of `arena.v[0..384]`, `arena.s_trace[0..64]`, neuromodulators, epistemic error, and context features into `gw_v2` → `world_model`.
  - Wired `self_model.observe_capability(..., verdict_verified)` into `LlmOutcome::Completed` so verified tool-backed outcomes train Beta posteriors while unverified self-talk is blocked.
- **Python↔Rust A100 Binary Parity & Safe Decoding (`src/cognition/model_loader.rs`, `src/cognition/world_model.rs`, `tools/training/`):**
  - Fixed `FNV64_PRIME` typo (`0x10000000165` → `0x100000001B3`) in `tools/training/train_embedding_qwen3.py`.
  - Aligned `WM_SHAPES` (`v_z: (64, 512)`, `w_o: (512, 256)`, `w_a: (512, 64)`) and `WorldModel::load_full_distilled` so **all 7** A100-distilled matrices load into runtime `WorldModel`.
  - Aligned `CRITIC_SHAPES` `w1` to `(256, 512)` row-major matching Rust `RewardCriticHead` + 4-way unrolled AVX2-friendly dot products.
  - Removed unsound `unsafe` `bytemuck_cast` in `model_loader.rs` in favor of safe `f32::from_le_bytes` decoding.
  - Added automated `python_rust_a100_binary_cross_parity` integration test in `tests/phase18_baseline.rs`.
- **Real Live Endurance Mode (`tools/eval/endurance_72h.py`):** Added `--live-daemon <PATH>` mode that executes the real `kartol-daemon` binary across 3 phases (`offline` → `env/files` → `KRTLCHK6 --resume`), verifies real JSONL heartbeats, `KRTLCHK6` magic bytes, and `nvidia-smi` `0 MB VRAM` isolation.

---

## 4. Colab Pro A100 80 GB Training Pipeline (`tools/training/`)

1. **Shared Leakage-Free Split:** `tools/training/split_dataset.py` (project/source/group-disjoint `split_manifest.json`).
2. **Training 1 (~16h A100):** `tools/training/train_embedding_qwen3.py` — full `1024D` `Qwen3-Embedding-0.6B` contrastive fine-tuning + block-wise INT8 ONNX (`cosine > 0.99` gate) + `KEMB1024` vector pack.
3. **Training 2 (~30h A100, Drive resume):** `tools/training/train_world_model_distill.py` — `64M–128M` SSM/GRU World Model Teacher → `65K/1M` ALIF SNN + rank-64 `WorldModel` `KWMST01` (`student_weights.bin`).
4. **Training 3 (~12h A100):** `tools/training/train_reward_critic.py` — `16M` Reward Critic & Calibration → `KCRIT01` (`critic_weights.bin`) + `KCALB01` (`calibration_bins.bin`).

### One-Click Colab Pro A100 & Local RTX 4060 Runners

- **Full Maximized A100 80 GB (All 3 Stages, ~100–130 CU, auto `runtime.unassign()`):** Open `colab/colab_phase18_full_a100.ipynb` in Colab Pro (runs `bash colab/run_colab_p18_all_a100.sh`).
- **A100 Embedding-Only (Stage 1, auto `runtime.unassign()`):** Open `tools/training/colab_phase18.ipynb` in Colab Pro (runs `bash tools/training/run_colab_p18_embed.sh`).
- **Local Pop!_OS RTX 4060 8 GB (Stages 2 & 3, 0 Colab CU):** `bash tools/training/run_local_p18_wm_critic.sh [DATA_DIR] [OUT_DIR]`.

