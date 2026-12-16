# KARTOL-CC v2.4 — Phase 3 (Part 1) Atomic Persistence & Crash Recovery

This document specifies the pure-Rust binary checkpointing subsystem (`src/persistence/checkpoint.rs`) and its integration with `kartol-daemon` (`commit 318eaa3`, **13/13 tests PASS**).

---

## 1. Wire Format (`KRTLCHK1`, Little-Endian)

No external serialization crates are used. Every multi-byte integer and IEEE-754 float is encoded in little-endian order.

### 1.1 Header (`36 bytes`)
| Offset | Size | Field | Description |
|---|---|---|---|
| `0` | `8 B` | `magic` | Fixed magic bytes `b"KRTLCHK1"` (`CHECKPOINT_MAGIC`) |
| `8` | `4 B` | `version` | Format version `u32 = 1` (`CHECKPOINT_VERSION`) |
| `12` | `8 B` | `t_us` | Monotonic simulation timestamp in microseconds (`u64`) |
| `20` | `8 B` | `payload_len` | Exact payload byte length (`u64`) |
| `28` | `8 B` | `checksum` | 64-bit FNV-1a checksum computed over the raw payload bytes |

### 1.2 Payload Sections
1. **`NeuronArena`:** `NEURON_CAPACITY`, `partition_size`, 3 bitsets (`active_mask`, `mature_mask`, `pacemaker_mask`), 7 `f32` SoA arrays (`v`, `theta`, `s_trace`, `x_resource`, `sigma_est`, `pre_trace`, `post_trace`), `t_last`, `t_spike`, `region_id`, `spike_count`. On load, `rebuild_free_list_and_count()` reconstructs the free-list and `active_count` directly from `active_mask` with zero heap allocation.
2. **`SynapseSlabAllocator`:** `capacity`, `sources`, `targets`, `weights`, `eligibility`, `metaplasticity`, `delays_us`, `alive`. On load, `rebuild_free_slots_and_count()` reconstructs `free_slots` and `alive_count`.
3. **`NeuromodulatorBus`:** `dopamine`, `noradrenaline`, `acetylcholine`, `serotonin`, Hawkes parameters/accumulator (`hawkes_base`, `hawkes_alpha`, `hawkes_beta`, `hawkes_lambda`, `accum`, `last_event_us`), and Welford surprise statistics (`s_count`, `s_mean`, `s_m2`).
4. **`EpisodicBuffer`:** Logical entry count `len` followed by `len` `EpisodicTrace` records (`t_us`, `nodes[8]`, `n_nodes`, `reward`) in oldest-to-newest order.

---

## 2. Atomic Write & Crash-Recovery Guarantees

- **Write Protocol (`save_checkpoint_atomic`):**
  1. Serialize payload and compute 64-bit FNV-1a checksum.
  2. Write header + payload to `<path>.tmp`.
  3. Call `File::sync_all()` to flush data and metadata to durable storage.
  4. Atomically `std::fs::rename("<path>.tmp", "<path>")` over the target path.
  5. If power loss or crash occurs mid-write, the previous `<path>` remains intact.
- **Validation-Before-Mutation (`load_checkpoint`):**
  - Verifies `magic`, `version`, `payload_len`, and `fnv1a_64(payload) == checksum` **before** mutating any field of `arena`, `slabs`, `bus`, or `dmn`.
  - Returns typed `CheckpointError` (`Io`, `InvalidMagic`, `UnsupportedVersion`, `Truncated`, `ChecksumMismatch`, `CapacityMismatch`) without panicking.

---

## 3. Daemon Integration & Quiet-Period Consolidation

- **`--checkpoint <PATH>`** & **`--checkpoint-secs <u64>`** (default `60` s): Periodically saves checkpoints on the cold path and always writes a final atomic checkpoint on graceful shutdown (`SIGINT`/`SIGTERM` or `--duration-secs`).
- **`--resume`:** Restores core state from `--checkpoint <PATH>` on startup and continues `t_us` monotonically (warns and starts fresh if the file does not exist; exits non-zero if corrupted).
- **Quiet-Period Weight Balance:** After 2 consecutive report windows with zero new `inotify` events, `kartol-daemon` triggers `apply_multiplicative_scaling(&arena, &mut slabs, 16.0)` to prevent upward weight drift during silent periods while preserving burst `N_EXPLORE` responsiveness.

---

## 4. Verified Phase 3.1 Test Results (`tests/persistence_phase3.rs`)

| Test | Verification | Observed Result | Verdict |
|---|---|---|---|
| `test_checkpoint_roundtrip_and_corruption_guard` | Atomic save (no `.tmp` left), full state roundtrip, `< 1000 ms` load gate, 1-byte flip rejection | Load time: **`58 ms`**; exact field equality; 1-byte flip returns `CheckpointError::ChecksumMismatch` with target arena untouched | **PASS** |
| `test_daemon_checkpoint_and_resume_lifecycle` | 2 s run with `--checkpoint` + 10 file events $\rightarrow$ 2 s `--resume` run | `run1 last_t_ms = 1502` $\rightarrow$ `run2 first_t_ms = 2502`; exit `0`; healthy `firing_hz` | **PASS** |
