# KARTOL-CC v2.4 — Phase 2 Linux Sensory & Headless Daemon Guide

This document specifies the Phase 2 Linux OS sensory layer (`src/sensory/`) and the headless Regime A daemon (`src/bin/kartol-daemon.rs`), verified on Pop!_OS 22.04 (AMD Ryzen 7 7735HS) with **11/11 tests PASS** (`commit 8824d5c`).

---

## 1. Zero-Allocation `/proc` Observer (`src/sensory/proc_observer.rs`)

- **Buffer:** Pre-allocated `[u8; 4096]` inside `ProcObserver` — `sample()` performs zero `String` or `Vec` heap allocations.
- **CPU Utilization (`cpu_util` in `0.0..=1.0`):** Computed as the delta between consecutive `/proc/stat` aggregate `cpu ` readings (`(d_total - d_idle) / d_total`, where `idle = field[3] + field[4]`).
- **RAM Utilization (`ram_util` in `0.0..=1.0`):** Parsed directly from `MemTotal:` and `MemAvailable:` in `/proc/meminfo`.
- **Boundary 1 Enforcement:** `SystemMetrics::apply_to_governor(&mut governor, gpu_util)` feeds `HardwareGovernor` (`SafetyMachine`) exclusively and never touches `NeuromodulatorBus` or `serotonin`.

---

## 2. Raw `libc` `inotify` Transducer (`src/sensory/inotify_transducer.rs`)

- **Syscalls:** Uses `libc = "0.2"` directly (`inotify_init1(IN_NONBLOCK | IN_CLOEXEC)`, `inotify_add_watch`, `read`, `close` in `Drop`). No heavy async or watcher crates.
- **Watch Mask:** `IN_CREATE | IN_MODIFY | IN_DELETE | IN_MOVED_TO | IN_MOVED_FROM`.
- **Sensory Mapping:** Each `(wd, mask, name)` tuple is hashed with 64-bit FNV-1a into `sensory_neuron_range` (`REGION_SENSORY`) and enqueued as `EventClass::Telemetry` + `EventSource::External`, activating the 50 ms selective coalescing window in `EventQueue`.
- **Overflow Tracking:** Kernel `IN_Q_OVERFLOW` flags increment `PollStats.kernel_overflows`.
- **Event-Loop Integration:** `InotifyTransducer::raw_fd()` exposes the descriptor for `libc::poll`.

---

## 3. Headless Daemon (`src/bin/kartol-daemon.rs`)

### CLI Options
```bash
cargo build --release --bin kartol-daemon
./target/release/kartol-daemon \
  --watch /path/to/dir \           # repeatable; defaults to "."
  --report-ms 1000 \               # JSONL heartbeat interval (default: 1000 ms)
  --duration-secs 60 \             # optional; omit for 24/7 operation until SIGINT/SIGTERM
  --log /path/to/telemetry.jsonl \ # optional; defaults to stdout
  --checkpoint /tmp/kartol.chk \   # optional; atomic periodic + graceful-exit binary checkpoint (Phase 3.1)
  --checkpoint-secs 60 \           # periodic checkpoint interval (default: 60 s)
  --resume                         # restore core state from --checkpoint on startup if present
```

### Runtime Loop & Graceful Shutdown
- **Signal Handling:** `AtomicBool` (`SHUTDOWN`) + `libc::sigaction` for `SIGINT` and `SIGTERM` (`sa_flags = 0` so `EINTR` wakes `libc::poll` immediately).
- **Live Pre-Allocated Topology (384 neurons):** `64` Sensory (`0..64`), `256` Associative/DMN (`64..320`, first 16 pacemaker), `32` Homeostatic (`320..352`), `32` Action (`352..384`), 512 sparse initial synapses.
- **Hot Loop (Zero Heap):**
  1. `libc::poll` on `InotifyTransducer::raw_fd()` with `timeout_ms` in `1..=50` derived from `EventQueue::peek()` and `EndogenousPacemaker::next_event()`.
  2. Drain `inotify` events into `EventQueue` (`Telemetry`, 50 ms coalescing).
  3. Every `1000 ms`: `ProcObserver::sample()` $\rightarrow$ `HardwareGovernor::update()` $\rightarrow$ `metabolic_throttle` budgets pacemaker seeds and per-tick event dispatch.
  4. Dispatch due events through `EventDrivenAlif`, `DentateGate`, `NeuromodulatorBus`, `ThreeFactorStdp`, `DMN` replay, and `ActionSelection` (`N_CONSOLIDATE` invokes `apply_multiplicative_scaling`; `N_SUMMON_LLM` increments `llm_summon_requests` until Phase 4).

### JSONL Heartbeat Schema
Each line written via `BufWriter` contains (sample from calibrated 12 s live burst test, `commit 7d6a478`):
```json
{"t_ms":3002,"governor_state":"Healthy","throttle":1.00,"cpu":0.039,"ram":0.222,"firing_hz":1.61,"raw_inotify":89,"coalesced":41,"overflows":0,"action":"N_EXPLORE","llm_summon_requests":0,"active_neurons":384,"mean_weight":3.012}
```

Phase 11 Step 2A appends `"alive_synapses":<usize>` (`slabs.alive_count`) to every heartbeat line — a flat JSON integer, so the `tests/daemon_phase2.rs` number parser stays intact. It makes the live synaptic turnover observable: pacemaker-safe `prune_weak_plastic_synapses` (quiet-window sleep at $|w| < 0.08$, `N_CONSOLIDATE` at $|w| < 0.05$) retires weak unused synapses while DMN-replay-driven `apply_dmn_synaptogenesis` sprouts up to 4 new physical bridges (set semantics, no duplicate edges) between co-active associative assemblies.

---

## 4. Verified Phase 2 Integration & Storm Tests

| Test File & Name | Scenario | Observed Result | Verdict |
|---|---|---|---|
| `tests/sensory_phase2.rs` :: `test_proc_observer_live_and_governor_isolation` | Live `/proc` sampling + synthetic `Healthy -> Warning -> Braked -> Recovering` transitions | `cpu = 0.091`, `ram = 0.217`; `bus.serotonin` unchanged (`0.42`) | **PASS** |
| `tests/sensory_phase2.rs` :: `test_inotify_burst_storm_preserves_control_and_reward` | 500 file create+write burst + 20 `Control` + 20 `Reward` events | `raw = 1000` $\rightarrow$ `enqueued = 32` (`coalesced = 968`, `overflows = 0`); `Control` `20/20` & `Reward` `20/20` lossless | **PASS** |
| `tests/daemon_phase2.rs` :: `test_kartol_daemon_live_smoke_and_graceful_exit` | 2 s live run (`--report-ms 500`) with 50 file mutations | Exit `0`; 3 JSONL heartbeats; `raw_inotify = 100`; `firing_hz = 0.45–0.77 Hz` | **PASS** |
| `tests/daemon_phase2.rs` :: `test_kartol_daemon_sigterm_shutdown` | Unbounded run terminated via `libc::SIGTERM` after 500 ms | Clean exit `0` within `< 2 s` | **PASS** |
| **Live 12 s Burst Calibration** (`commit 7d6a478`) | 150-file create wave (`t=3 s`) + delete wave (`t=7 s`), `--report-ms 1000` | `firing_hz = 1.43–6.50 Hz` (`1.0..=15.0 Hz`), `raw_inotify = 450`, `coalesced = 322`, `overflows = 0`, `N_EXPLORE` on burst, `mean_weight: 2.954 -> 3.236` | **PASS** |

---

## 5. Phase 20 Visual Sensory Extension (`KOBS/1` & `VisionTransducer`)

Phase 20 Step 1A extends `src/sensory/` with `vision_protocol.rs` (`KOBS/1` fixed 32-byte header + CRC32, `<= 512 B` datagrams, zero heap) and `vision_transducer.rs` (`UnixDatagram` / `UdpSocket` non-blocking latest-frame-wins receiver). See `docs/VISUAL_CORTEX_PHASE20.md` for the full visual cortex architecture.
