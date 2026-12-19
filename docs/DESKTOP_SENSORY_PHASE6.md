# KARTOL-CC v2.4 — Phase 6 Desktop Sensory, Social Spike & Population Coding

Phase 6 adds passive, privacy-preserving desktop perception and room presence as real SNN sensory input. All decisions still come from basal-ganglia D1/D2 competition; there are no scripted greetings or `if/else` action rules.

---

## Faz 1 — Crash-Isolated X11 Desktop Transducer (`src/sensory/desktop_sensory.rs`, `33d181e`)

| Item | Detail |
|---|---|
| Loading | `libc::dlopen("libX11.so.6")` (`XOpenDisplay`, `XDefaultRootWindow`, `XInternAtom`, `XGetWindowProperty`, `XFree`, `XCloseDisplay`) + optional `libXss.so.1` (`XScreenSaverQueryInfo`). No new crates. |
| Graceful fallback | `DesktopSensoryHandle::spawn()` returns `None` if `DISPLAY` is unset/empty, libraries are missing, or the display cannot be opened (headless). It never panics. |
| Isolation | A background thread named `kartol-desktop-sensory` runs `std::panic::catch_unwind` inside a reconnect loop (1 s backoff) and polls every 150 ms. |
| Signals | `_NET_ACTIVE_WINDOW` → `WM_CLASS` (class) + `_NET_WM_NAME` → label `"app:title"`; idle threshold `60_000 ms` → `"idle"` / `"active"`. |
| Event | `DesktopEvent` (`Copy`, stack-only): `kind`, FNV-1a `hash`, `is_idle`, `label: [u8; 48]` (UTF-8 truncated on char boundary), `label_len`. |
| Coalescing | `EventCoalescer` drops unchanged focus hashes and unchanged idle states, and suppresses focus flicker inside a 150 ms window. |
| Transport | `mpsc::sync_channel::<DesktopEvent>(64)` + `try_send` (drops when full); daemon reads with `try_recv()` without blocking or allocating. |

> [!IMPORTANT]
> Privacy: the transducer never captures keystrokes, pointer coordinates, or screen pixels. It only reads the active window's class/title and the idle time.

### Daemon wiring (`src/bin/kartol-daemon.rs`)
- Enabled by default when `DISPLAY` is set; disable it with `--no-desktop-sensory`.
- Hot loop drains up to **8** events per tick:
  - `WindowFocus` → sensory neuron `48 + hash % 14` (`48..62`); `IdleChanged` → neuron `62`.
  - `lexicon.bind(neuron, label)`, `contingency.observe_sensory(neuron, now_us, hash)`, `Telemetry`/`External` event with drive `1.0`, `burst_evidence += 0.12` (cap `1.8`).
- Every drained `DesktopEvent` increments the stack counter `desktop_events_acc`, reported as `"desktop_events":<u64>` in the JSONL heartbeat line.

### `PeerEntered` social spike
- On `RoomInbound::PeerEntered` the daemon keeps `observe_sensory(SOCIAL_CHANNEL = 63)` and `broadcast_system`. It also pushes an `External` spike on neuron 63 (drive `1.2`), adds `0.35` to `burst_evidence` and sets `peer_just_entered`.
- The `LlmRequest.telemetry_summary` gets `,peer_present=<bool>,room_event=<peer_entered|none>` appended (the flag resets after each submit). The `LlmRequest` struct is unchanged.
- `LlmOrgan` system prompt: when `room_event=peer_entered` is present without `HUMAN_IN_ROOM`, Kartol may greet the human or stay quiet. It decides on its own.

### Tests (`src/sensory/desktop_sensory.rs`)
`coalescer_suppresses_duplicates`, `from_label_truncates_turkish_utf8`, `spawn_none_without_display`.

---

## Faz 2 — 2048-bit FlyHash Population Encoder (`src/cognition/population_encoder.rs`, `70189b9`)

- `Sdr2048` + `PopulationEncoder`: zero-heap n-gram FlyHash with 64 active bits (WTA) and Top-8 block projection onto sensory neurons `0..62`.
- Window-focus labels drive the Top-8 sensory neurons (drive `0.65`). Room utterances drive the Top-4 content neurons (drive `0.55`). Lexically similar inputs therefore share SNN populations.
- `FeatureChunker` now evicts the lowest-`co_count` unpromoted chunk when it is full, instead of dropping new pairs. The `KRTLCHK2` codec is unchanged.

---

## Faz 3 — Epistemic Prediction Engine & Event-Driven Curiosity (`src/cognition/epistemic_prediction.rs`, `2eabcfe` + `938b8b0`)

### Faz 3A — Zero-heap engine

- `EpistemicPredictionEngine`: stack-only state (a `RuleTable` plus a fixed `[PendingExpectation; 16]` array; compile-time size assertions). Emits bounded `EpistemicSignal { prediction_error, omission, uncertainty, drive ≤ 2.2, violated_rule }` for BG D1/D2 competition — no `if/else` action rules.
- API: `expect(pre, expected_post, now_us)` registers a learned expectation with deadline; `observe_transition(prev, post, t_us)` records the outcome (mismatch → violation penalty + rule refutation); `step(now_us)` sweeps expiries (omissions penalize the rule layer); `uncertainty_for` / `best_match` expose rule confidence.

### Faz 3B — Daemon integration (`src/bin/kartol-daemon.rs`)

- The wall-clock curiosity growth timer (`dt_cog_s * 0.22 * ...`) was **removed**. `curiosity_evidence` now rises only from real prediction errors, omissions and a one-time bootstrap drive (`EPISTEMIC_BOOTSTRAP_DRIVE = 2.2`, disarmed after the first endogenous summon submits). Novel transitions and sweep prediction errors/omissions feed it with `EPISTEMIC_TRANSITION_GAIN = 0.70` (replaces the old `0.55`).
- Sensory spikes call `observe_transition`; violated rules are mirrored into the `RuleTable` as refutations (`record_outcome(..., false, ...)`); promoted features register new expectations via `expect`. The periodic cognitive cycle (`tick_count % 8 == 0`) runs an engine `step` sweep in place of the dt timer.
- Gating: `llm_busy`/`Braked` resets `curiosity_evidence = 0.0`; during the `--curiosity-cooldown-secs` refractory window it decays `×0.85` (`CURIOSITY_DECAY_COOLDOWN`), otherwise gently `×0.994` (`CURIOSITY_DECAY_IDLE`, ~18–20 s half-life). Human messages still bypass everything (`summon_evidence = 2.8`).
- DMN cadence: episodic traces are recorded every `DMN_TRACE_SPIKE_STRIDE = 4` spikes (replaces the old `% 16`, which starved replay at ~1 trace / 17 s), and each cognitive cycle with fresh replayed links adds `0.08 × min(n_links, 4)` (`DMN_REPLAY_CURIOSITY_GAIN`, replaces the old `0.04`) to `curiosity_evidence`.
- The first heartbeat is emitted immediately at startup, so even short-lived daemon runs leave at least one telemetry line.
- Tests: 36/36 lib, 9/9 bin, 3/3 `policy_discovery_phase5` (incl. E2E discovery); zero warnings.

---

## Faz 4 — Deterministic Accelerated Developmental Simulator & A/B Ablation Proof (`src/runtime/developmental_sim.rs`, `6812b90`)

### Simulator (`run_developmental_sim`) — offline, no HTTP/LLM

- Pure virtual microsecond clock (`t_sim_us`): episodes advance in realistic biological gaps (`100_000..=300_000 µs`), so simulated days run 100x–1000x+ faster than wall time with **no sleeping** — STDP windows, STC decay and `apply_multiplicative_scaling` keep their exact inter-event intervals.
- Deterministic init: `ChaCha8Rng::seed_from_u64(cfg.seed)`, 128 mature sensory neurons + 256 random-fan-out synapses, plus `EventQueue`, `EdAlifCell`, `DentateGate`, `NeuromodulatorBus`, `ThreeFactorStdp`, `FeatureChunker`, `RuleTable`, `SynapticTagRing`, `ActionSelection`, `PopulationEncoder` and `EpistemicPredictionEngine`.
- Scenarios (`SimScenario`): `Desktop` cycles realistic labels (`"vscode:kartol-daemon.rs"` → `"terminal:cargo test"`), Top-8 projected onto neurons `0..62`; `inject_violation_at: Some(ep)` injects the unexpected label `"browser:kernel-panic-docs"` to break the learned sequence. `Social` drives `SOCIAL_CHANNEL = 63` presence + deterministic Turkish utterances with responsive STC reward (`+0.75`). `Combined` interleaves both.
- A/B ablation control: STDP / STC / `RuleTable::record_outcome` apply **only** when `cfg.learning_enabled == true`; `apply_multiplicative_scaling(&arena, &mut slabs, 16.0)` runs every 10 episodes in both arms to verify homeostatic stability.
- `SimReport` carries `total_spikes`, `sim_duration_us`, `wall_elapsed_ms`, `verified_rules`/`total_rules`, `mean_weight`, `action_counts: [u64; 4]`, `epistemic_violations`, `post_violation_explore_or_summon` and a deterministic FNV-1a `state_hash` (neuron count, quantized weights, rule-table state, action counts — wall-clock excluded) for replay verification.
- Optional atomic `KRTLCHK2` save via `save_checkpoint_v2_atomic` when `cfg.checkpoint_out` is set.
- Helper `load_recorded_utterances_from_jsonl(path, max_items)` extracts `"text"`/`"summary"` strings from an existing `insights.jsonl` (pure std string scan, no serde) so real user logs can be replayed offline.

### A/B behavioral proof suite (`tests/developmental_ablation_phase6.rs`)

| Test | Proves |
|---|---|
| `test_sim_deterministic_replay` | Same seed → identical `state_hash`, `total_spikes`, `action_counts` (Desktop, twice) |
| `test_ab_continual_learning_vs_frozen_control` | Learning arm builds `verified_rules > 0` vs `0` frozen; measurably different `mean_weight`/`state_hash` |
| `test_intrinsic_motivation_on_expectation_violation` | `inject_violation_at: Some(80)` → `epistemic_violations > 0` after the learned pattern breaks |
| `test_sim_speed_and_krtlchk2_roundtrip` | Combined, 150 episodes: `wall_elapsed_ms < 2_000` (virtual acceleration) + clean `load_checkpoint_v2` reload of the saved KRTLCHK2 |

Zero new crates; `kartol-daemon`, `DentateGate`, `HardwareGovernor` and the KRTLCHK2 format are untouched. Tests: 36/36 lib + 4/4 `developmental_ablation_phase6`; zero warnings.

---

## Operation
```bash
# Default (desktop sensory enabled if DISPLAY is set)
cargo run --release --bin kartol-daemon -- --room --llm-endpoint 127.0.0.1:8082
# Headless / privacy-strict
cargo run --release --bin kartol-daemon -- --room --no-desktop-sensory
```
On Wayland-only sessions without XWayland, `spawn()` returns `None` and the daemon keeps running on `/proc` + `inotify` + room input.
