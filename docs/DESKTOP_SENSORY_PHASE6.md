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

## Operation
```bash
# Default (desktop sensory enabled if DISPLAY is set)
cargo run --release --bin kartol-daemon -- --room --llm-endpoint 127.0.0.1:8082
# Headless / privacy-strict
cargo run --release --bin kartol-daemon -- --room --no-desktop-sensory
```
On Wayland-only sessions without XWayland, `spawn()` returns `None` and the daemon keeps running on `/proc` + `inotify` + room input.
