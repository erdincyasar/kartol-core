# Task: Phase 6 / Faz 1 — Crash-Isolated X11 Passive Desktop Sensory Transducer + `PeerEntered` SNN Spike

Execute directly in `kartol-core`. Minimize tokens: no plans, no essays, no scanning unrelated files.

## Strict Read Whitelist (Read ONLY These)
- `src/sensory/mod.rs`
- `src/sensory/nvml_observer.rs` (only to mirror the existing `libc::dlopen` pattern)
- `src/bin/kartol-daemon.rs` (lines 120–230, 445–640, 800–895)
- `src/bridge/llm_organ.rs` (lines 135–175)

## Hard Invariants (Do Not Violate)
- Zero new crates in `Cargo.toml` (std + existing `libc` only).
- Zero heap allocation in the SNN hot loop (`kartol-daemon.rs`).
- Zero `if/else` action-selection rules or scripted greetings; SNN D1/D2 competition decides everything.
- Privacy: NEVER capture keystrokes, raw mouse coordinates, or screenshots.
- Do NOT modify `LlmRequest` struct fields, `KRTLCHK2` format, `DentateGate`, or `tests/policy_discovery_phase5.rs`.

## Implementation Spec
1. **New module `src/sensory/desktop_sensory.rs`** (export in `src/sensory/mod.rs` and `src/lib.rs`):
   - Stack-allocated (zero-heap) event struct:
     ```rust
     #[derive(Clone, Copy, Debug, PartialEq, Eq)]
     pub enum DesktopEventKind { WindowFocus, IdleChanged }
     #[derive(Clone, Copy, Debug)]
     pub struct DesktopEvent {
         pub kind: DesktopEventKind,
         pub hash: u64,          // FNV-1a of app/title or idle state
         pub is_idle: bool,
         pub label: [u8; 48],    // UTF-8 truncated label (e.g. "app:title" or "idle"/"active")
         pub label_len: u8,
     }
     ```
   - `EventCoalescer` (150 ms window): drops duplicate unchanged `WindowFocus` hashes and unchanged `is_idle` transitions; emits only real state changes.
   - `DesktopSensoryHandle`:
     - Loads `libX11.so.6` (`XOpenDisplay`, `XDefaultRootWindow`, `XInternAtom`, `XGetWindowProperty`, `XFree`, `XCloseDisplay`) and optionally `libXss.so.1` (`XScreenSaverQueryInfo`) via `libc::dlopen` (mirroring `nvml_observer.rs`).
     - Returns `None` gracefully if `DISPLAY` is unset, headless, or `dlopen` fails (never panics).
     - Spawns a crash-isolated background thread (`std::panic::catch_unwind` inside a reconnect loop, 150 ms poll cadence) reading `_NET_ACTIVE_WINDOW` -> `WM_CLASS`/`_NET_WM_NAME` and idle threshold `60_000 ms`, pushing coalesced `DesktopEvent`s into a bounded `mpsc::sync_channel::<DesktopEvent>(64)` via `try_send` (non-blocking drop on full).
     - Exposes `pub fn try_recv(&self) -> Option<DesktopEvent>` (zero-heap, non-blocking).

2. **Daemon Wiring (`src/bin/kartol-daemon.rs`)**:
   - Add CLI flag `--no-desktop-sensory` (default: enabled when `DISPLAY` is set and `DesktopSensoryHandle::spawn()` returns `Some`).
   - In the hot loop, drain up to 8 events from `desktop_sensory.try_recv()`:
     - Map `WindowFocus` to sensory neuron `48 + (ev.hash as usize % 14)` (neurons `48..62`), `IdleChanged` to neuron `62`.
     - Register `ev.label_str()` in `lexicon` for that neuron, call `contingency.observe_sensory(neuron, now_us, ev.hash)`, push `Event { t_us: now_us, class: EventClass::Telemetry, source: EventSource::External, neuron: neuron as u32, drive: 1.0 }` into `queue`, and add `burst_evidence = (burst_evidence + 0.12).min(1.8)`.
   - On `RoomInbound::PeerEntered`:
     - Keep existing `contingency.observe_sensory(SOCIAL_CHANNEL, now_us, 1)` and `broadcast_system`.
     - ALSO push a real sensory spike into `queue`: `Event { t_us: now_us, class: EventClass::Telemetry, source: EventSource::External, neuron: SOCIAL_CHANNEL as u32, drive: 1.2 }`, bump `burst_evidence = (burst_evidence + 0.35).min(1.8)`, and set stack flag `peer_just_entered = true`.
   - When building `telemetry_summary` for `LlmRequest` (around lines 837–850):
     - Append `,peer_present={},room_event={}` (`has_peer`, `"peer_entered"` if `peer_just_entered` else `"none"`), then reset `peer_just_entered = false`.
     - In `src/bridge/llm_organ.rs` `system_prompt`: add one short sentence noting that if `room_event=peer_entered` appears with no `HUMAN_IN_ROOM`, a human just entered the room and Kartol may naturally greet or stay quiet on its own.

3. **Unit Tests (inside `src/sensory/desktop_sensory.rs` `mod tests`)**:
   - `EventCoalescer` suppresses repeated identical focus hashes / idle states and emits on real transitions.
   - `DesktopEvent::from_label` safely truncates multibyte Turkish UTF-8 strings within 48 bytes without panicking.
   - `DesktopSensoryHandle::spawn()` returns `None` safely when `DISPLAY` is empty/invalid.

## Verify & Commit
1. Run `cargo test --lib && cargo test --bin kartol-daemon` (avoid `regime_phase3` if GPU is busy with `llama-server`).
2. `git add` only modified/new files and commit with:
   `feat(sensory,daemon): add crash-isolated X11 desktop sensory transducer and PeerEntered SNN spike`
   (Do NOT `git push`.)
3. Output ONLY 3 lines: modified files, test pass/fail counts, commit hash.