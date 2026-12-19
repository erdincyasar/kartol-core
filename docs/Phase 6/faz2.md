# Task: Phase 6 / Faz 2 — 2048-bit n-gram FlyHash SDR, 64-Neuron Top-8 Bridge, and `FeatureChunker` Pruning

Execute directly in `kartol-core` (after Faz 1 commit). Minimize tokens: no plans, no essays, no scanning unrelated files.

## Strict Read Whitelist (Read ONLY These)
- `src/cognition/mod.rs`
- `src/cognition/epistemic_bridge.rs` (lines 18–110 only)
- `src/bin/kartol-daemon.rs` (lines 445–600 only)
- `src/lib.rs` (only the `pub use cognition::...` block)

## Hard Invariants (Do Not Violate)
- Zero new crates in `Cargo.toml` (std only).
- Zero heap allocation in the SNN hot loop and inside `PopulationEncoder` (`[u64; 32]` and `[i32; 2048]` on stack).
- Do NOT change `FeatureChunk` struct fields or `KRTLCHK2` binary codec format.
- Preserve `SOCIAL_CHANNEL = 63` as social modality and neuron `62` for desktop idle transitions.
- Do NOT touch `DentateGate`, `HardwareGovernor`, `LlmRequest`, or `tests/policy_discovery_phase5.rs`.

## Implementation Spec
1. **New module `src/cognition/population_encoder.rs`** (export in `src/cognition/mod.rs` and `src/lib.rs`):
   - Constants: `SDR_BITS = 2048`, `DEFAULT_SDR_ACTIVE_BITS = 64` (3.125%, clamped to `41..=102`), `TOP_K_SPIKES = 8`.
   - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct Sdr2048 { pub words: [u64; 32] }`:
     - `pub fn popcount(&self) -> u32`
     - `pub fn overlap(&self, other: &Self) -> u32`
     - `pub fn jaccard(&self, other: &Self) -> f32`
   - `pub struct PopulationEncoder { active_bits: usize }`:
     - `pub fn new(active_bits: usize) -> Self` (clamps `active_bits` to `41..=102`).
     - `pub fn encode_ngram_flyhash(&self, input: &str) -> Sdr2048`:
       - Zero-heap: iterate over ASCII-lowercased byte 3-grams of `input` (fallback to 1-grams if `input.len() < 3`).
       - For each n-gram, derive 8 deterministic bit indices in `0..2048` using SplitMix64/FNV-1a and increment a stack `[i32; 2048]` accumulator.
       - Winner-Take-All (WTA): select the top `self.active_bits` highest-scoring indices (deterministic tie-break by lower index) and set those bits in `Sdr2048`.
     - `pub fn project_to_snn_top_k(sdr: &Sdr2048) -> [u32; TOP_K_SPIKES]`:
       - Partition `sdr.words` into `64 × 32-bit` blocks (low/high `u32` of each `u64`), count `count_ones()` per block, and return the Top-8 block indices (`0..64`, deterministic tie-break). Zero heap, `< 1 µs`.

2. **`FeatureChunker` Eviction / Unutma (`src/cognition/epistemic_bridge.rs`)**:
   - In `FeatureChunker::observe_sensory_spike` (lines 73–86): when `self.len == MAX_FEATURES` (`128`), instead of returning `usize::MAX` and dropping the new feature pair, evict the slot with the lowest `co_count` among unpromoted chunks (`!promoted`), or if all 128 are promoted, the lowest `co_count` overall (tie-break: lowest index). Reset that slot with `id: slot as u16`, `n_a: prev`, `n_b: neuron`, `co_count: 0`, `promoted: false`, and proceed to increment `co_count`.
   - Keep `FeatureChunk` fields and `encode_binary`/`decode_binary` byte-for-byte unchanged.

3. **Daemon Wiring (`src/bin/kartol-daemon.rs`)**:
   - Create stack `let pop_encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);`.
   - When a `DesktopEventKind::WindowFocus` event arrives: encode `ev.label_str()` via `pop_encoder.encode_ngram_flyhash(...)` -> `project_to_snn_top_k(&sdr)` -> remap any neuron `>= 62` into `0..62` (`n % 62`) and push `EventSource::External` spikes (moderate drive `0.65`) onto those Top-8 sensory neurons (plus register label on the primary top-1 neuron in `lexicon`).
   - When `RoomInbound::HumanUtterance(text)` arrives: keep existing `SOCIAL_CHANNEL = 63` handling untouched, AND encode `text` via `pop_encoder` -> push `EventSource::External` spikes (drive `0.55`) onto the Top-4 content neurons remapped to `0..62` so semantically/lexically similar messages activate overlapping SNN populations.

4. **Unit Tests**:
   - In `src/cognition/population_encoder.rs`:
     - Determinism & exact `popcount() == 64` (and clamping for out-of-range `active_bits`).
     - Similarity preservation: `"vscode:kartol-daemon.rs"` vs `"vscode:llm_organ.rs"` has strictly higher `overlap` and `jaccard` than vs `"firefox:youtube.com"`.
     - Top-8 block collision check: similar desktop contexts share significantly more Top-8 SNN neurons than unrelated contexts (asserting empirical separability).
   - In `src/cognition/epistemic_bridge.rs`:
     - Saturation/pruning test: inserting > 140 distinct sensory pairs into `FeatureChunker` evicts low-`co_count` unpromoted slots while preserving high-`co_count` promoted chunks, and `encode_binary`/`decode_binary` roundtrip remains intact.

## Verify & Commit
1. Run `cargo test --lib && cargo test --bin kartol-daemon`.
2. `git add` only modified/new files and commit with:
   `feat(cognition,daemon): add 2048-bit FlyHash SDR, 64-neuron Top-8 bridge, and FeatureChunker pruning`
   (Do NOT `git push`.)
3. Output ONLY 3 lines: modified files, test pass/fail counts, commit hash.