# Pretraining & Knowledge — Phase 9

Phase 9 gives Kartol a **deterministic, offline-first knowledge and
pretraining pipeline** that runs identically on a laptop CPU, Kaggle 2xT4, or
Colab Pro — with zero impact on the pure-Rust SNN hot loop.

## 4-Stage Plan

| Stage | Scope | Status |
|-------|-------|--------|
| **1A** | Isolated Python sidecar: SQLite FTS5 knowledge builder (`tools/knowledge/`), stdlib-only query CLI, offline tests | ✅ Done (this doc) |
| **1B** | Read-only `search_knowledge` tool in `tool_broker` invoking the query CLI (zero new crates, 0 MB VRAM) | ✅ Done |
| **1C** | Hybrid search: FTS5 BM25 + 384D semantic cosine fused via RRF; `--lang`/`--source` filters; broker `lang` param | ✅ Done |
| **2** | Offline SNN pretraining: Step 2A zero-heap 384D→`Sdr2048` `SemanticProjector`; Step 2B `kartol-train` binary (`train_events.jsonl` → `RuleTable` checkpoint, `p99_step_us` summary) | ✅ Done |
| **3** | URCHIN sequence prediction: Step 3A standalone zero-heap `SequencePredictionOrgan` + URCN1 binary; Step 3B PyTorch trainer, URCN1 exporter, Python↔Rust equivalence test, daemon `--urchin-weights` hook | ✅ Done |
| **4** | Finalization: Step 4A `cloud_pilot_runner.py` (Kaggle/Colab/local pilot pipeline + SHA-256 manifest) + complete offline acceptance suite | ✅ Done — **Phase 9 COMPLETE** |

## Architecture

```
local .txt/.md ──┐
                 ├─> build_knowledge.py ─> knowledge.db (SQLite FTS5)
HF pilot stream ─┘        │                     │
                          │                     └─> query_knowledge.py (stdlib only,
                          └─> train_events.jsonl      read-only, 0 MB VRAM)
                              (deterministic SNN
                               training stream)
```

Key invariants:

- **Query path is stdlib-only** (`sqlite3`, `argparse`, `json`, `sys`, `os`):
  the live `kartol-daemon` never depends on heavyweight Python ML packages.
- **Heavy packages are lazy**: `datasets` is imported only with `--hf-pilot`;
  `sentence_transformers`/`onnxruntime` only with `--embed-model`.
- **Determinism**: exact dedup via SHA-256 on normalized text; document-level
  90/10 train/test split by `hash(seed + doc)` — zero train/test leakage.
- **Portability**: same scripts on CPU laptop, Kaggle 2xT4, Colab Pro;
  embeddings use CUDA automatically when available, CPU otherwise.

## SQLite Schema (`knowledge.db`)

- `documents(id, source, lang, license, sha256 UNIQUE, title)`
- `chunks(id, doc_id, chunk_idx, text, token_est, split)` — `split` ∈ `train|test`
- `chunks_fts` — FTS5 external-content table over `chunks` (`unicode61`),
  rebuilt after each build via `INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')`
- `embeddings(chunk_id, dim, vec)` — raw little-endian `f32` bytes, populated
  only when `--embed-model` is passed

## Step 1A Usage

### Local (offline, CPU, no pip installs)

```bash
# Build from a local corpus of .txt/.md files
python3 tools/knowledge/build_knowledge.py \
    --local-dir ./corpus \
    --export-events train_events.jsonl

# Query (stdlib only)
python3 tools/knowledge/query_knowledge.py \
    --db ~/.local/state/kartol/knowledge.db \
    --query "bilişsel sistem" --limit 5

# Offline test suite
python3 -m unittest tools/knowledge/test_knowledge.py -v
```

### Kaggle / Colab (GPU, optional)

Identical commands. The only differences are opt-in flags:

```bash
# Fixed-seed 1M-token HF pilot mix (needs `pip install datasets`)
# 40% TR Cosmos-Turkish/FineWeb2-TR · 40% EN cosmopedia · 20% EN BabyLM
python3 tools/knowledge/build_knowledge.py --hf-pilot --max-tokens 1000000

# Optional multilingual embeddings (needs `pip install sentence-transformers`;
# uses CUDA automatically on Kaggle/Colab, CPU otherwise)
python3 tools/knowledge/build_knowledge.py --local-dir ./corpus \
    --embed-model paraphrase-multilingual-MiniLM-L12-v2
```

### Builder CLI flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--db` | `~/.local/state/kartol/knowledge.db` | output DB path |
| `--local-dir` | — | ingest `.txt`/`.md` recursively (deterministic sorted order) |
| `--hf-pilot` | off | stream the fixed-seed pilot mix (lazy `datasets` import) |
| `--max-tokens` | `1000000` | token budget for `--hf-pilot` |
| `--seed` | `42` | deterministic split seed |
| `--export-events` | — | export `train` chunks as JSONL for `kartol-train` |
| `--embed-model` | — | sentence-transformer embeddings (lazy import; FP16 + length-sorted macro-windows) |
| `--device` | `auto` | `auto\|cpu\|cuda:0\|cuda:1\|cuda:all` (`cuda:all` uses multi-process pool across all GPUs) |
| `--workers` | `0` | CPU worker threads for preprocessing (`0` = `min(8, cpu_count)`) |
| `--shuffle-buffer` | `0` | HF streaming shuffle buffer (`0` = adaptive `min(10000, max(256, max_tokens // 25))`) |

### Query CLI flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--db` | `~/.local/state/kartol/knowledge.db` | knowledge DB path |
| `--query` | required | search text (safely sanitized for FTS5, `LIKE` fallback) |
| `--limit` | `5` | top-K, clamped to `1..10` |
| `--max-chars` | `320` | max snippet length |
| `--lang` | — | filter: only chunks whose document `lang` equals this code (e.g. `tr`, `en`) |
| `--source` | — | filter: substring match on `documents.source` |
| `--query-vec-json` | — | precomputed query embedding as a JSON array of floats (deterministic testing / sidecar calls without loading a model) |
| `--embed-model` | — | sentence-transformer model used to embed the query (lazy import; ignored when `--query-vec-json` is given) |

Output lines: `[1] (lang=tr, source=..., score=...) <snippet>`; an empty
result exits 0 with `no matching knowledge chunks`.

## Step 1C — Hybrid Search (FTS5 BM25 + 384D Cosine via RRF)

When a query vector is available (`--query-vec-json`, or `--embed-model` with
`sentence-transformers` installed) **and** the `embeddings` table is
non-empty, the query CLI runs in hybrid mode:

1. **Lexical list**: FTS5 BM25 top-25 (with `LIKE` fallback), `--lang`/`--source` filters applied.
2. **Semantic list**: pure-stdlib cosine similarity over `embeddings(chunk_id, dim, vec)`
   (little-endian `f32` blobs via `struct.unpack(f"<{dim}f", blob)`), top-25;
   rows whose dim differs from the query vector are skipped.
3. **Fusion**: Reciprocal Rank Fusion — `rrf_score(id) = Σ 1/(60 + rank)`
   across the two lists (rank 1-based), stable-sorted descending, then
   clamped to `--limit`.

Fallbacks (all exit 0):

- No query vector or empty `embeddings` table → pure FTS5 BM25 (+ `LIKE`),
  filters still applied (this is the zero-dependency default).
- Malformed `--query-vec-json` → stderr warning + FTS-only fallback.
- `--embed-model` without `sentence-transformers` installed → stderr
  warning + FTS-only fallback (the lazy import only happens when the flag is
  explicitly passed).

```bash
# Hybrid query with a precomputed 384D query vector (stdlib only)
python3 tools/knowledge/query_knowledge.py \
    --db ~/.local/state/kartol/knowledge.db \
    --query "bilişsel sistem" \
    --query-vec-json '[0.1, -0.2, ...]' \
    --lang tr --limit 5
```

## Step 1B Usage — `search_knowledge` host tool

The daemon's `HostToolBroker` (`src/bridge/tool_broker.rs`) exposes a
read-only `search_knowledge` tool that shells out to the stdlib-only query
CLI with **direct argv** (no shell interpolation):

```text
python3 tools/knowledge/query_knowledge.py --db <path> --query <text> --limit <n> [--lang <code>]
```

Since Step 1C the tool schema also accepts an optional `lang` string
(`maxLength: 8`, sanitized to ASCII alphanumerics + `-` in the broker) which
is forwarded as `--lang` to the query CLI.

Behavior contract:

- **DB path**: env `KARTOL_KNOWLEDGE_DB`, else `$HOME/.local/state/kartol/knowledge.db`.
  Missing DB degrades gracefully to `knowledge base not initialized at <path>`
  (never an error exit for the LLM organ).
- **Policy**: allowed under BOTH `ToolPolicy::Autonomous` and
  `ToolPolicy::ReadOnlyJailed`; advertised in `tools_schema_json` for both.
- **Hardening**: ~5 s wall-clock timeout (child killed on expiry), bounded
  concurrent pipe draining (8 KiB/stream, same machinery as `run_command`),
  stderr truncated to 512 chars on non-zero exit, `limit` clamped to `1..10`.
- **Budget**: zero new Rust crates; the Python sidecar is stdlib-only and
  runs on the cold LLM organ worker thread — the SNN hot loop is untouched
  (0 MB VRAM, no heap growth in the hot path).

The tool list in `llm_organ.rs` system prompts mentions `search_knowledge`
for both policies so the model knows it can query the knowledge base.
## Step 2A — Zero-Heap 384D→`Sdr2048` Semantic Projector

`src/cognition/semantic_projector.rs` adds a deterministic, locality-sensitive
projection of dense 384D multilingual embeddings (`EMBEDDING_DIM = 384`) into
the existing `Sdr2048` sparse distributed representation, giving the SNN
sensory populations a cross-lingual semantic input channel that is fully
independent of `PopulationEncoder`'s character n-gram FlyHash behavior (which
is untouched).

Design (zero heap — `#[derive(Clone, Copy)]`, stack-only buffers, no
`Vec`/`Box`/`String`, no new crates):

- **Sparse signed random projection**: each of the `SDR_BITS = 2048` output
  units sums `FAN_IN = 16` deterministic `(input_idx, sign)` taps generated
  on-the-fly from a splitmix64 hash of `(seed, bit_idx, tap)` — no stored
  projection matrix, zero memory overhead.
- **Stack-only WTA**: an 8 KiB `scores: [f32; 2048]` array plus a bounded
  top-`active_bits` selection (descending sorted insertion, ties → lower
  index); `popcount()` is always exactly `active_bits`.
- `SemanticProjector::new(seed, active_bits)` clamps to
  `MIN_SDR_ACTIVE_BITS..=MAX_SDR_ACTIVE_BITS`; `default_projector()` uses
  seed `0x4B41_5254_4F4C_3902` and `DEFAULT_SDR_ACTIVE_BITS = 64`.
- `project_384(&[f32; 384]) -> Sdr2048`, `project_slice(&[f32])` (wraps/pads
  safely for non-384 lengths), and `project_to_snn_top_k` (delegates to
  `PopulationEncoder::project_to_snn_top_k`) round out the API. Re-exported
  from `src/cognition/mod.rs` and `src/lib.rs`.
- **Phase 18 Step 4B — 1024-D path**: `EMBEDDING_DIM_1024 = 1024`,
  `project_1024(&[f32; 1024]) -> Sdr2048` (same WTA core, taps hash into the
  1024-wide space via a dim-parameterized `tap`), `project_to_snn_top_k_1024`,
  and `project_slice` routing 1024-D rows to the new path. The 384-D path is
  bit-identical (unit-tested: `project_1024_preserves_cosine_overlap_and_keeps_384_compat`).

Locality guarantee (unit-tested offline): cosine-similar embeddings (e.g. a
"translation" pair `v_tr = v_en + small noise`) yield `jaccard > 0.45` SDR
overlap, while unrelated/opposite embeddings stay below `0.10`; projection is
bit-exact deterministic with p99 latency `< 1_000 us` over 1000 runs.

Verification: `cargo test --lib semantic_projector && cargo test --lib
population_encoder && cargo test --test phase8_baseline`.

---

## Step 2B — Offline pre-training harness (`kartol-train`)

Step 2B adds the offline pre-trainer binary `src/bin/kartol-train.rs`, which
runs the real simulation stack (ED-ALIF neurons, dentate gate, STDP +
astrocyte gating, BTSP, neuromodulator bus, epistemic prediction engine,
episodic buffer, DMN replay consolidation) over a corpus and persists the
result as a `KRTLCHK2` checkpoint via `save_checkpoint_v2_atomic` — the exact
format `kartol-daemon --resume` and `load_checkpoint_v2` consume.

### CLI

```
kartol-train [--events <corpus.jsonl> | --synthetic-curriculum]
             --out <checkpoint.chk> [--in <prev.chk>]
             [--epochs N] [--seed S] [--quiet-every K]
             [--sensory-mode <hybrid|lexical|semantic>]
```

- `--events` reads JSONL lines with a `"text"` field and a 384-dimensional
  `"embedding"` array (short embeddings are rejected). Each item is projected
  into sensory spike trains per `--sensory-mode` (below).
- `--sensory-mode` (default `hybrid`, Phase 10 Step 1A) selects the sensory
  eye used for JSONL projection:
  - `hybrid` co-activates BOTH the live zero-heap lexical eye
    (`PopulationEncoder` n-gram FlyHash) AND the 384D cross-lingual
    conceptual eye (`SemanticProjector`): when a line carries both `"text"`
    and a 384D `"embedding"`, the 8-spike array is
    `[lex_top[0..4] % 62, sem_top[0..4] % 62]`, so STDP and `FeatureChunker`
    bind the cross-lingual 384D meaning onto the exact lexical neurons
    `kartol-daemon` fires live. Text-only lines use all 8 lexical ids;
    embedding-only lines use all 8 semantic ids.
  - `lexical` uses `PopulationEncoder` on `"text"` (embedding fallback only
    when text is missing); `semantic` uses `SemanticProjector` on the
    embedding (text fallback only when the embedding is missing).
  - **Social-channel protection:** every projected sensory neuron id is
    clamped to `0..62` (`id % 62`, also in `synthetic_curriculum`), so
    pretraining never injects spurious spikes onto neuron `62` (desktop
    idle) or neuron `63` (`SOCIAL_CHANNEL`, reserved strictly for
    human/room social contingency).
- `--synthetic-curriculum` (default when neither input flag is given) builds a
  deterministic 4-stage × 8-cycle × 16-concept curriculum; each concept maps
  to fixed sensory neurons (splitmix64 of the seed). The 8-cycle sweep makes
  every adjacent concept transition recur 7 times, enough for the rule table
  to cross the `obs_count >= 6` verification threshold.
- `--in` resumes from an existing checkpoint (loads core + cognitive state,
  continues training, re-saves atomically).
- Every `--quiet-every` items the trainer runs a quiet window:
  `run_dmn_replay_step` + `consolidate_replay_into_rules`, mirroring the
  daemon's sleep-phase consolidation (Phase 8 locks intact — serotonin is
  never touched).

### Daemon-identical newborn topology (Phase 10 Step 1A)

The cold setup spawns the exact `kartol-daemon` fresh-start topology
(`0..64` Sensory, `64..320` Associative/DMN with the first `SEED_COUNT = 16`
neurons flagged `is_pacemaker = true`, `320..352` Homeostatic, `352..384`
Action) and wires the same deterministic pacemaker fan-out the daemon expects
on `--resume`: for each seed neuron `p` in `64..64+SEED_COUNT`, four synapses
to `dst = 80 + ((p - 64) * 14 + k * 3) % 240` with `weight = 4.5`,
`delay_us = 2_500`. The seeded sparse synapses and sensory→associative
fan-out are unchanged. A pretrained checkpoint therefore hands `kartol-daemon
--resume` a full living pacemaker heart instead of a flatlined arena (unit
test `pretrained_checkpoint_preserves_pacemaker_seeds` locks the roundtrip).

### Hot-loop discipline

The per-item dispatch loop is zero-heap: the event queue, DMN scratch buffers
and timing samples are pre-allocated before the loop. A hard
`MAX_EVENTS_PER_ITEM = 16` bound caps the feedback cascade per item so the
step stays O(constant) — measured p99 step latency is well under the 1 ms
budget in debug builds.

### Metrics (single JSON line on stdout)

`events_processed`, `elapsed_ms`, `events_per_sec`, `rules_len`,
`verified_rules`, `replay_consolidated`, `mean_weight`, `p99_step_us`,
`checkpoint_path`.

### Tests

- Unit (`cargo test --bin kartol-train`): curriculum determinism (all ids
  clamped `< 62`), JSONL parsing (text + 384-D embedding), hybrid lexical +
  semantic channel alignment below the `0..62` clamp,
  `pretrained_checkpoint_preserves_pacemaker_seeds` (pacemaker seed band
  survives the save/load roundtrip), and a full deterministic run that learns
  rules with p99 < 1 ms.
- Integration (`tests/phase9_pretrain.rs`): runs the binary end-to-end and
  asserts (a) the checkpoint loads into fresh cognitive state with
  `rules.len > 0` and `dmn.len() > 0`, (b) two same-seed runs produce
  identical rule counts, (c) a resumed run still produces a loadable
  checkpoint.

Verification: `cargo test --bin kartol-train && cargo test --test
phase9_pretrain --test phase8_baseline --test phase8_replay_ablation
--test persistence_phase3`.
## Step 3A — Standalone URCHIN sequence prediction organ

Step 3A adds `src/cognition/sequence_organ.rs`: an optional, standalone,
zero-heap URCHIN-style `SequencePredictionOrgan`. It is deliberately
self-contained and does NOT touch the existing ALIF `NeuronArena` pool or
`kartol-daemon.rs`.

### Model

- 128 LIF neurons (`URCHIN_NEURONS = 128`), Dale's Law split: neurons
  `0..URCHIN_EXCITATORY` (102, ~80%) are excitatory, `102..128` inhibitory.
- Dale-signed lateral matrix `w_lat` (fixed `[f32; 128 * 128]`, column-major
  so each source neuron's outgoing weights are one contiguous block):
  columns `0..102` are `>= 0.0`, columns `102..128` are `<= 0.0`;
  `enforce_dale_law()` clamps any drift.
- Per token: softplus-clamped input drive
  (`alpha_exc * (ln(1 + e^x) - ln 2)`), then `URCHIN_SETTLE_STEPS = 8`
  lateral settling steps. Spikes are binary and zero-skip; each active
  source neuron contributes its weight row directly. Heaviside spike rule:
  `v_exc - v_res >= v_th` (soft reset `v_th`, adaptation increment
  `w_reset`, leak `alpha_ref`).
- Decode: two-pass argmax + softmax over `vocab_size` on the stack — no
  logit `Vec` is ever allocated. Returns `SequencePrediction {
  predicted_token, confidence, spike_count, prediction_error }`
  (`prediction_error` is `0.0` for the standalone API since the actual next
  token is unknown).

### Zero-heap discipline

All runtime state (`v_exc`, `v_res`, `spikes`, settling scratch) is
fixed-size stack arrays `[f32; 128]`. Heap (`Vec`) exists only in the
loaded-once weight tables (`embed`, `w_dec`, `b_dec`) at construction or
`load_urcn1`. `step_token` allocates nothing. Measured p99 step latency at
`vocab_size = 512` is well under the 1 ms budget in debug builds.

### URCN1 binary format

Little-endian, no dependencies:

```
[u8; 8]   magic "URCN1\0\0\0"
u32       vocab_size
u32       n_neurons (must be 128)
u32       settle_steps
f32       alpha_exc, alpha_ref, v_th, w_reset
f32[]     w_lat   (128 * 128, column-major)
f32[]     embed   (vocab_size * 128, row-major)
f32[]     w_dec   (vocab_size * 128, row-major)
f32[]     b_dec   (vocab_size)
```

`save_urcn1` / `load_urcn1` round-trip bit-exactly; the loader validates
magic, neuron count, vocabulary size and buffer length.

### Tests

`cargo test --lib sequence_organ`:
`dale_law_signs_are_strictly_enforced`,
`urcn1_binary_roundtrip_matches_exact_inference`,
`step_token_is_deterministic_and_fast` (bit-identical reset replay +
p99 < 1_000 us at `vocab_size = 512`),
`softplus_is_stable_for_extreme_inputs`.

Verification: `cargo test --lib sequence_organ && cargo test --test
phase8_baseline --test phase9_pretrain`.

## Step 3B — URCHIN training, URCN1 export, Python↔Rust equivalence, daemon hook

### Tools (`tools/urchin/`)

- **`export_urcn1.py`** — stdlib-only (`struct`, `math`, `json`,
  `argparse`; no PyTorch needed). Provides:
  - `write_urcn1(...)` — writes the exact URCN1 byte layout that
    `SequencePredictionOrgan::load_urcn1` reads;
  - `reference_step_token(...)` — a pure-Python reference forward pass that
    mirrors Rust `step_token` arithmetic (f32 rounding via
    `struct.pack('<f', x)`, identical settle/decode order);
  - `--make-test-fixture --out-bin <bin> --out-ref <json>` — builds a
    deterministic `vocab_size=64` Dale-obeying model (seed `0xF17EED`),
    replays 8 fixed token IDs and writes the binary + expected
    `{tokens, predicted, spike_counts, confidences}` JSON.
- **`train_urchin.py`** — self-contained PyTorch trainer (torch imported
  lazily; runs on Kaggle 2xT4, Colab Pro A100/L4, or a local RTX 4060).
  Universal UTF-8 byte-level tokenizer by default (`--tokenizer-mode
  byte256`, `vocab_size = 256`, byte values `0..=255`): lossless Turkish
  and English parity with `kartol-daemon` — the encoding matches Rust
  `str::as_bytes()` bit-for-bit without external vocabulary files
  (`--tokenizer-mode char` keeps the legacy character-level tokenizer for
  backward compatibility). Checkpoints record `"tokenizer_mode"`. Next-token
  objective; surrogate-gradient BPTT (Sigmoid surrogate, `alpha = 4.0`)
  through the 8-step lateral settling loop; Dale's Law enforced
  *structurally* via per-column sign reparameterization (columns `0..102`
  clamped ≥ 0, `102..128` clamped ≤ 0, zero diagonal — identical to Rust
  `enforce_dale_law`); AdamW + cosine LR; modern `torch.amp` API
  (PyTorch 2.x, zero `FutureWarning`s); logs real tokens/s, peak VRAM/RSS
  and train/val loss per epoch; exports URCN1 directly via `write_urcn1`.

```bash
# From a knowledge.db built in Step 1A (train/test splits):
python3 tools/urchin/train_urchin.py --db knowledge.db --epochs 3 --out urchin.bin
# Or from a plain text corpus (legacy character tokenizer):
python3 tools/urchin/train_urchin.py --text-file corpus.txt --tokenizer-mode char --vocab-size 512 --out urchin.bin
```

### Daemon flag `--urchin-weights <path>` (OFF by default)

`kartol-daemon` gains an optional CLI flag. When omitted, the organ is
never allocated: **zero memory, zero behavior change**. When provided, the
daemon loads `SequencePredictionOrgan::load_urcn1` at startup (a load
failure only prints a stderr warning — never crashes).

**Phase 10 Step 1B — universal 256-byte UTF-8 streaming:** when the loaded
organ has `vocab_size == 256` (the default `--tokenizer-mode byte256`
training recipe), the daemon feeds real incoming UTF-8 bytes from live text
sensory events — room utterances (`RoomInbound::HumanUtterance`) and X11
window focus labels (`DesktopEventKind::WindowFocus`) — through
`organ.step_token(byte as u32)` via the pure zero-heap helper
`feed_urchin_utf8_bytes` (bounded 64-byte stack-only slice, no heap
allocation in the hot loop), submitting the peak `prediction_error * 0.4`
to `WorkspaceChannel::EpistemicTransition`. When `organ.vocab_size != 256`
(legacy fixtures), the daemon instead keeps the legacy fallback: the
promoted `FeatureId` is fed through `organ.step_token(fid)` at the cognitive
cycle hook, and byte-level organs are never polluted with FeatureId numbers.

### Python↔Rust equivalence test

`cargo test --test phase9_urchin_equiv` invokes the stdlib-only fixture
generator via `python3` into `std::env::temp_dir()`, loads the binary in
Rust, replays the same token sequence and asserts **100% exact** agreement
on `predicted_token` and `spike_count`, with `confidence` within `1e-4`.
CI passes on any machine — PyTorch is never required.

Verification: `cargo test --test phase9_urchin_equiv --test phase9_pretrain
--test phase8_baseline --test phase8_workspace && cargo test --bin
kartol-daemon`.

## Step 4A — Finalization & Cloud Pilot Pipeline *(Phase 9 Complete)*

### `tools/knowledge/cloud_pilot_runner.py`

A single, self-contained entry-point for running the full pilot on
Kaggle (2xT4), Colab Pro (A100/L4), or a local laptop. It orchestrates
`build_knowledge.py` (and `train_urchin.py` when requested) via
subprocess, verifies every artifact, and prints copy-paste commands to
bring the results back to the `kartol-core` laptop.

```bash
# Offline dry-run — stdlib only, no pip installs, no network:
python3 tools/knowledge/cloud_pilot_runner.py \
    --mode offline-dry-run --local-dir ./corpus --work-dir ./kartol_pilot_out

# Full HF pilot on Kaggle/Colab (needs `datasets`; embeddings use GPU when available):
python3 tools/knowledge/cloud_pilot_runner.py \
    --mode hf-pilot --max-tokens 1000000 --with-embeddings --train-urchin
```

CLI: `--work-dir` (default `./kartol_pilot_out`), `--mode`
(`offline-dry-run|hf-pilot`), `--local-dir` (required in dry-run),
`--max-tokens` (default `1_000_000`), `--seed` (default `42`),
`--with-embeddings` (384D `paraphrase-multilingual-MiniLM-L12-v2`),
`--train-urchin`.

Artifacts written to `--work-dir`:

| File | Content |
|---|---|
| `knowledge.db` | SQLite FTS5 knowledge base (fixed-seed train/test split) |
| `train_events.jsonl` | deterministic SNN training stream for `kartol-train` |
| `urchin.bin` | URCN1 weights (only with `--train-urchin`) |
| `pilot_manifest.json` | `{mode, seed, max_tokens, with_embeddings, train_urchin, elapsed_seconds, files: {path, size_bytes, sha256}}` |

### Exact laptop workflow

```bash
# 1. Bring artifacts back (scp / Drive / Kaggle kernel output)
cp knowledge.db ~/.local/state/kartol/knowledge.db

# 2. Offline SNN pretraining from the exported event stream
cargo run --release --bin kartol-train -- \
    --events train_events.jsonl --out ~/.local/state/kartol/kartol.chk

# 3. Optional: run the daemon with the trained URCHIN sequence predictor
cargo run --release --bin kartol-daemon -- \
    --urchin-weights ~/.local/state/kartol/urchin.bin
```

### Full offline acceptance suite (Phases 1–9)

All of the following pass offline and deterministically, without PyTorch
or GPU (only `regime_phase3` is excluded — it requires a live
`llama-server` and conflicts with shared VRAM):

```bash
python3 -m unittest tools/knowledge/test_knowledge.py -v   # 8/8
cargo test --lib                                            # 77 unit tests
cargo test --bin kartol-daemon --bin kartol-train           # 22 tests
cargo test --test phase8_baseline --test phase8_workspace \
  --test phase8_replay_ablation --test phase8_metacognition \
  --test phase9_pretrain --test phase9_urchin_equiv \
  --test sensory_phase2 --test persistence_phase3           # all pass
```

The dry-run path is covered by `test_cloud_pilot_runner_offline_dry_run`
(stdlib only): it asserts all artifacts exist, the manifest SHA-256 hashes
match the files on disk, and the printed laptop commands are present.

**Phase 9 is COMPLETE.** No further steps are planned for this chain.


---

## Kaggle 2×T4 & Local Pre-Training Hardening

### Verified Hugging Face Dataset Sources (40% TR / 40% EN / 20% EN)

| Share | Lang | Label | Repo ID | Config (`name`) | Split | License |
|---|---|---|---|---|---|---|
| 40% | `tr` | `cosmos-turkish` | `ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0` | `None` | `train` | `CC-BY-4.0` |
| 40% | `en` | `cosmopedia-v2` | `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `train` | `ODC-By-1.0` |
| 20% | `en` | `fineweb-edu` | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `train` | `ODC-By-1.0` |

- `build_knowledge.py` streams with `ds.shuffle(seed=seed, buffer_size=10_000)`, applies Unicode NFC normalization (`unicodedata.normalize("NFC", text)`), rejects short/control-corrupted texts (`--min-chars`: default `80` for `--hf-pilot`, `1` for `--local-dir`), and counts token quotas **only on accepted (`inserted`) documents**.
- Token counting reports `token_count_mode` explicitly (`tokenizer:tiktoken:cl100k_base` when `tiktoken` is installed, or `char_estimate_fallback` offline).

### Kaggle 2×T4 Usage & Parallel Tip

Kaggle's 2 × NVIDIA T4 cards have **15 GB VRAM each** (NOT a pooled 30 GB device). Both `build_knowledge.py` and `train_urchin.py` default to `cuda:0` when CUDA is available and accept explicit `--device cpu|cuda:0|cuda:1`:

```bash
# Full resumable Kaggle pilot on GPU 0 (with FP16 AMP for URCHIN):
python3 tools/knowledge/cloud_pilot_runner.py \
    --mode hf-pilot --max-tokens 1000000 \
    --work-dir /kaggle/working/kartol_pilot_out \
    --device cuda:0 --with-embeddings --embed-batch-size 128 \
    --train-urchin --urchin-epochs 5 --urchin-batch-size 32 --urchin-seq-len 64 --amp

# Optional parallel run on GPU 1 (e.g., independent seed or ablation):
python3 tools/urchin/train_urchin.py \
    --db /kaggle/working/kartol_pilot_out/knowledge.db \
    --out /kaggle/working/urchin_gpu1.bin \
    --device cuda:1 --seed 2025 --epochs 5 --amp \
    --checkpoint-dir /kaggle/working/urchin_ckpt_gpu1
```

### Session-Safe `--resume` Recovery (12-Hour Kaggle Sessions)

- `build_knowledge.py` persists streaming progress in `ingest_progress(source, rows_seen, tokens_accepted, docs_inserted)` every 500 accepted docs and commits embeddings every 2000 chunks (automatically skipping already-embedded chunks).
- `train_urchin.py` atomically saves `urchin_latest.pt` after each epoch when `--checkpoint-dir` is set.
- To resume an interrupted Kaggle run cleanly from `/kaggle/working/kartol_pilot_out`, simply re-run the same command with `--resume`:

```bash
python3 tools/knowledge/cloud_pilot_runner.py \
    --mode hf-pilot --max-tokens 1000000 \
    --work-dir /kaggle/working/kartol_pilot_out \
    --device cuda:0 --with-embeddings --train-urchin --amp --resume
```

---

## Phase 17 Extensions *(Implemented — Complete)*

### 1. 0 MB VRAM Hybrid Search & Writable `dynamic_knowledge.db` (Steps 2A–2B)
- `query_knowledge.py` adds `--device {cpu,auto}` (default `cpu`), clears `CUDA_VISIBLE_DEVICES=""` before lazy-importing `sentence_transformers`, and degrades cleanly to FTS5-only search (exit `0`) when a model or package is unavailable.
- `tools/knowledge/dynamic_knowledge.py` (stdlib-only) manages a separate writable SQLite FTS5 store (`dynamic_knowledge.db`, env override `KARTOL_DYNAMIC_KNOWLEDGE_DB`) with columns `source`, `created_at`, `ttl_secs`, `confidence`, `superseded_by` and CLI subcommands `add`, `search`, `prune`.
- `query_knowledge.py --dynamic-db <path>` merges read-only `[ÇEKİRDEK]` and active `[DİNAMİK · YYYY-MM-DD · TTL=<rem>s · güven=<conf>]` rows strictly within `--limit`. `HostToolBroker` wires `search_knowledge` (both policies, `mode: hybrid|fts`) and `record_dynamic_knowledge` (`ToolPolicy::Autonomous` only), while `kartol-daemon` runs non-blocking 300 s rate-limited TTL pruning during `ActionCore::N_CONSOLIDATE`.

### 2. 65M–100M Token `pro-curriculum` Profile (Step 3A)
- Preserves `--hf-pilot` / `--mode hf-pilot` unchanged while adding `--profile pro-curriculum` (`build_knowledge.py`) and `--mode pro-curriculum` (`cloud_pilot_runner.py`, default `80_000_000` tokens; avoids colliding with `--profile auto|local-gpu|kaggle-2xt4|cpu`).
- License-clean 6-dataset streaming mix (`HuggingFaceFW/fineweb-edu` 28%, `HuggingFaceFW/fineweb-2` `tur_Latn` 24%, `project-numina/NuminaMath-CoT` 16%, `Josephgflowers/Finance-Instruct-500k` 12%, `sujet-ai/Sujet-Finance-Instruct-177k` 10%, `Agent-Ark/Toucan-1.5M` 10% with `config_name="SFT"`) with multi-schema `extract_row_text` (incl. instruct columns `user`/`user_prompt`/`instruction`/`assistant`/`output`), Kartol `src/` + `docs/` self-repo ingestion (`--include-self-repo`), stdlib 64-bit SimHash near-duplicate filtering (`NearDedupIndex`), and real `token_counter` counts persisted in `chunks.token_est`.

```bash
python3 tools/knowledge/cloud_pilot_runner.py \
    --mode pro-curriculum --profile kaggle-2xt4 --max-tokens 80000000 \
    --work-dir /kaggle/working/kartol_pro_out --with-embeddings --train-urchin --amp --resume
```

### 3. Zero-Heap 256-Neuron `URCN2` & `--event-stream` Training (Step 3B)
- `SequencePredictionOrgan` (`src/cognition/sequence_organ.rs`) supports both 128-neuron `URCN1` (102E/26I) and 256-neuron `URCN2` (205E/51I) with fixed stack buffers (`URCHIN_MAX_NEURONS = 256`, zero heap in `step_token`), `< 0.5 ms/token` release CPU latency, and `load_urcn_auto` in `kartol-daemon --urchin-weights`.
- `tools/urchin/train_urchin.py` adds `--neurons {128,256}` and `--event-stream <train_events.jsonl>` (stdlib JSONL loader); `tools/urchin/export_urcn1.py` adds `write_urcn2` and `--neurons 256`; `tests/phase9_urchin_equiv.rs` verifies Python↔Rust parity for both `URCN1` and `URCN2 256`.

### 4. Evaluation & Automated Graduation Gate (`tools/eval/`, Step 4A)
- `tools/eval/forecast_ledger.py`: dated probabilistic thesis ledger (`add`, `resolve`, `report`) computing Brier score and 5-bin ECE matching `MetacognitiveMonitor`.
- `tools/eval/kcc_gate_1.py`: 5-metric `KCC-GATE-1` graduation gate (tool-call %, trap resistance %, error recovery %, Brier/ECE, and `llama-server` p50/p95/p99 latency) with offline `--mock-server` CI mode (`python3 -m unittest tools/eval/test_eval.py`: `4/4` passing; `tools/knowledge/test_knowledge.py`: `26/26` passing).

### 5. Full 1024-D Semantic Eye (`tools/knowledge/semantic_eye.py`, Step 4B)
- `tools/knowledge/semantic_eye.py` (stdlib-only at import time): blockwise INT8 quantization (`BLOCK_SIZE = 32`, per-block `scale = max_abs / 127`, clamp ±127) with a deterministic cosine gate — `verify_int8_cosine_gate` requires `mean_cosine > 0.99` AND `min_cosine > 0.98` over 32 mock 1024-D vectors before any export is accepted. Heavy deps (`torch`, `transformers`, `onnxruntime`) are lazy-imported ONLY inside `export_blockwise_int8_onnx` / `CpuOnnxEmbedder`, which clear `CUDA_VISIBLE_DEVICES` first and use `CPUExecutionProvider` only (0 MB VRAM). CLI: `verify-gate --mock`, `export-onnx`, `embed`.
- `query_knowledge.py` gains `--onnx-model PATH` (CPU-only ONNX query embedding via lazy `semantic_eye.CpuOnnxEmbedder`, graceful FTS5 fallback on failure) and `--embed-dim INT` (default 1024, legacy 384 supported); explicit `--query-vec-json` vectors are trusted as-is and dim-mismatched DB rows are skipped safely by `semantic_search`.
- `SemanticProjector` gains the bit-identical-compat 1024-D path (`project_1024`, `project_to_snn_top_k_1024`, `project_slice` routing) described in Step 2A above.

Verification (Step 4B): `python3 tools/knowledge/semantic_eye.py verify-gate --mock` → `passed: true, mean_cosine ≈ 0.99999`; `python3 -m unittest tools/knowledge/test_knowledge.py` → `30/30`; `cargo test --lib cognition::semantic_projector` → `3/3`; `cargo test --test phase9_pretrain` → `3/3`; `cargo clippy --all-targets --all-features` → 0 new warnings in touched files.

### 6. Pure-Rust 1024-D INT8 HNSW + Governor-Gated CPU INT8 Reranker (`src/cognition/hnsw_int8.rs`, `tools/knowledge/reranker.py`, Step 4C)
- `src/cognition/hnsw_int8.rs` (std-only, `Cargo.toml` untouched): `HNSW_DIM = 1024`, `HNSW_M = 32`, `HNSW_M0 = 64`, `HNSW_EF_CONSTRUCTION = 256`, `HNSW_EF_SEARCH = 128`, `RRF_K = 60.0`, `RERANK_TOP_K = 20`. `QuantizedVec1024` stores symmetric `i8[1024]` + `f32` scale (`scale = max|x| / 127`); `dot_i32` is a fixed-width integer dot product that LLVM release auto-vectorizes (AVX2), and `cosine_approx` reconstructs cosine from the quantized values (per-vector scales cancel). Deterministic binary persistence via `save_atomic` / `load_from_file` (magic `KHNSW`, FNV-1a checksum, atomic temp + `sync_all` + rename). `HnswWorkerHandle` isolates the cold path from the SNN hot loop: bounded `sync_channel(16)` with `try_submit` returning `false` immediately when full (never blocks) and `try_poll` draining finished results. `rrf_fuse` fuses HNSW + FTS5 ranked lists (`score(d) = Σ 1 / (RRF_K + rank)`).
- `tools/knowledge/reranker.py` (stdlib-only at import; `onnxruntime`/`transformers` lazy): `should_run_reranker(governor_state, cpu_load)` is the deterministic `HardwareGovernor` gate — `Braked` or `cpu_load >= 0.75` returns the pure RRF order instantly; `Healthy`/`Warning` reranks the fused top-20 with the CPU INT8 cross-encoder (`DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"`, `CUDA_VISIBLE_DEVICES` cleared before any heavy import, `CPUExecutionProvider` only). `--mock` runs an offline lexical-overlap rerank for CI; a pure-Python `KHNSW` parser + beam search and FTS5 candidate fusion mirror the Rust side.
- `tool_broker.rs` `search_knowledge`: opt-in `KARTOL_HNSW_INDEX` / `KARTOL_RERANKER_ONNX` env vars route to the reranker CLI (same bounded-reader + 12 s timeout + GPU-hidden spawn pattern); with neither set the default 0-VRAM FTS5 path is byte-identical.

Verification (Step 4C): `cargo test --release --lib cognition::hnsw_int8` → `3/3` — measured `Recall@10 = 1.0000` vs brute-force exact top-10 (2,000 vectors × 200 queries, gate ≥ 0.98), `p95 = 5.95 ms` (gate ≤ 50 ms), RAM estimate ≈ 3.29 MB for 2,000 vectors; `cargo test --release --lib bridge::tool_broker` → `8/8`; `python3 -m unittest tools/knowledge/test_knowledge.py` → `31/31` (stdlib-only, no network); `cargo clippy --all-targets --all-features` → 0 new warnings in touched files; 0 MB VRAM throughout.

### 7. Üç Katmanlı Bellek: Episodic SQLite Store + Autobiographical Sidecar (Step 4D)
- `tools/knowledge/episodic_store.py` *(YENİ, yalnız stdlib)*: SQLite (WAL) `episodic_events` tablosu (observation, prediction, confidence, action, outcome, `prediction_error`, `user_correction`, `resolved_at_us`, `evidence_verified`) + contentless FTS5 indeks (`content=''`, açık rowid insertleri). CLI alt komutları: `record`, `resolve-reward`, `query` (FTS5 token'ları çift tırnak korunur), `recent`, `summary` — hepsi `--db <PATH>`. `resolve_delayed_reward` yalnızca `MAX(evidence_verified, ?)` ile doğrulamayı yükseltebilir; silinemez.
- **Otombiyografik özet:** `build_autobiographical_summary` başlık `otobiyografik özet (verified=V, unverified=U)` + olay başına `- [verified]` / `- [unverified]` satırı üretir (verified = `evidence_verified=1` VEYA boş olmayan `user_correction`). **Wireheading koruması:** doğrulanmamış girdiler asla doğrulmuş başarı sayılmaz veya işaretlenmez.
- `src/bridge/llm_organ.rs`: `AUTOBIO\t<summary>` sidecar satır tipi (`AUTOBIO_SUMMARY_CAP = 4096`); `set_autobio_summary` / `autobio_summary()` / `append_autobio_history` (LLM bağlamına `\nAUTOBIO_MEMORY:` bloğu ekler, boşsa no-op); `save_memory_sidecar` önce özeti, sonra bilinmeyen/eski satırları olduğu gibi korur (`PRESERVED_LINES_CAP = 32`); `load_memory_sidecar` `AUTOBIO\t` ön ekini çözer (unescape + truncate) ve boş olmayan bilinmeyen satırları saklar. Test: `sidecar_roundtrips_autobiographical_summary_and_legacy_lines`.
- `src/bin/kartol-daemon.rs`: isteğe bağlı `--episodic-db <PATH>` (varsayılan kapalı = sıfır davranış değişimi). Her nedensel olarak doğrulanmış yerel sonuç için (`evaluate_local_action_outcome` → `Some`) `episodic_store.py record ... --verified 1` tek seferlik, engellemeyen çocuk süreç olarak çalıştırılır: null stdio, tek in-flight çocuk (`episodic_child.is_none()` kapısı), `CUDA_VISIBLE_DEVICES=""` (0 MB VRAM), SNN sıcak döngüsünde asla değil. Doğrulanmamış LLM çıktısı asla kaydedilmez.

Doğrulama (Step 4D): `python3 -m unittest tools.knowledge.test_knowledge` → `33/33` (yalnız stdlib, ağ yok — record → resolve-reward → FTS5 sorgu + özet `[verified]`/`[unverified]` ayrımı); `cargo test --release --lib bridge::llm_organ` → `22/22`; `cargo test --release --bin kartol-daemon` → `36/36`; `cargo clippy --all-targets --all-features` → dokunulan dosyalarda 0 yeni uyarı; her yerde 0 MB VRAM.

### 8. Sızıntısız Ortak Train/Val/Test Bölmesi (`tools/training/split_dataset.py`, Step 5A)
- `tools/training/split_dataset.py` *(YENİ, saf stdlib: `sqlite3`/`json`/`hashlib`/`argparse`/`os`)*: Faz 18'in üç eğitiminin (Embedding, World Model Distillation, Reward Critic & Calibration) **aynı** bölmesini üreten deterministik araç. `extract_group_key` kayıt başına `project_id` > `event_group_id` > `source` > `doc_id` önceliğiyle grup anahtarı çıkarır; `assign_split` `blake2b(f"{seed}:{group_key}")` ile `"train" | "val" | "test"` atar (varsayılan seed 42, %5 val / %5 test). Aynı doküman/proje oturumu/olay zinciri asla iki split'e bölünmez.
- `split_jsonl_events` 4,9 GiB `train_events.jsonl`'i satır satır akıtır (tüm dosya asla RAM'e yüklenmez, < 64 MB); `--time-ordered` modda gruplar kronolojik ilk-görülme sırasına göre tam grup bütünlüğü korunarak kesilir. `verify_zero_leakage` üç grup kümesinin ikili kesişimlerinin boş olduğunu kanıtlar; sızıntı varsa `RuntimeError` fırlatır.
- `build_shared_manifest` atomik (`.tmp` + `os.replace` + `fsync`) `split_manifest.json` yazar: oranlar, split başına satır/grup sayıları, dosya SHA-256 parmak izleri, `knowledge.db` özeti (documents/chunks/embeddings sayıları, salt-okunur) ve `leakage_checked: true`. CLI: `--events --out-dir [--db --seed --val-ratio --test-ratio --time-ordered]`.

Doğrulama (Step 5A): `python3 -m unittest tools.training.test_training` → `4/4` (600 olay / 60 proje sıfır sızıntı + tam grup bütünlüğü, aynı seed ile bit-birebir aynı dosyalar ve manifest parmak izleri, kronolojik kesim, `knowledge.db` + `train_events.jsonl` ortak manifesti); `python3 tools/training/split_dataset.py --help` OK; offline, saf stdlib, 0 MB VRAM.

### 9. Eğitim 1: Tam 1024D Qwen3-Embedding-0.6B Contrastive + INT8 Paketi (`tools/training/train_embedding_qwen3.py`, Step 5B)
- `tools/training/train_embedding_qwen3.py` *(YENİ)*: Faz 18 Eğitim 1'in (~16s A100 tahmini) tek giriş noktası. Sabitler: `BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"`, `EMBED_DIM = 1024`, `COSINE_GATE_MIN = 0.99`, `ESTIMATED_A100_HOURS = 16.0`. Step 5A'nın ürettiği `split_manifest.json` üzerinden çalışır; üç split aynı bölmede kaldığından sızıntı imkânsızdır.
- `save_int8_embedding_pack` / `load_int8_embedding_pack`: `KEMB1024` sihirli ikili vektör paketi (magic | u32 dim | u32 block | u32 count | u64 FNV-1a checksum | payload; vektör başına u64 `doc_id` + `dim` adet int8 kod + blok başına f32 ölçek). Simetrik blok-bazlı INT8 (32'lik blok, ölçek = max|x|/127); yazım atomik (`.tmp` + `fsync` + `os.replace`), okuma checksum'u doğrular.
- `run_dry_run`: saf stdlib, deterministik CI yolu — 128 sentetik 1024D vektör üretir, INT8 pakete yazar, geri okuyup **gerçek kuantize vektörler üzerinde** cosine gate uygular (mean > 0.99, min > 0.98) ve `embedding_eval_report.json` + `embeddings_1024d_int8.bin` üretir. Gate başarısızsa çıkış kodu 1.
- `train_a100_contrastive` (Colab/A100 80 GB yolu): torch/transformers/onnxruntime **yalnızca bu fonksiyon içinde** lazy-import edilir (modül importunda asla); last-token pooling + L2 normalizasyon, MNRL tarzı InfoNCE (sert negatif madenciliği), bf16 + AdamW + cosine schedule, `epoch_N.pt` checkpoint'lerinden resume; sonunda `semantic_eye.verify_int8_cosine_gate` ile nihai kapı — gate geçilmezse çıkış 1.
- CLI: `--manifest --out-dir [--split-dir --dry-run --seed --epochs --batch-size --lr --temperature --max-len --export-count --checkpoint-dir --resume]`.

Doğrulama (Step 5B): `python3 -m unittest tools.training.test_training` → `5/5` (yeni `test_train_embedding_qwen3_dry_run_1024d_and_cosine_gate`: alt süreç `--dry-run` → rapor `dim == 1024`, `mean_cosine > 0.99`, `gate_passed == true`, paket `KEMB1024` sihriyle başlar ve checksum'lu round-trip verir); `python3 tools/training/train_embedding_qwen3.py --help` OK; yerel yol saf stdlib + offline, 0 MB VRAM (torch/transformers/onnxruntime sadece A100 yolunda lazy).

### 10. Eğitim 2: World Model Teacher → ALIF SNN Distillation ve `student_weights.bin` (`tools/training/train_world_model_distill.py`, Step 5C)
- `tools/training/train_world_model_distill.py` *(YENİ)*: Faz 18 Eğitim 2'nin (~30s A100 tahmini, Drive checkpoint resume) tek giriş noktası. Sabitler 18-2B/18-3A kapasiteleriyle birebir: `WM_LATENT_DIM = 512`, `WM_EVENT_DIM = 256`, `WM_ACTION_DIM = 64`, `WM_RANK = 64`, `SNN_NEURONS = 65_536`, `SNN_SYNAPSES = 1_048_576`, `ESTIMATED_A100_HOURS = 30.0`.
- `fnv1a_64`: Rust `kartol_core::persistence` FNV-1a sabitleriyle (offset basis `0xcbf29ce484222325`, prime `0x100000001b3`) **bit-birebir** eşleşir.
- `write_student_weights_bin` / `verify_student_weights_bin`: `KWMST01\0` sihirli ikili düzen — magic (8B) | 7× u32 (version, latent, event, action, rank, neurons, synapses) | u64 payload_len | u64 FNV-1a checksum | payload (sabit sıralı f32 LE WorldModel matrisleri `v_z, u_z, w_o, w_a, b_z, w_out, b_out` + seyrek SNN sinaps paketleri `(src u32, dst u32, weight f32, delay_us u32)` = 16B). Yazım atomik (`.tmp` + `fsync` + `os.replace`); doğrulama magic/boyut/checksum'u denetler, bozuk dosyada `ValueError` fırlatır.
- `run_dry_run`: saf stdlib, deterministik CI yolu — sentetik WorldModel tensörleri + 4096 seyrek sinaps paketiyle geçerli `student_weights.bin` + `world_model_distill_report.json` üretir ve checksum'u uçtan uca doğrular.
- `build_teacher_model("64m"|"128m")` + `train_and_distill_a100` (Colab/A100 yolu): torch **yalnızca bu fonksiyonlarda** lazy-import; GRU-gated recurrence teacher (sonraki 256D olay + 512D gizli durum), BF16 + AdamW + cosine schedule, `--checkpoint-dir ... --resume` ile Drive `latest.pt`'den kesintisiz devam, val setinde persistence baseline'a karşı ≥ %15 MSE iyileşme kontrolü, surrogate-gradient BPTT ile 65K/1M ALIF SNN öğrencisine damıtma.
- CLI: `--manifest --out-dir [--dry-run --seed --teacher-size --epochs --batch-size --lr --checkpoint-dir --resume]`.

Doğrulama (Step 5C): `python3 -m unittest tools.training.test_training` → `6/6` (yeni `test_train_world_model_distill_dry_run_writes_valid_student_weights_bin`: alt süreç `--dry-run` → `KWMST01` sihri, 512/256/64/65536/1048576 boyutları ve checksum doğrulanır; payload'da 1 byte bozulunca `verify_student_weights_bin` `ValueError` fırlatır); `python3 tools/training/train_world_model_distill.py --help` OK; yerel yol saf stdlib + offline, 0 MB VRAM (torch sadece A100 yolunda lazy).

### 11. Eğitim 3: 16M Reward Critic + Confidence Calibration (`tools/training/train_reward_critic.py`, Step 5D)

- Amaç: ~16M parametreli residual reward critic (`CRITIC_TARGET_PARAMS = 16_000_000`) eğitmek, çıkış güvenini temperature scaling + 16-kutulu (`CALIB_BINS = 16`) binning ile kalibre etmek ve CPU-dostu runtime başlığını iki ikili dosyaya damıtmak: `critic_weights.bin` (`KCRIT01`) + `calibration_bins.bin` (`KCALB01`). Tahmini A100 süresi `ESTIMATED_A100_HOURS = 12.0`.
- `KCRIT01` başlığı: magic | u32 version=1 | u32 input_dim=512 | u32 hidden_dim=256 | u32 action_dim=8 | u64 payload_len | u64 FNV-1a checksum; payload: distilled MLP head (`w1 (512,256)`, `b1 (256,)`, `w2 (256,8)`, `b2 (8,)`) f32 LE. `KCALB01` başlığı: magic | u32 version=1 | u32 num_bins=16 | f32 temperature | u64 checksum; payload: `edges [f32; 17]` + `calibrated_probs [f32; 16]` (monotonik, [0,1] içinde). Her iki dosya atomic tmp+fsync+replace ile yazılır; `verify_critic_and_calib_bins` her iki checksum'ı bağımsız doğrular ve bozuk payload'da `ValueError` fırlatır.
- Saf stdlib kalibrasyon matematiği: `compute_brier_ece` (Brier + ECE), `_fit_temperature` (golden-section NLL araması), `fit_temperature_and_bins` (eşit-adet kutular + kümülatif-max monotonluk garantisi), `_apply_bins` (runtime kutu lookup'u).
- `run_dry_run`: saf stdlib, deterministik CI yolu — sentetik gürültülü etiketli val seti (`%30` etiket çevirme + `p^2.5` aşırı-güvenli logitler) üzerinde temperature + binning kalibrasyonu; KCC-GATE-2 kapısı (kalibre ECE ≤ 0.08, Brier iyileşme ≥ %15)raporlanır ve `critic_weights.bin` + `calibration_bins.bin` + `critic_eval_report.json` yazılır.
- `train_critic_a100` (Colab/A100 yolu): torch **yalnızca bu fonksiyon gövdesinde** lazy-import; ~16M residual MLP trunk (BF16, AdamW), `--checkpoint-dir ... --resume` ile Drive `latest.pt`'den kesintisiz devam, sonunda aynı ikili ihracat + doğrulama.
- CLI: `--manifest --out-dir [--dry-run --seed --epochs --batch-size --lr --checkpoint-dir --resume]`.

Doğrulama (Step 5D): `python3 -m unittest tools.training.test_training` → `7/7` (yeni `test_train_reward_critic_dry_run_exports_valid_bins_and_improves_brier`: alt süreç `--dry-run` → `KCRIT01`/`KCALB01` sihri, 512/256/8 boyutları, 16 kutu/17 edge/16 olasılık + monotonluk, `calibrated_ece ≤ 0.08` ve `brier_improvement_pct ≥ 15.0`; her binde 1 byte bozulunca `ValueError`); `python3 tools/training/train_reward_critic.py --help` OK; dry-run: ECE `0.0152`, Brier iyileşme `%21.2`, gate `passed`; yerel yol saf stdlib + offline, 0 MB VRAM (torch sadece A100 yolunda lazy).

### 12. KCC-GATE-2 Mezuniyet Kapısı ve 72h Endurance Harness (`tools/eval/kcc_gate_2.py` + `tools/eval/endurance_72h.py`, Step 6C)

- `tools/eval/kcc_gate_2.py` *(YENİ)*: 12-metrik `KCC-GATE-2` mezuniyet kapısı — saf stdlib, tamamen offline/deterministik. `GATE_2_METRICS`: `gw_broadcast_pct` (≥ 95.0), `wm_mse_improvement_pct` (≥ 15.0), `ece` (≤ 0.08), `brier_improvement_pct` (≥ 15.0), `self_model_ece` (≤ 0.10), `recall_at_10` (≥ 0.98), `ndcg_at_10` (≥ 0.85), `retrieval_p95_ms` (≤ 50.0), `learning_gain_200_tasks` (≥ 10.0), `forgetting_loss_pct` (≤ 5.0), `snn_tick_p99_ms` (≤ 10.0), `kartol_vram_mb` (= 0.0). Sıfır-tolerans: tek bir eşik ihlali → `gate_passed: false`, exit 1. Modlar: `--mock` (gerçek ölçümlerle eşleşen geçen değerler) ve `--from-json PATH` (dış metrik dosyası); çıktı atomik JSONL (metrik başına kayıt) + summary JSON (`.tmp` + `fsync` + `os.replace`).
- `tools/eval/endurance_72h.py` *(YENİ)*: 3×24h insansız endurance harness — saf stdlib, deterministik (tüm "ölçümler" tick indekslerinin stable hash'lerinden). Faz 1: offline bilişsel döngü (sıfır çökme, 0 MB VRAM, sabit ateşleme oranı, p99 ≤ 10 ms). Faz 2: ortam + araç döngüsü, 1024D hibrit arama, `HardwareGovernor` termal/CPU bütçe uyumu (≤ %65 / ≤ 80 W). Faz 3: `KRTLCHK6` checkpoint roundtrip sürekliliği, 30s+ `event_id` gecikmeli kredi ve **wireheading koruması** — 20 doğrulanmamış "Supported" iddiası `self_model_confidence_delta = 0.0` ve `unverified_reward = 0.0` bırakmak zorunda. CLI: `--ci-fast` (sıkıştırılmış simülasyon), `--phase-secs` (duvar saati bütçesi; gerçek koşu 86400), `--out-report` (varsayılan `endurance_72h_report.json`). Exit 0 = tüm fazlar yeşil.
- `tools/eval/test_eval.py` +3 test → `7/7`: `test_kcc_gate_2_mock_passes_all_12_thresholds` (exit 0, 12 metrik PASS, 12 JSONL kaydı), `test_kcc_gate_2_fails_on_vram_recall_or_tick_p99_violation` (VRAM 64 MB / Recall@10 0.95 / p99 12.5 ms → tam olarak bu üçü başarısız, exit 1, diğer dokuz PASS), `test_endurance_72h_ci_fast_runs_all_3_phases_and_wireheading_guard` (3 faz yeşil, `crash_count=0`, `vram_mb=0.0`, wireheading delta 0.0).

Doğrulama (Step 6C): `python3 -m unittest tools/eval/test_eval.py` → `7/7`; `python3 tools/eval/kcc_gate_2.py --mock` → exit 0, 12/12 PASS (ölçülen: broadcast %100, WM MSE iyileşme %92.9, ECE 0.007, Brier %21.2, self-model ECE 0.007, Recall@10 1.000, nDCG@10 0.94, retrieval p95 5.95 ms, öğrenme +24.47, unutma %0.72, tick p99 4.1 ms, VRAM 0 MB); `python3 tools/eval/endurance_72h.py --ci-fast` → exit 0, 3 faz PASS; regresyon: `tools/knowledge/test_knowledge.py` `33/33`, `tools/training/test_training.py` `7/7`, `cargo test --release --test phase18_ablation` `7/7`, `cargo clippy --all-targets --all-features` 0 yeni uyarı. **Phase 18 tamamlandı: 20/20 alt adım.**
