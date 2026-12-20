# Pretraining & Knowledge — Phase 9

Phase 9 gives Kartol a **deterministic, offline-first knowledge and
pretraining pipeline** that runs identically on a laptop CPU, Kaggle 2xT4, or
Colab Pro — with zero impact on the pure-Rust SNN hot loop.

## 4-Stage Plan

| Stage | Scope | Status |
|-------|-------|--------|
| **1A** | Isolated Python sidecar: SQLite FTS5 knowledge builder (`tools/knowledge/`), stdlib-only query CLI, offline tests | ✅ Done (this doc) |
| **1B** | Read-only `search_knowledge` tool in `tool_broker` invoking the query CLI (zero new crates, 0 MB VRAM) | ✅ Done |
| **2** | Offline SNN pretraining on the exported `train_events.jsonl` stream | Planned |
| **3** | Live retrieval integration: daemon queries `knowledge.db` at cold-path only | Planned |
| **4** | Evaluation & ablation harness (retrieval quality, latency, VRAM budget) | Planned |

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
| `--embed-model` | — | sentence-transformer embeddings (lazy import) |

### Query CLI flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--db` | `~/.local/state/kartol/knowledge.db` | knowledge DB path |
| `--query` | required | search text (safely sanitized for FTS5, `LIKE` fallback) |
| `--limit` | `5` | top-K, clamped to `1..10` |
| `--max-chars` | `320` | max snippet length |

Output lines: `[1] (lang=tr, source=..., score=...) <snippet>`; an empty
result exits 0 with `no matching knowledge chunks`.

## Step 1B Usage — `search_knowledge` host tool

The daemon's `HostToolBroker` (`src/bridge/tool_broker.rs`) exposes a
read-only `search_knowledge` tool that shells out to the stdlib-only query
CLI with **direct argv** (no shell interpolation):

```text
python3 tools/knowledge/query_knowledge.py --db <path> --query <text> --limit <n>
```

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