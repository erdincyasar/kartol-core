#!/usr/bin/env python3
"""Phase 9 Step 1A — kartol knowledge builder.

Builds a SQLite FTS5 knowledge database (`knowledge.db`) plus an optional
deterministic `train_events.jsonl` event stream for offline SNN training.

Design goals:
  * Works identically on laptop CPU, Kaggle 2xT4, or Colab Pro.
  * Offline by default: `--local-dir` ingestion uses the Python stdlib only.
  * Heavyweight packages (`datasets`, `sentence_transformers`) are imported
    lazily ONLY when `--hf-pilot` / `--embed-model` are requested, so the
    live `kartol-daemon` never depends on them.

Usage examples:
  python3 tools/knowledge/build_knowledge.py --local-dir ./corpus
  python3 tools/knowledge/build_knowledge.py --hf-pilot --max-tokens 1000000 \
      --export-events train_events.jsonl
  python3 tools/knowledge/build_knowledge.py --local-dir ./corpus \
      --embed-model paraphrase-multilingual-MiniLM-L12-v2
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sqlite3
import struct
import sys
import time

DEFAULT_DB = os.path.join(
    os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")),
    "kartol",
    "knowledge.db",
)

# Chunking: target ~900 chars per chunk, sentences kept together where possible.
CHUNK_TARGET_CHARS = 900
CHUNK_MIN_CHARS = 200

# Fixed-seed 1M-token HF pilot mix (documented in
# docs/PRETRAINING_AND_KNOWLEDGE_PHASE9.md):
#   40% Turkish, 40% English (cosmopedia), 20% English (BabyLM).
HF_PILOT_SOURCES = [
    # (share, lang, source_label, hf_dataset_ids)
    (0.40, "tr", "cosmos-turkish", ["ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0"]),
    (0.40, "en", "HuggingFaceTB/cosmopedia", ["HuggingFaceTB/cosmopedia-v2", "HuggingFaceTB/cosmopedia"]),
    (0.20, "en", "fineweb-edu", ["HuggingFaceFW/fineweb-edu"]),
]

TURKISH_SPECIFIC = set("çğıöşüÇĞİÖŞÜ")
TURKISH_COMMON = re.compile(
    r"\b(ve|bir|bu|için|ile|de|da|olarak|dır|dir|tı|ti|di|mi|mu)\b",
    re.IGNORECASE | re.UNICODE,
)


def normalize_text(text: str) -> str:
    """Normalize whitespace/newlines for hashing and storage."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_lang(text: str) -> str:
    """Tiny deterministic TR/EN heuristic (no external deps)."""
    sample = text[:4000]
    if any(ch in TURKISH_SPECIFIC for ch in sample):
        return "tr"
    tr_hits = len(TURKISH_COMMON.findall(sample.lower()))
    return "tr" if tr_hits >= 5 else "en"


def chunk_text(text: str) -> list[str]:
    """Split into deterministic chunks of roughly CHUNK_TARGET_CHARS."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(para) > CHUNK_TARGET_CHARS * 2:
            # Long paragraph: split on sentence-ish boundaries.
            sentences = re.split(r"(?<=[.!?…])\s+", para)
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= CHUNK_TARGET_CHARS or not buf:
                    buf = f"{buf} {sent}".strip()
                else:
                    chunks.append(buf)
                    buf = sent
        elif len(buf) + len(para) + 2 <= CHUNK_TARGET_CHARS or not buf:
            buf = f"{buf}\n\n{para}".strip() if buf else para
        else:
            chunks.append(buf)
            buf = para
    if buf and (not chunks or len(buf) >= CHUNK_MIN_CHARS):
        chunks.append(buf)
    elif buf:
        chunks[-1] = f"{chunks[-1]}\n\n{buf}"
    return [c for c in chunks if c.strip()]


def split_for_doc(doc_key: str, seed: int) -> str:
    """Deterministic document-level 90/10 train/test split by hash + seed."""
    h = hashlib.sha256(f"{seed}:{doc_key}".encode("utf-8")).hexdigest()
    return "test" if int(h[:8], 16) % 10 == 0 else "train"


def token_est(text: str) -> int:
    """Rough token estimate (~4 chars/token), good enough for budgeting."""
    return max(1, len(text) // 4)


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
    id      INTEGER PRIMARY KEY,
    source  TEXT NOT NULL,
    lang    TEXT NOT NULL,
    license TEXT NOT NULL,
    sha256  TEXT UNIQUE NOT NULL,
    title   TEXT
);
CREATE TABLE IF NOT EXISTS chunks(
    id        INTEGER PRIMARY KEY,
    doc_id    INTEGER NOT NULL,
    chunk_idx INTEGER NOT NULL,
    text      TEXT NOT NULL,
    token_est INTEGER NOT NULL,
    split     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS embeddings(
    chunk_id INTEGER PRIMARY KEY,
    dim      INTEGER NOT NULL,
    vec      BLOB NOT NULL
);
"""

FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
    "text, content='chunks', content_rowid='id', tokenize='unicode61');"
)


def open_db(db_path: str) -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.execute(FTS_SCHEMA)
    return conn


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")


def insert_document(
    conn: sqlite3.Connection,
    source: str,
    lang: str,
    license_: str,
    title: str | None,
    text: str,
) -> int | None:
    """Insert a normalized document; returns doc id or None if duplicate."""
    digest = sha256_of(text)
    cur = conn.execute(
        "INSERT OR IGNORE INTO documents(source, lang, license, sha256, title) "
        "VALUES (?, ?, ?, ?, ?)",
        (source, lang, license_, digest, title),
    )
    if cur.rowcount == 0:
        return None
    doc_id = cur.lastrowid
    split = split_for_doc(source + "\x00" + digest, hash_seed)
    for idx, chunk in enumerate(chunk_text(text)):
        conn.execute(
            "INSERT INTO chunks(doc_id, chunk_idx, text, token_est, split) "
            "VALUES (?, ?, ?, ?, ?)",
            (doc_id, idx, chunk, token_est(chunk), split),
        )
    return doc_id


hash_seed: int = 42  # set from CLI in main(); module-level for simplicity


def ingest_local_dir(conn: sqlite3.Connection, local_dir: str) -> tuple[int, int]:
    """Ingest .txt/.md files recursively in deterministic sorted order."""
    paths: list[str] = []
    for root, dirs, files in os.walk(local_dir):
        dirs.sort()
        for name in sorted(files):
            if name.lower().endswith((".txt", ".md")):
                paths.append(os.path.join(root, name))
    paths.sort()

    inserted = 0
    skipped = 0
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = normalize_text(fh.read())
        if not text:
            skipped += 1
            continue
        doc_id = insert_document(
            conn, source=path, lang=detect_lang(text), license_="unknown",
            title=os.path.basename(path), text=text,
        )
        if doc_id is None:
            skipped += 1
        else:
            inserted += 1
    return inserted, skipped


def ingest_hf_pilot(
    conn: sqlite3.Connection, max_tokens: int, seed: int
) -> tuple[int, int]:
    """Stream the fixed-seed 1M-token HF pilot mix (lazy `datasets` import)."""
    try:
        from datasets import load_dataset  # lazy: only with --hf-pilot
    except ImportError:
        print(
            "error: --hf-pilot requires the `datasets` package "
            "(pip install datasets). Offline local ingestion needs no packages.",
            file=sys.stderr,
        )
        sys.exit(2)

    inserted = 0
    skipped = 0
    since_commit = 0
    commit_every = 250
    for share, lang, label, dataset_ids in HF_PILOT_SOURCES:
        target_chars = int(max_tokens * 4 * share)
        got_chars = 0
        for ds_id in dataset_ids:
            if got_chars >= target_chars:
                break
            try:
                ds = load_dataset(ds_id, split="train", streaming=True)
            except Exception as exc:  # network/IO issues must not kill the run
                print(f"warning: could not load {ds_id}: {exc}", file=sys.stderr)
                continue
            for row in ds:
                text = row.get("text") or ""
                text = normalize_text(str(text))
                if not text:
                    continue
                if insert_document(
                    conn, source=f"hf:{label}", lang=lang, license_="see-dataset",
                    title=label, text=text,
                ) is None:
                    skipped += 1
                else:
                    inserted += 1
                    since_commit += 1
                    if since_commit >= commit_every:
                        conn.commit()
                        since_commit = 0
                got_chars += len(text)
                if got_chars >= target_chars:
                    break
        if since_commit > 0:
            conn.commit()
            since_commit = 0
    return inserted, skipped


def maybe_embed(conn: sqlite3.Connection, model_name: str) -> int:
    """Populate embeddings table with a sentence-transformer model (lazy import)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "error: --embed-model requires `sentence-transformers` "
            "(pip install sentence-transformers).",
            file=sys.stderr,
        )
        sys.exit(2)

    model = SentenceTransformer(model_name)  # CUDA automatically if available
    # Skip chunks that already have embeddings so an interrupted run resumes cleanly.
    rows = conn.execute(
        "SELECT c.id, c.text FROM chunks c "
        "LEFT JOIN embeddings e ON e.chunk_id = c.id "
        "WHERE e.chunk_id IS NULL ORDER BY c.id"
    ).fetchall()
    n = 0
    batch_size = 64
    commit_every_batches = 8
    for b_idx, start in enumerate(range(0, len(rows), batch_size), start=1):
        batch = rows[start : start + batch_size]
        vecs = model.encode(
            [r[1] for r in batch],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for (chunk_id, _), vec in zip(batch, vecs):
            blob = struct.pack(f"<{len(vec)}f", *vec.tolist())
            conn.execute(
                "INSERT OR REPLACE INTO embeddings(chunk_id, dim, vec) "
                "VALUES (?, ?, ?)",
                (chunk_id, len(vec), blob),
            )
            n += 1
        if b_idx % commit_every_batches == 0:
            conn.commit()
    if n:
        conn.commit()
    return n


def export_events(conn: sqlite3.Connection, path: str) -> int:
    """Export train chunks as deterministic JSONL for kartol-train."""
    import json

    rows = conn.execute(
        "SELECT c.id, d.source, d.lang, c.chunk_idx, c.text "
        "FROM chunks c JOIN documents d ON d.id = c.doc_id "
        "WHERE c.split = 'train' ORDER BY c.id"
    ).fetchall()
    emb = {
        cid: blob
        for cid, blob in conn.execute("SELECT chunk_id, vec FROM embeddings")
    }
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        for chunk_id, source, lang, chunk_idx, text in rows:
            event = {
                "doc_id": chunk_id,
                "chunk_idx": chunk_idx,
                "lang": lang,
                "source": source,
                "text": text,
            }
            if chunk_id in emb:
                dim = len(emb[chunk_id]) // 4
                event["embedding"] = list(
                    struct.unpack(f"<{dim}f", emb[chunk_id])
                )
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    global hash_seed
    parser = argparse.ArgumentParser(
        description="Build the kartol SQLite FTS5 knowledge database."
    )
    parser.add_argument("--db", default=DEFAULT_DB, help="output DB path")
    parser.add_argument(
        "--local-dir",
        help="ingest .txt/.md files recursively from this directory (stdlib only)",
    )
    parser.add_argument(
        "--hf-pilot",
        action="store_true",
        help="stream fixed-seed 1M-token HF pilot mix (requires `datasets`)",
    )
    parser.add_argument("--max-tokens", type=int, default=1_000_000,
                        help="token budget for --hf-pilot (default 1000000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="deterministic split seed (default 42)")
    parser.add_argument(
        "--export-events", metavar="PATH",
        help="export train chunks as JSONL event stream",
    )
    parser.add_argument(
        "--embed-model", metavar="NAME",
        help="optional sentence-transformer model for embeddings "
             "(lazy import; CUDA auto if available)",
    )
    args = parser.parse_args(argv)
    hash_seed = args.seed

    t0 = time.time()
    conn = open_db(args.db)

    inserted = skipped = 0
    if args.local_dir:
        i, s = ingest_local_dir(conn, args.local_dir)
        inserted += i
        skipped += s
    if args.hf_pilot:
        i, s = ingest_hf_pilot(conn, args.max_tokens, args.seed)
        inserted += i
        skipped += s
    if not args.local_dir and not args.hf_pilot:
        parser.error("nothing to do: pass --local-dir <dir> and/or --hf-pilot")

    rebuild_fts(conn)
    conn.commit()

    n_embedded = maybe_embed(conn, args.embed_model) if args.embed_model else 0
    if n_embedded:
        conn.commit()

    n_events = export_events(conn, args.export_events) if args.export_events else 0

    train_chunks, test_chunks, total_tokens = conn.execute(
        "SELECT "
        "  SUM(split='train'), SUM(split='test'), COALESCE(SUM(token_est), 0) "
        "FROM chunks"
    ).fetchone()

    print("=== knowledge build manifest ===")
    print(f"db:                 {args.db}")
    print(f"docs inserted:      {inserted}")
    print(f"dedup skipped:      {skipped}")
    print(f"train chunks:       {train_chunks or 0}")
    print(f"test chunks:        {test_chunks or 0}")
    print(f"est. tokens total:  {total_tokens}")
    print(f"embeddings written: {n_embedded}")
    if args.export_events:
        print(f"events exported:     {n_events} -> {args.export_events}")
    print(f"elapsed seconds:    {time.time() - t0:.2f}")

    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())