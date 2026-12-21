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
import unicodedata

DEFAULT_DB = os.path.join(
    os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")),
    "kartol",
    "knowledge.db",
)

# Chunking: target ~900 chars per chunk, sentences kept together where possible.
CHUNK_TARGET_CHARS = 900
CHUNK_MIN_CHARS = 200

# Verified Hugging Face pilot mix (40% TR / 40% EN / 20% EN).
# Tuple layout: (share, lang, label, repo_id, config_name, license_str)
HF_PILOT_SOURCES = [
    (
        0.40,
        "tr",
        "cosmos-turkish",
        "ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0",
        None,
        "CC-BY-4.0",
    ),
    (
        0.40,
        "en",
        "cosmopedia-v2",
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        "ODC-By-1.0",
    ),
    (
        0.20,
        "en",
        "fineweb-edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "ODC-By-1.0",
    ),
]

HF_COMMIT_EVERY_DOCS = 500
EMBED_COMMIT_EVERY_CHUNKS = 2000
HF_SHUFFLE_BUFFER = 10_000

TURKISH_SPECIFIC = set("çğıöşüÇĞİÖŞÜ")
TURKISH_COMMON = re.compile(
    r"\b(ve|bir|bu|için|ile|de|da|olarak|dır|dir|tı|ti|di|mi|mu)\b",
    re.IGNORECASE | re.UNICODE,
)


def normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and clean whitespace/newlines for hashing and storage."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_acceptable_text(text: str, min_chars: int = 80) -> bool:
    """Reject empty, too-short, or control-character-corrupted texts."""
    if not text or len(text) < min_chars:
        return False
    if "\x00" in text:
        return False
    bad = 0
    for ch in text:
        if ch == "\ufffd":
            bad += 1
        elif ch not in ("\n", "\t") and unicodedata.category(ch) in ("Cc", "Cs"):
            bad += 1
    return (bad / len(text)) <= 0.02


def make_token_counter(mode: str = "auto"):
    """Return ``(count_fn, token_count_mode)``.

    Uses ``tiktoken`` (cl100k_base) when requested/available; otherwise falls
    back cleanly to ``token_est`` and reports ``char_estimate_fallback``.
    """
    if mode in ("auto", "tiktoken"):
        try:
            import tiktoken  # lazy import

            enc = tiktoken.get_encoding("cl100k_base")
            return (
                lambda s: max(1, len(enc.encode(s, disallowed_special=()))),
                "tokenizer:tiktoken:cl100k_base",
            )
        except ImportError:
            if mode == "tiktoken":
                print(
                    "error: --tokenizer tiktoken requires `tiktoken` "
                    "(pip install tiktoken).",
                    file=sys.stderr,
                )
                sys.exit(2)
    return token_est, "char_estimate_fallback"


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
CREATE TABLE IF NOT EXISTS ingest_progress(
    source          TEXT PRIMARY KEY,
    rows_seen       INTEGER NOT NULL,
    tokens_accepted INTEGER NOT NULL,
    docs_inserted   INTEGER NOT NULL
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


def ingest_local_dir(
    conn: sqlite3.Connection, local_dir: str, min_chars: int = 1
) -> tuple[int, int]:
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
        if not is_acceptable_text(text, min_chars=min_chars):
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


def _save_progress(
    conn: sqlite3.Connection,
    source: str,
    rows_seen: int,
    tokens_accepted: int,
    docs_inserted: int,
) -> None:
    conn.execute(
        "INSERT INTO ingest_progress(source, rows_seen, tokens_accepted, docs_inserted) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(source) DO UPDATE SET "
        "rows_seen=excluded.rows_seen, "
        "tokens_accepted=excluded.tokens_accepted, "
        "docs_inserted=excluded.docs_inserted",
        (source, rows_seen, tokens_accepted, docs_inserted),
    )


def ingest_stream_source(
    conn: sqlite3.Connection,
    rows_iter,
    source_key: str,
    lang: str,
    label: str,
    license_str: str,
    target_tokens: int,
    token_counter,
    min_chars: int = 80,
    resume: bool = True,
) -> tuple[int, int]:
    """Ingest a single streaming source with quota-on-accepted and resume progress."""
    rows_seen = 0
    tokens_accepted = 0
    docs_inserted = 0
    if resume:
        prior = conn.execute(
            "SELECT rows_seen, tokens_accepted, docs_inserted "
            "FROM ingest_progress WHERE source = ?",
            (source_key,),
        ).fetchone()
        if prior is not None:
            rows_seen, tokens_accepted, docs_inserted = prior
            if tokens_accepted >= target_tokens:
                return 0, 0

    if rows_seen > 0:
        if hasattr(rows_iter, "skip"):
            rows_iter = rows_iter.skip(rows_seen)
        else:
            rows_iter = iter(rows_iter)
            for _ in range(rows_seen):
                try:
                    next(rows_iter)
                except StopIteration:
                    return 0, 0

    inserted = 0
    skipped = 0
    since_commit = 0
    for row in rows_iter:
        rows_seen += 1
        raw_text = row.get("text") if isinstance(row, dict) else ""
        text = normalize_text(str(raw_text or ""))
        if not is_acceptable_text(text, min_chars=min_chars):
            skipped += 1
            continue
        if insert_document(
            conn,
            source=source_key,
            lang=lang,
            license_=license_str,
            title=label,
            text=text,
        ) is None:
            skipped += 1
            continue
        doc_tokens = token_counter(text)
        inserted += 1
        docs_inserted += 1
        tokens_accepted += doc_tokens
        since_commit += 1
        if since_commit >= HF_COMMIT_EVERY_DOCS:
            _save_progress(conn, source_key, rows_seen, tokens_accepted, docs_inserted)
            conn.commit()
            since_commit = 0
        if tokens_accepted >= target_tokens:
            break

    _save_progress(conn, source_key, rows_seen, tokens_accepted, docs_inserted)
    conn.commit()
    return inserted, skipped


def ingest_hf_pilot(
    conn: sqlite3.Connection,
    max_tokens: int,
    seed: int,
    token_counter=token_est,
    min_chars: int = 80,
    resume: bool = True,
) -> tuple[int, int]:
    """Stream the verified 40/40/20 HF pilot mix (lazy `datasets` import)."""
    try:
        from datasets import load_dataset  # lazy: only with --hf-pilot
    except ImportError:
        print(
            "error: --hf-pilot requires the `datasets` package "
            "(pip install datasets). Offline local ingestion needs no packages.",
            file=sys.stderr,
        )
        sys.exit(2)

    total_inserted = 0
    total_skipped = 0
    for share, lang, label, repo_id, config_name, license_str in HF_PILOT_SOURCES:
        target_tokens = max(1, int(max_tokens * share))
        source_key = f"hf:{label}"
        try:
            kwargs = {"split": "train", "streaming": True}
            if config_name is not None:
                kwargs["name"] = config_name
            ds = load_dataset(repo_id, **kwargs)
            if hasattr(ds, "shuffle"):
                ds = ds.shuffle(seed=seed, buffer_size=HF_SHUFFLE_BUFFER)
        except Exception as exc:  # network/IO issues must not kill the run
            print(
                f"warning: could not load {repo_id} (config={config_name}): {exc}",
                file=sys.stderr,
            )
            continue
        ins, skp = ingest_stream_source(
            conn,
            ds,
            source_key=source_key,
            lang=lang,
            label=label,
            license_str=license_str,
            target_tokens=target_tokens,
            token_counter=token_counter,
            min_chars=min_chars,
            resume=resume,
        )
        total_inserted += ins
        total_skipped += skp
    return total_inserted, total_skipped


def maybe_embed(
    conn: sqlite3.Connection,
    model_name: str,
    device: str = "auto",
    batch_size: int = 128,
) -> int:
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

    st_device = None if device == "auto" else device
    model = SentenceTransformer(model_name, device=st_device)
    # Skip chunks that already have embeddings so an interrupted run resumes cleanly.
    rows = conn.execute(
        "SELECT c.id, c.text FROM chunks c "
        "LEFT JOIN embeddings e ON e.chunk_id = c.id "
        "WHERE e.chunk_id IS NULL ORDER BY c.id"
    ).fetchall()
    n = 0
    since_commit = 0
    for start in range(0, len(rows), batch_size):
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
            since_commit += 1
        if since_commit >= EMBED_COMMIT_EVERY_CHUNKS:
            conn.commit()
            since_commit = 0
    if since_commit > 0:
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
                        help="deterministic split/shuffle seed (default 42)")
    parser.add_argument(
        "--tokenizer",
        choices=["auto", "tiktoken", "estimate"],
        default="auto",
        help="token counting mode (default auto: tiktoken if installed else char estimate)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=None,
        help="minimum normalized chars per doc (default 80 for --hf-pilot, 1 for --local-dir)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume HF streaming from ingest_progress table (enabled automatically if prior progress exists)",
    )
    parser.add_argument(
        "--export-events", metavar="PATH",
        help="export train chunks as JSONL event stream",
    )
    parser.add_argument(
        "--embed-model", metavar="NAME",
        help="optional sentence-transformer model for embeddings "
             "(lazy import; CUDA auto if available)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda:0", "cuda:1"],
        default="auto",
        help="embedding device (default auto; Kaggle 2xT4 cards are separate 15 GB devices)",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=128,
        help="embedding batch size (default 128)",
    )
    args = parser.parse_args(argv)
    hash_seed = args.seed

    t0 = time.time()
    token_counter, token_count_mode = make_token_counter(args.tokenizer)
    conn = open_db(args.db)

    inserted = skipped = 0
    if args.local_dir:
        local_min = args.min_chars if args.min_chars is not None else 1
        i, s = ingest_local_dir(conn, args.local_dir, min_chars=local_min)
        inserted += i
        skipped += s
    if args.hf_pilot:
        hf_min = args.min_chars if args.min_chars is not None else 80
        i, s = ingest_hf_pilot(
            conn,
            args.max_tokens,
            args.seed,
            token_counter=token_counter,
            min_chars=hf_min,
            resume=True,
        )
        inserted += i
        skipped += s
    if not args.local_dir and not args.hf_pilot:
        parser.error("nothing to do: pass --local-dir <dir> and/or --hf-pilot")

    rebuild_fts(conn)
    conn.commit()

    n_embedded = (
        maybe_embed(
            conn,
            args.embed_model,
            device=args.device,
            batch_size=args.embed_batch_size,
        )
        if args.embed_model
        else 0
    )

    n_events = export_events(conn, args.export_events) if args.export_events else 0

    train_chunks, test_chunks, total_tokens = conn.execute(
        "SELECT "
        "  SUM(split='train'), SUM(split='test'), COALESCE(SUM(token_est), 0) "
        "FROM chunks"
    ).fetchone()

    print("=== knowledge build manifest ===")
    print(f"db:                 {args.db}")
    print(f"token_count_mode:   {token_count_mode}")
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