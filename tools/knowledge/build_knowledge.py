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
  python3 tools/knowledge/build_knowledge.py --profile pro-curriculum \
      --max-tokens 80000000 --include-self-repo .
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

# Phase 17 Step 3A — license-clean pro-curriculum mix (65M-100M tokens on
# Kaggle 2xT4). Tuple layout: 7-tuples with a trailing schema_kind consumed
# by extract_row_text(); 6-tuples default to schema_kind "text".
# Shares sum to exactly 1.00.
PRO_CURRICULUM_SOURCES = [
    (
        0.28,
        "en",
        "fineweb-edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "ODC-By-1.0",
        "text",
    ),
    (
        0.24,
        "tr",
        "fineweb-2-tr",
        "HuggingFaceFW/fineweb-2",
        "tur_Latn",
        "ODC-By-1.0",
        "text",
    ),
    (
        0.16,
        "en",
        "numinamath-cot",
        "project-numina/NuminaMath-CoT",
        None,
        "Apache-2.0",
        "qa_cot",
    ),
    (
        0.12,
        "en",
        "finance-instruct-500k",
        "Josephgflowers/Finance-Instruct-500k",
        None,
        "Apache-2.0",
        "finqa",
    ),
    (
        0.10,
        "en",
        "sujet-finance-instruct",
        "sujet-ai/Sujet-Finance-Instruct-177k",
        None,
        "Apache-2.0",
        "finqa",
    ),
    (
        0.10,
        "en",
        "toucan-tool",
        "Agent-Ark/Toucan-1.5M",
        "SFT",
        "Apache-2.0",
        "messages",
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


def simhash64(text: str) -> int:
    """Stdlib-only 64-bit SimHash over lowercase 3-word shingles.

    Each shingle is hashed with blake2b (digest_size=8) and its bits vote
    +/-1 into a 64-bit sign vector; a bit is set when its vote is positive.
    """
    tokens = re.findall(r"\w+", text.lower())
    if not tokens:
        return 0
    shingles = (
        [" ".join(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
        or [" ".join(tokens)]
    )
    votes = [0] * 64
    for shingle in shingles:
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                votes[bit] += 1
            else:
                votes[bit] -= 1
    out = 0
    for bit in range(64):
        if votes[bit] > 0:
            out |= 1 << bit
    return out


def hamming_distance64(a: int, b: int) -> int:
    """Number of differing bits between two 64-bit hashes."""
    return (a ^ b).bit_count()


class NearDedupIndex:
    """Bounded stdlib-only near-duplicate index: 64-bit SimHash + 4x16-bit LSH bands.

    A document is a near-duplicate when any candidate sharing at least one
    16-bit band is within ``max_hamming`` bits. Memory stays bounded: once
    ``max_entries`` hashes are stored, all band buckets are cleared.
    """

    def __init__(self, max_hamming: int = 3, max_entries: int = 500_000):
        self.max_hamming = max_hamming
        self.max_entries = max_entries
        self._buckets: list[dict] = [{} for _ in range(4)]
        self._count = 0

    def _band(self, h: int, band: int) -> int:
        return (h >> (16 * band)) & 0xFFFF

    def is_duplicate(self, text: str) -> bool:
        """Return True when ``text`` is a near-duplicate of an indexed doc."""
        h = simhash64(text)
        if h == 0:
            return False
        candidates: set[int] = set()
        for band, bucket in enumerate(self._buckets):
            candidates.update(bucket.get(self._band(h, band), ()))
        for cand in candidates:
            if hamming_distance64(h, cand) <= self.max_hamming:
                return True
        self._count += 1
        if self._count > self.max_entries:
            for bucket in self._buckets:
                bucket.clear()
            self._count = 1
        for band, bucket in enumerate(self._buckets):
            bucket.setdefault(self._band(h, band), []).append(h)
        return False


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
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-65536;")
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
    token_counter=token_est,
    near_dedup: NearDedupIndex | None = None,
) -> int | None:
    """Insert a normalized document; returns doc id or None if duplicate.

    ``token_counter`` fills ``chunks.token_est`` with real token counts when
    a tokenizer is available (default ``token_est`` keeps existing callers
    compatible). ``near_dedup`` skips stdlib SimHash near-duplicates.
    """
    if near_dedup is not None and near_dedup.is_duplicate(text):
        return None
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
            (doc_id, idx, chunk, token_counter(chunk), split),
        )
    return doc_id


hash_seed: int = 42  # set from CLI in main(); module-level for simplicity


def _read_and_normalize_file(path: str) -> tuple[str, str, str]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = normalize_text(fh.read())
    return path, text, detect_lang(text)


def ingest_local_dir(
    conn: sqlite3.Connection,
    local_dir: str,
    min_chars: int = 1,
    workers: int = 1,
) -> tuple[int, int]:
    """Ingest .txt/.md files recursively in deterministic sorted order."""
    paths: list[str] = []
    for root, dirs, files in os.walk(local_dir):
        dirs.sort()
        for name in sorted(files):
            if name.lower().endswith((".txt", ".md")):
                paths.append(os.path.join(root, name))
    paths.sort()

    if workers > 1 and len(paths) >= 8:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            preprocessed = list(pool.map(_read_and_normalize_file, paths))
    else:
        preprocessed = [_read_and_normalize_file(p) for p in paths]

    inserted = 0
    skipped = 0
    for path, text, lang in preprocessed:
        if not is_acceptable_text(text, min_chars=min_chars):
            skipped += 1
            continue
        doc_id = insert_document(
            conn, source=path, lang=lang, license_="unknown",
            title=os.path.basename(path), text=text,
        )
        if doc_id is None:
            skipped += 1
        else:
            inserted += 1
    return inserted, skipped


def ingest_self_repo(
    conn: sqlite3.Connection,
    repo_root: str,
    token_counter=token_est,
    near_dedup: NearDedupIndex | None = None,
    min_chars: int = 1,
) -> tuple[int, int]:
    """Deterministically ingest the repo's own src/**/*.rs and docs/**/*.md.

    Skips ``target/`` and ``.git/`` directories; inserts with
    ``source="kartol-self:<relpath>"`` and ``license="MIT"`` (the repo's own
    license). Missing ``src/`` or ``docs/`` directories are skipped silently.
    """
    targets = [
        (os.path.join(repo_root, "src"), ".rs"),
        (os.path.join(repo_root, "docs"), ".md"),
    ]
    paths: list[tuple[str, str]] = []
    for base, suffix in targets:
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in ("target", ".git"))
            for name in sorted(files):
                if name.lower().endswith(suffix):
                    full = os.path.join(root, name)
                    rel = os.path.relpath(full, repo_root).replace(os.sep, "/")
                    paths.append((full, rel))
    paths.sort(key=lambda item: item[1])

    preprocessed = []
    for full, rel in paths:
        _path, text, lang = _read_and_normalize_file(full)
        preprocessed.append((rel, text, lang))

    inserted = 0
    skipped = 0
    for rel, text, lang in preprocessed:
        if not is_acceptable_text(text, min_chars=min_chars):
            skipped += 1
            continue
        doc_id = insert_document(
            conn,
            source=f"kartol-self:{rel}",
            lang=lang,
            license_="MIT",
            title=rel,
            text=text,
            token_counter=token_counter,
            near_dedup=near_dedup,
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


def _flatten_field(value) -> str:
    """Flatten an HF row field (str / list of strings) into plain text."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(str(v) for v in value if v is not None)
    return str(value)


def extract_row_text(row, schema_kind: str) -> str | None:
    """Extract normalized training text from one HF row for a schema kind.

    Supported kinds (see ``PRO_CURRICULUM_SOURCES``):
      * ``"text"``: ``text`` or ``content`` field (fineweb-style).
      * ``"qa_cot"``: ``problem``/``question`` + ``solution``/``answer``.
      * ``"finqa"``: flattened context + question + answer; also supports
        instruct columns (``system``, ``instruction``, ``user``,
        ``user_prompt``, ``input``, ``assistant``, ``output``, ``response``).
      * ``"messages"``: ``messages``/``conversations`` turn list, falling
        back to ``text`` or a flat instruct pair (``user``/``user_prompt``/
        ``instruction``/``prompt`` + ``assistant``/``output``/``response``).
    """
    if not isinstance(row, dict):
        return None
    if schema_kind == "qa_cot":
        problem = _flatten_field(row.get("problem") or row.get("question")).strip()
        solution = _flatten_field(row.get("solution") or row.get("answer")).strip()
        if not problem and not solution:
            return None
        return f"Problem:\n{problem}\n\nSolution:\n{solution}"
    if schema_kind == "finqa":
        parts: list[str] = []
        for key in ("pre_text", "context", "table", "post_text"):
            val = _flatten_field(row.get(key)).strip()
            if val:
                parts.append(val)
        system = _flatten_field(row.get("system")).strip()
        if system:
            parts.append(system)
        question = _flatten_field(row.get("question") or row.get("query")).strip()
        if question:
            parts.append(question)
        # Phase 18 Step 4A: instruct-style prompt columns (Finance-Instruct,
        # Sujet-Finance-Instruct) alongside the legacy finqa fields.
        for key in ("instruction", "user", "user_prompt", "input"):
            val = _flatten_field(row.get(key)).strip()
            if val:
                parts.append(val)
        answer = _flatten_field(row.get("answer") or row.get("final_answer")).strip()
        if answer:
            parts.append(answer)
        for key in ("assistant", "output", "response"):
            val = _flatten_field(row.get(key)).strip()
            if val:
                parts.append(val)
        return "\n".join(parts) if parts else None
    if schema_kind == "messages":
        turns = row.get("messages") or row.get("conversations") or []
        lines: list[str] = []
        if isinstance(turns, (list, tuple)):
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role") or turn.get("from") or "user"
                content = turn.get("content") or turn.get("value") or ""
                lines.append(f"{role}: {content}")
        if lines:
            return "\n".join(lines)
        text = row.get("text") or row.get("content")
        if text:
            return str(text)
        # Phase 18 Step 4A: flat instruct pairs (user/user_prompt/instruction/
        # prompt + assistant/output/response) when no turn list is present.
        user = ""
        for key in ("user", "user_prompt", "instruction", "prompt"):
            val = _flatten_field(row.get(key)).strip()
            if val:
                user = val
                break
        assistant = ""
        for key in ("assistant", "output", "response"):
            val = _flatten_field(row.get(key)).strip()
            if val:
                assistant = val
                break
        if user or assistant:
            return "\n".join(p for p in (user, assistant) if p)
        return None
    # Default: plain "text" schema.
    text = row.get("text")
    if text is None:
        text = row.get("content")
    if text is None:
        return None
    text = str(text)
    return text if text.strip() else None


def _normalize_source(src) -> tuple:
    """Normalize a 6-tuple or 7-tuple source into a 7-tuple with schema_kind."""
    share, lang, label, repo_id, config_name, license_str = src[:6]
    schema_kind = src[6] if len(src) > 6 else "text"
    return (share, lang, label, repo_id, config_name, license_str, schema_kind)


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
    schema_kind: str = "text",
    near_dedup: NearDedupIndex | None = None,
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
        raw_text = extract_row_text(row, schema_kind)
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
            token_counter=token_counter,
            near_dedup=near_dedup,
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


def ingest_hf_sources(
    conn: sqlite3.Connection,
    sources,
    max_tokens: int,
    seed: int,
    token_counter=token_est,
    min_chars: int = 80,
    resume: bool = True,
    shuffle_buffer: int = 0,
    workers: int = 1,
    near_dedup: NearDedupIndex | None = None,
) -> tuple[int, int]:
    """Stream a weighted source list (lazy `datasets` import).

    Sources are 6-tuples ``(share, lang, label, repo_id, config_name,
    license_str)`` (schema ``"text"``) or 7-tuples with a trailing
    ``schema_kind`` consumed by :func:`extract_row_text`.
    """
    sources = [_normalize_source(s) for s in sources]
    try:
        from datasets import load_dataset  # lazy: only with streaming profiles
    except ImportError:
        print(
            "error: HF streaming (--hf-pilot / --profile pro-curriculum) "
            "requires the `datasets` package (pip install datasets). "
            "Offline local ingestion needs no packages.",
            file=sys.stderr,
        )
        sys.exit(2)

    eff_shuffle = (
        min(HF_SHUFFLE_BUFFER, max(256, max_tokens // 25))
        if shuffle_buffer <= 0
        else shuffle_buffer
    )

    if workers <= 1:
        total_inserted = 0
        total_skipped = 0
        for share, lang, label, repo_id, config_name, license_str, schema_kind in sources:
            target_tokens = max(1, int(max_tokens * share))
            source_key = f"hf:{label}"
            try:
                kwargs = {"split": "train", "streaming": True}
                if config_name is not None:
                    kwargs["name"] = config_name
                ds = load_dataset(repo_id, **kwargs)
                if hasattr(ds, "shuffle"):
                    ds = ds.shuffle(seed=seed, buffer_size=eff_shuffle)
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
                schema_kind=schema_kind,
                near_dedup=near_dedup,
            )
            total_inserted += ins
            total_skipped += skp
        return total_inserted, total_skipped

    # Parallel HF streaming: 1 producer thread per source into bounded Queue(256)
    import queue
    import threading

    queues: list[queue.Queue] = [queue.Queue(maxsize=256) for _ in sources]
    stops: list[threading.Event] = [threading.Event() for _ in sources]

    def _produce(idx: int, repo_id: str, config_name: str | None, schema_kind: str) -> None:
        q = queues[idx]
        stop = stops[idx]
        try:
            kwargs = {"split": "train", "streaming": True}
            if config_name is not None:
                kwargs["name"] = config_name
            ds = load_dataset(repo_id, **kwargs)
            if hasattr(ds, "shuffle"):
                ds = ds.shuffle(seed=seed, buffer_size=eff_shuffle)
            for raw_idx, row in enumerate(ds):
                if stop.is_set():
                    break
                raw_text = extract_row_text(row, schema_kind) if isinstance(row, dict) else None
                if not isinstance(raw_text, str):
                    item = (raw_idx, None, 0)
                else:
                    clean = normalize_text(raw_text)
                    if not is_acceptable_text(clean, min_chars=min_chars):
                        item = (raw_idx, None, 0)
                    else:
                        item = (raw_idx, clean, token_counter(clean))
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            print(
                f"warning: could not load {repo_id} (config={config_name}): {exc}",
                file=sys.stderr,
            )
        finally:
            try:
                q.put(None, timeout=0.5)
            except queue.Full:
                pass

    threads = [
        threading.Thread(
            target=_produce,
            args=(i, s[3], s[4], s[6]),
            daemon=True,
        )
        for i, s in enumerate(sources)
    ]
    for t in threads:
        t.start()

    total_inserted = 0
    total_skipped = 0
    try:
        for idx, (share, lang, label, _, _, license_str, _schema_kind) in enumerate(sources):
            target_tokens = max(1, int(max_tokens * share))
            source_key = f"hf:{label}"
            q = queues[idx]

            def _iter_source():
                while True:
                    item = q.get()
                    if item is None:
                        break
                    yield item

            # Adapt _iter_source to ingest_stream_source by wrapping pre-normalized rows
            rows_seen = 0
            tokens_accepted = 0
            docs_inserted = 0
            if resume:
                row_prog = conn.execute(
                    "SELECT rows_seen, tokens_accepted, docs_inserted "
                    "FROM ingest_progress WHERE source = ?",
                    (source_key,),
                ).fetchone()
                if row_prog:
                    rows_seen, tokens_accepted, docs_inserted = row_prog
            if tokens_accepted >= target_tokens:
                stops[idx].set()
                continue

            ins = 0
            skp = 0
            for raw_idx, clean, doc_tokens in _iter_source():
                if raw_idx < rows_seen:
                    continue
                rows_seen = raw_idx + 1
                if clean is None:
                    skp += 1
                    continue
                doc_id = insert_document(
                    conn,
                    source=source_key,
                    lang=lang,
                    license_=license_str,
                    title=f"{label}_{raw_idx}",
                    text=clean,
                    token_counter=token_counter,
                    near_dedup=near_dedup,
                )
                if doc_id is None:
                    skp += 1
                else:
                    ins += 1
                    docs_inserted += 1
                    tokens_accepted += doc_tokens
                if (ins + skp) % 200 == 0:
                    _save_progress(conn, source_key, rows_seen, tokens_accepted, docs_inserted)
                    conn.commit()
                if tokens_accepted >= target_tokens:
                    break
            stops[idx].set()
            _save_progress(conn, source_key, rows_seen, tokens_accepted, docs_inserted)
            conn.commit()
            total_inserted += ins
            total_skipped += skp
    finally:
        for s in stops:
            s.set()
        for t in threads:
            t.join(timeout=2.0)
    return total_inserted, total_skipped


def ingest_hf_pilot(
    conn: sqlite3.Connection,
    max_tokens: int,
    seed: int,
    token_counter=token_est,
    min_chars: int = 80,
    resume: bool = True,
    shuffle_buffer: int = 0,
    workers: int = 1,
) -> tuple[int, int]:
    """Stream the verified 40/40/20 HF pilot mix (backward-compatible wrapper)."""
    return ingest_hf_sources(
        conn,
        HF_PILOT_SOURCES,
        max_tokens,
        seed,
        token_counter=token_counter,
        min_chars=min_chars,
        resume=resume,
        shuffle_buffer=shuffle_buffer,
        workers=workers,
    )


def maybe_embed(
    conn: sqlite3.Connection,
    model_name: str,
    device: str = "auto",
    batch_size: int = 128,
) -> int:
    """Populate embeddings table with a sentence-transformer model (lazy import)."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "error: --embed-model requires `sentence-transformers` and `torch` "
            "(pip install sentence-transformers torch).",
            file=sys.stderr,
        )
        sys.exit(2)

    # Skip chunks that already have embeddings so an interrupted run resumes cleanly.
    rows = conn.execute(
        "SELECT c.id, c.text FROM chunks c "
        "LEFT JOIN embeddings e ON e.chunk_id = c.id "
        "WHERE e.chunk_id IS NULL ORDER BY c.id"
    ).fetchall()
    if not rows:
        return 0

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_multi_gpu = (device == "cuda:all" or (device == "auto" and n_gpu >= 2)) and n_gpu >= 2

    model = None
    pool = None
    if use_multi_gpu:
        try:
            model = SentenceTransformer(model_name, device="cpu")
            if hasattr(model, "half"):
                model.half()
            target_devices = [f"cuda:{i}" for i in range(n_gpu)]
            pool = model.start_multi_process_pool(target_devices=target_devices)
        except Exception as exc:
            print(
                f"warning: multi-GPU pool failed ({exc}); falling back to cuda:0",
                file=sys.stderr,
            )
            pool = None
            use_multi_gpu = False

    if not use_multi_gpu:
        if device == "cuda:all":
            st_device = "cuda:0" if n_gpu >= 1 else "cpu"
        elif device == "auto":
            st_device = "cuda:0" if n_gpu >= 1 else "cpu"
        else:
            st_device = device
        model = SentenceTransformer(model_name, device=st_device)
        if st_device.startswith("cuda") and hasattr(model, "half"):
            model.half()

    n = 0
    macro_window = 4096
    try:
        for w_start in range(0, len(rows), macro_window):
            window = sorted(rows[w_start : w_start + macro_window], key=lambda r: len(r[1]))
            texts = [r[1] for r in window]
            if pool is not None:
                vecs = model.encode_multi_process(
                    texts,
                    pool,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                )
            else:
                vecs = model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            for (chunk_id, _), vec in zip(window, vecs):
                blob = struct.pack(f"<{len(vec)}f", *vec.tolist())
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings(chunk_id, dim, vec) "
                    "VALUES (?, ?, ?)",
                    (chunk_id, len(vec), blob),
                )
                n += 1
            conn.commit()
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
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
        help="stream fixed-seed 1M-token HF pilot mix (requires `datasets`; "
             "100%% backward-compatible alias for --profile hf-pilot)",
    )
    parser.add_argument(
        "--profile",
        choices=["hf-pilot", "pro-curriculum"],
        default="hf-pilot",
        help="source profile: hf-pilot (1M-token mix) or pro-curriculum "
             "(65M-100M tokens, near-dedup on by default)",
    )
    parser.add_argument("--max-tokens", type=int, default=1_000_000,
                        help="token budget for --hf-pilot / --profile "
                             "pro-curriculum (default 1000000)")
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
        choices=["auto", "cpu", "cuda:0", "cuda:1", "cuda:all"],
        default="auto",
        help="embedding device (default auto; cuda:all uses all visible GPUs)",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=128,
        help="embedding batch size (default 128)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU worker threads for preprocessing (0 = auto: min(8, cpu_count))",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=0,
        help="HF streaming shuffle buffer size (0 = adaptive: min(10000, max(256, max_tokens // 25)))",
    )
    parser.add_argument(
        "--include-self-repo",
        metavar="PATH",
        help="also ingest this repo's own src/**/*.rs and docs/**/*.md "
             "(license MIT)",
    )
    parser.add_argument(
        "--no-near-dedup",
        action="store_true",
        help="disable stdlib SimHash near-duplicate filtering in the "
             "pro-curriculum profile (exact SHA-256 dedup always stays on)",
    )
    args = parser.parse_args(argv)
    hash_seed = args.seed
    eff_workers = args.workers if args.workers > 0 else min(8, os.cpu_count() or 2)

    t0 = time.time()
    token_counter, token_count_mode = make_token_counter(args.tokenizer)
    conn = open_db(args.db)

    # --hf-pilot stays a 100%% backward-compatible alias: it always wins over
    # --profile so existing invocations behave exactly as before.
    profile = (
        "pro-curriculum"
        if args.profile == "pro-curriculum" and not args.hf_pilot
        else "hf-pilot"
    )

    inserted = skipped = 0
    if args.local_dir:
        local_min = args.min_chars if args.min_chars is not None else 1
        i, s = ingest_local_dir(
            conn, args.local_dir, min_chars=local_min, workers=eff_workers
        )
        inserted += i
        skipped += s
    near_dedup = None
    if profile == "pro-curriculum":
        near_dedup = None if args.no_near_dedup else NearDedupIndex()
        hf_min = args.min_chars if args.min_chars is not None else 80
        i, s = ingest_hf_sources(
            conn,
            PRO_CURRICULUM_SOURCES,
            args.max_tokens,
            args.seed,
            token_counter=token_counter,
            min_chars=hf_min,
            resume=True,
            shuffle_buffer=args.shuffle_buffer,
            workers=eff_workers,
            near_dedup=near_dedup,
        )
        inserted += i
        skipped += s
    elif args.hf_pilot:
        hf_min = args.min_chars if args.min_chars is not None else 80
        i, s = ingest_hf_pilot(
            conn,
            args.max_tokens,
            args.seed,
            token_counter=token_counter,
            min_chars=hf_min,
            resume=True,
            shuffle_buffer=args.shuffle_buffer,
            workers=eff_workers,
        )
        inserted += i
        skipped += s
    if args.include_self_repo:
        self_min = args.min_chars if args.min_chars is not None else 1
        i, s = ingest_self_repo(
            conn,
            args.include_self_repo,
            token_counter=token_counter,
            near_dedup=near_dedup,
            min_chars=self_min,
        )
        inserted += i
        skipped += s
    if not (
        args.local_dir
        or args.hf_pilot
        or profile == "pro-curriculum"
        or args.include_self_repo
    ):
        parser.error(
            "nothing to do: pass --local-dir <dir>, --hf-pilot, "
            "--profile pro-curriculum, and/or --include-self-repo <path>"
        )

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