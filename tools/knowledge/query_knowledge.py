#!/usr/bin/env python3
"""Phase 9 Step 1C — kartol knowledge query CLI (stdlib only).

Fast, read-only HYBRID search over `knowledge.db`:
  * FTS5 BM25 lexical ranking (zero-dependency default), and
  * 384D semantic cosine ranking over the `embeddings` table,
combined with Reciprocal Rank Fusion (RRF) whenever a query vector is
available (via `--query-vec-json` or `--embed-model`).

Uses ONLY the Python standard library (`sqlite3`, `struct`, `math`,
`argparse`, `json`, `sys`, `os`, `re`) so the live `kartol-daemon` never
depends on heavyweight Python ML packages. `sentence_transformers` is
lazy-imported ONLY when `--embed-model` is explicitly passed AND
`--query-vec-json` is absent. 0 MB VRAM, no external packages required at
query time.

Optional filters: `--lang <code>` (documents.lang equality) and
`--source <substr>` (documents.source substring match).

Output format (compact plain text lines):
    [1] (lang=tr, source=..., score=...) <snippet>

Exit code is always 0 for a successful query; an empty result prints
"no matching knowledge chunks".
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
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

# Keep only Unicode word tokens; strips FTS5 operators and punctuation that
# would otherwise cause sqlite3.OperationalError syntax errors.
_TOKEN_RE = re.compile(r"\w{1,64}", re.UNICODE)

# Reciprocal Rank Fusion constants: rrf_score(id) = sum(1 / (RRF_K + rank))
# across the active ranked lists; each list contributes its top CANDIDATE_K.
RRF_K = 60.0
CANDIDATE_K = 25


def sanitize_query(raw: str) -> list[str]:
    """Extract clean search terms from arbitrary user input."""
    tokens = _TOKEN_RE.findall(raw)
    # Drop very short tokens (noise) but keep everything else.
    return [t for t in tokens if len(t) >= 1][:32]


def _filter_sql(lang: str | None, source: str | None) -> tuple[str, list]:
    """SQL WHERE fragment + params for optional lang/source filters."""
    clauses: list[str] = []
    params: list = []
    if lang:
        clauses.append("d.lang = ?")
        params.append(lang)
    if source:
        clauses.append("d.source LIKE ?")
        params.append(f"%{source}%")
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def fts_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    max_chars: int,
    lang: str | None = None,
    source: str | None = None,
):
    """FTS5 BM25 search; falls back to LIKE on syntax error or empty result."""
    terms = sanitize_query(query)
    filt, params = _filter_sql(lang, source)
    if terms:
        fts_expr = " ".join(terms)
        try:
            rows = conn.execute(
                "SELECT c.id, d.lang, d.source, "
                "       bm25(chunks_fts) AS score, c.text "
                "FROM chunks_fts f "
                "JOIN chunks c ON c.id = f.rowid "
                "JOIN documents d ON d.id = c.doc_id "
                "WHERE chunks_fts MATCH ?" + filt + " "
                "ORDER BY score LIMIT ?",
                (fts_expr, *params, limit),
            ).fetchall()
            if rows:
                return rows
        except sqlite3.OperationalError:
            pass  # fall through to LIKE

    # LIKE fallback (also used when FTS yields nothing).
    if not terms:
        return []
    like = "%" + "%".join(terms[:4]) + "%"
    return conn.execute(
        "SELECT c.id, d.lang, d.source, 0.0 AS score, c.text "
        "FROM chunks c JOIN documents d ON d.id = c.doc_id "
        "WHERE c.text LIKE ?" + filt + " LIMIT ?",
        (like, *params, limit),
    ).fetchall()


def has_embeddings(conn: sqlite3.Connection) -> bool:
    """True when the `embeddings` table exists AND holds at least one vector."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name='embeddings' LIMIT 1"
    ).fetchone()
    if row is None:
        return False
    try:
        return conn.execute("SELECT 1 FROM embeddings LIMIT 1").fetchone() is not None
    except sqlite3.OperationalError:
        return False


def semantic_search(
    conn: sqlite3.Connection,
    qvec: list[float],
    limit: int,
    lang: str | None = None,
    source: str | None = None,
):
    """Rank chunks by pure-stdlib cosine similarity to the query vector.

    Vectors are little-endian f32 blobs (`struct.unpack(f"<{dim}f", blob)`)
    written by build_knowledge.py `--embed-model`. Rows whose dim does not
    match the query vector (different model) are skipped.
    """
    filt, params = _filter_sql(lang, source)
    rows = conn.execute(
        "SELECT e.chunk_id, e.dim, e.vec, d.lang, d.source, c.text "
        "FROM embeddings e "
        "JOIN chunks c ON c.id = e.chunk_id "
        "JOIN documents d ON d.id = c.doc_id" + filt,
        tuple(params),
    ).fetchall()

    q_norm = math.sqrt(sum(a * a for a in qvec))
    if q_norm == 0.0:
        return []

    scored = []
    for chunk_id, dim, blob, doc_lang, doc_source, text in rows:
        if dim != len(qvec) or len(blob) != dim * 4:
            continue  # vector from a different embedding model: skip
        vec = struct.unpack(f"<{dim}f", blob)
        dot = sum(a * b for a, b in zip(qvec, vec))
        v_norm = math.sqrt(sum(b * b for b in vec))
        if v_norm == 0.0:
            continue
        scored.append((dot / (q_norm * v_norm), chunk_id, doc_lang, doc_source, text))

    scored.sort(key=lambda r: r[0], reverse=True)
    return [
        (chunk_id, doc_lang, doc_source, cos, text)
        for cos, chunk_id, doc_lang, doc_source, text in scored[:limit]
    ]


def embed_query(
    model_name: str, query: str, device: str = "cpu"
) -> list[float] | None:
    """Embed the query with a sentence-transformer model (lazy import ONLY
    when explicitly requested). Returns None on missing package or model
    load failure so the CLI degrades gracefully to FTS5-only search.

    0 MB VRAM guarantee: when `device == "cpu"`, `CUDA_VISIBLE_DEVICES` is
    cleared BEFORE the lazy import so sentence-transformers can never
    allocate GPU memory, regardless of host hardware."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        from sentence_transformers import SentenceTransformer  # lazy import

        model = SentenceTransformer(
            model_name, device=None if device == "auto" else device
        )
        vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        return [float(x) for x in vec[0]]
    except Exception as exc:  # missing package OR offline model load error
        print(
            f"warning: --embed-model could not load '{model_name}' ({exc}); "
            "falling back to FTS5-only search.",
            file=sys.stderr,
        )
        return None


def embed_query_onnx(onnx_model: str, query: str) -> list[float] | None:
    """Phase 18 Step 4B — embed the query with the exported ONNX semantic
    eye (Qwen3-Embedding-0.6B, 1024-D) via CPUExecutionProvider only.

    Lazy-imports `semantic_eye.CpuOnnxEmbedder` from the same directory and
    clears `CUDA_VISIBLE_DEVICES` BEFORE any heavy import so the 0 MB VRAM
    rule holds. Returns None on any failure (missing onnxruntime, missing
    model file, load error) so the CLI degrades gracefully to FTS5-only
    search."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from semantic_eye import CpuOnnxEmbedder  # lazy import

        embedder = CpuOnnxEmbedder(onnx_model)
        return embedder.embed(query)
    except Exception as exc:  # missing package OR model load error
        print(
            f"warning: --onnx-model could not load '{onnx_model}' ({exc}); "
            "falling back to FTS5-only search.",
            file=sys.stderr,
        )
        return None


def rrf_fuse(ranked_lists: list[list[tuple]]) -> list[tuple]:
    """Reciprocal Rank Fusion across ranked lists.

    rrf_score(id) = sum(1.0 / (60.0 + rank)) over the lists in which the
    chunk appears (rank is 1-based within each list). Ties keep first-seen
    order via a stable sort on descending score.
    """
    scores: dict[int, float] = {}
    meta: dict[int, tuple] = {}
    for rows in ranked_lists:
        for rank, row in enumerate(rows, 1):
            cid = row[0]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            meta[cid] = row
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [meta[cid] for cid, _ in ordered]


def format_snippet(text: str, max_chars: int) -> str:
    flat = " ".join(text.split())
    if len(flat) > max_chars:
        flat = flat[: max_chars - 1].rstrip() + "…"
    return flat


def dynamic_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    lang: str | None = None,
    now: int | None = None,
):
    """Phase 17 Step 2B — search ACTIVE rows of the writable dynamic DB.

    Active = not superseded and not expired. Returns tuples
    `(id, lang, source, score, text, created_at, ttl_secs, confidence)`
    ranked by FTS5 BM25 with a LIKE fallback (same `sanitize_query` rules).
    """
    now = int(time.time()) if now is None else int(now)
    terms = sanitize_query(query)
    if not terms:
        return []
    filt = " AND lang = ?" if lang else ""
    params: list = [lang] if lang else []
    active = "e.superseded_by IS NULL AND (e.created_at + e.ttl_secs) > ?"
    fts_expr = " ".join(terms)
    try:
        rows = conn.execute(
            "SELECT e.id, e.lang, e.source, bm25(dynamic_fts) AS score, e.text, "
            "       e.created_at, e.ttl_secs, e.confidence "
            "FROM dynamic_fts f "
            "JOIN dynamic_entries e ON e.id = f.rowid "
            "WHERE dynamic_fts MATCH ? AND " + active + filt + " "
            "ORDER BY score LIMIT ?",
            (fts_expr, now, *params, limit),
        ).fetchall()
        if rows:
            return rows
    except sqlite3.OperationalError:
        pass  # fall through to LIKE
    like = "%" + "%".join(terms[:4]) + "%"
    return conn.execute(
        "SELECT e.id, e.lang, e.source, 0.0 AS score, e.text, "
        "       e.created_at, e.ttl_secs, e.confidence "
        "FROM dynamic_entries e "
        "WHERE " + active + " AND e.text LIKE ?" + filt + " LIMIT ?",
        (now, like, *params, limit),
    ).fetchall()


def parse_query_vec(raw: str) -> list[float] | None:
    """Parse `--query-vec-json`; None when malformed (caller degrades to FTS)."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        print("error: --query-vec-json is not valid JSON", file=sys.stderr)
        return None
    if not isinstance(parsed, list) or not parsed or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in parsed
    ):
        print(
            "error: --query-vec-json must be a non-empty JSON array of numbers",
            file=sys.stderr,
        )
        return None
    return [float(x) for x in parsed]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only hybrid (FTS5 BM25 + 384D cosine RRF) query CLI "
        "for the kartol knowledge DB."
    )
    parser.add_argument("--db", default=DEFAULT_DB, help="knowledge DB path")
    parser.add_argument("--dynamic-db", metavar="PATH",
                        help="optional writable dynamic knowledge DB "
                             "(Phase 17 Step 2B); active rows are tagged "
                             "[DİNAMİK ...] next to [ÇEKİRDEK] core rows")
    parser.add_argument("--query", required=True, help="search query text")
    parser.add_argument("--limit", type=int, default=5,
                        help="top-K results (default 5, clamped 1..10)")
    parser.add_argument("--max-chars", type=int, default=320,
                        help="max snippet characters (default 320)")
    parser.add_argument("--lang", metavar="CODE",
                        help="optional filter: only chunks whose document "
                             "language equals this code (e.g. tr, en)")
    parser.add_argument("--source", metavar="SUBSTR",
                        help="optional filter: substring match on "
                             "documents.source")
    parser.add_argument("--query-vec-json", metavar="JSON",
                        help="precomputed query embedding as a JSON array of "
                             "floats (deterministic testing / sidecar calls "
                             "without loading a model)")
    parser.add_argument("--onnx-model", metavar="PATH",
                        help="Phase 18 Step 4B: exported ONNX semantic eye "
                             "(Qwen3-Embedding-0.6B, 1024-D) used to embed "
                             "the query on CPU only; ignored when "
                             "--query-vec-json is given")
    parser.add_argument("--embed-dim", type=int, default=1024, metavar="INT",
                        help="expected query embedding dimension (default "
                             "1024; legacy 384 also supported). DB rows with "
                             "a different dim are skipped safely.")
    parser.add_argument("--embed-model", metavar="NAME",
                        help="sentence-transformer model used to embed the "
                             "query (lazy import; ignored when "
                             "--query-vec-json is given)")
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu",
                        help="device for --embed-model inference (default "
                             "'cpu' for the 0 MB VRAM rule; 'auto' allows "
                             "host GPU selection)")
    args = parser.parse_args(argv)

    limit = max(1, min(10, args.limit))
    max_chars = max(40, min(2000, args.max_chars))

    dyn_path = args.dynamic_db
    if dyn_path is not None and not os.path.exists(dyn_path):
        dyn_path = None  # absent dynamic DB simply contributes no rows

    if not os.path.exists(args.db) and dyn_path is None:
        print(f"knowledge base not initialized at {args.db}")
        return 0

    # Resolve the query vector: explicit JSON first; model embedding only as
    # an explicit opt-in (lazy import happens inside embed_query).
    qvec: list[float] | None = None
    if args.query_vec_json is not None:
        qvec = parse_query_vec(args.query_vec_json)
    elif args.onnx_model is not None:
        qvec = embed_query_onnx(args.onnx_model, args.query)
    elif args.embed_model is not None:
        qvec = embed_query(args.embed_model, args.query, device=args.device)

    # Phase 18 Step 4B: dim guard — a MODEL-derived query vector whose width
    # disagrees with --embed-dim cannot match DB rows of the target model;
    # drop it so the CLI degrades to FTS5 instead of silently returning
    # nothing semantic. Explicit --query-vec-json vectors are trusted as-is
    # (deterministic testing / sidecar callers; semantic_search already
    # skips dim-mismatched rows safely).
    if (
        qvec is not None
        and args.query_vec_json is None
        and len(qvec) != args.embed_dim
    ):
        print(
            f"warning: query vector dim {len(qvec)} != --embed-dim "
            f"{args.embed_dim}; falling back to FTS5-only search.",
            file=sys.stderr,
        )
        qvec = None

    rows: list = []
    if os.path.exists(args.db):
        conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        try:
            if qvec is not None and has_embeddings(conn):
                # Hybrid mode: fuse FTS5 BM25 top-K and semantic cosine top-K
                # with Reciprocal Rank Fusion.
                lexical = fts_search(
                    conn, args.query, CANDIDATE_K, max_chars, args.lang, args.source
                )
                semantic = semantic_search(
                    conn, qvec, CANDIDATE_K, args.lang, args.source
                )
                rows = rrf_fuse([lexical, semantic])[:limit]
            else:
                # Zero-dependency fallback: pure FTS5 BM25 (+ LIKE fallback),
                # with --lang / --source filters applied.
                rows = fts_search(
                    conn, args.query, limit, max_chars, args.lang, args.source
                )
        finally:
            conn.close()

    # Phase 17 Step 2B — unified search: append active dynamic entries after
    # the core list, each capped at --limit, numbered sequentially. The
    # dynamic DB is opened strictly read-only (`?mode=ro`).
    dyn_rows: list = []
    if dyn_path is not None:
        try:
            dconn = sqlite3.connect(f"file:{dyn_path}?mode=ro", uri=True)
        except sqlite3.Error:
            dconn = None
        if dconn is not None:
            try:
                dyn_rows = dynamic_search(dconn, args.query, limit, args.lang)
            except sqlite3.OperationalError:
                dyn_rows = []  # dynamic DB without the 2B schema: skip
            finally:
                dconn.close()

    if not rows and not dyn_rows:
        print("no matching knowledge chunks")
        return 0

    # Enforce overall `--limit` across merged core + dynamic results while
    # reserving space for both sources whenever both match.
    if rows and dyn_rows:
        dyn_cap = min(len(dyn_rows), max(1, limit // 2))
        core_cap = min(len(rows), limit - dyn_cap)
        dyn_cap = min(len(dyn_rows), limit - core_cap)
        rows = rows[:core_cap]
        dyn_rows = dyn_rows[:dyn_cap]
    else:
        rows = rows[:limit]
        dyn_rows = dyn_rows[:limit]

    now_epoch = int(time.time())
    idx = 0
    for (_cid, lang, source, score, text) in rows:
        idx += 1
        snippet = format_snippet(text, max_chars)
        print(f"[{idx}] [ÇEKİRDEK] (lang={lang}, source={source}, score={score:.4f}) {snippet}")
    for (eid, dlang, source, score, text, created_at, ttl, conf) in dyn_rows:
        idx += 1
        day = datetime.fromtimestamp(created_at, tz=timezone.utc).strftime("%Y-%m-%d")
        rem = max(0, created_at + ttl - now_epoch)
        snippet = format_snippet(text, max_chars)
        print(
            f"[{idx}] [DİNAMİK · {day} · TTL={rem}s · güven={conf:.2f}] "
            f"(lang={dlang}, source={source}, score={score:.4f}) {snippet}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())