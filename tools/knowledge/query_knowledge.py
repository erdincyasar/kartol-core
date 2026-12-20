#!/usr/bin/env python3
"""Phase 9 Step 1A — kartol knowledge query CLI (stdlib only).

Fast, read-only FTS5 search over `knowledge.db`. Uses ONLY the Python
standard library (`sqlite3`, `argparse`, `json`, `sys`, `os`, `re`) so the
live `kartol-daemon` never depends on heavyweight Python ML packages.
0 MB VRAM, no external packages required at query time.

Output format (compact plain text lines):
    [1] (lang=tr, source=..., score=...) <snippet>

Exit code is always 0 for a successful query; an empty result prints
"no matching knowledge chunks".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys

DEFAULT_DB = os.path.join(
    os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")),
    "kartol",
    "knowledge.db",
)

# Keep only Unicode word tokens; strips FTS5 operators and punctuation that
# would otherwise cause sqlite3.OperationalError syntax errors.
_TOKEN_RE = re.compile(r"\w{1,64}", re.UNICODE)


def sanitize_query(raw: str) -> list[str]:
    """Extract clean search terms from arbitrary user input."""
    tokens = _TOKEN_RE.findall(raw)
    # Drop very short tokens (noise) but keep everything else.
    return [t for t in tokens if len(t) >= 1][:32]


def fts_search(conn: sqlite3.Connection, query: str, limit: int, max_chars: int):
    """FTS5 search; falls back to LIKE on syntax error or empty result."""
    terms = sanitize_query(query)
    if terms:
        fts_expr = " ".join(terms)
        try:
            rows = conn.execute(
                "SELECT c.id, d.lang, d.source, "
                "       bm25(chunks_fts) AS score, c.text "
                "FROM chunks_fts f "
                "JOIN chunks c ON c.id = f.rowid "
                "JOIN documents d ON d.id = c.doc_id "
                "WHERE chunks_fts MATCH ? "
                "ORDER BY score LIMIT ?",
                (fts_expr, limit),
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
        "WHERE c.text LIKE ? LIMIT ?",
        (like, limit),
    ).fetchall()


def format_snippet(text: str, max_chars: int) -> str:
    flat = " ".join(text.split())
    if len(flat) > max_chars:
        flat = flat[: max_chars - 1].rstrip() + "…"
    return flat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only FTS5 query CLI for the kartol knowledge DB."
    )
    parser.add_argument("--db", default=DEFAULT_DB, help="knowledge DB path")
    parser.add_argument("--query", required=True, help="search query text")
    parser.add_argument("--limit", type=int, default=5,
                        help="top-K results (default 5, clamped 1..10)")
    parser.add_argument("--max-chars", type=int, default=320,
                        help="max snippet characters (default 320)")
    args = parser.parse_args(argv)

    limit = max(1, min(10, args.limit))
    max_chars = max(40, min(2000, args.max_chars))

    if not os.path.exists(args.db):
        print(f"knowledge base not initialized at {args.db}")
        return 0

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        rows = fts_search(conn, args.query, limit, max_chars)
    finally:
        conn.close()

    if not rows:
        print("no matching knowledge chunks")
        return 0

    for i, (_cid, lang, source, score, text) in enumerate(rows, 1):
        snippet = format_snippet(text, max_chars)
        print(f"[{i}] (lang={lang}, source={source}, score={score:.4f}) {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())