#!/usr/bin/env python3
"""Phase 17 Step 2B — writable dynamic knowledge CLI (stdlib only).

Companion to the strictly read-only `knowledge.db`: this tool owns a
writable `dynamic_knowledge.db` (SQLite FTS5) for short-lived, TTL-bound
agent memories. Mandatory columns: `source`, `created_at`, `ttl_secs`,
`confidence`, `superseded_by`.

Subcommands:
  add     --db P --text T --source S [--ttl-secs N] [--confidence F]
          [--lang CODE] [--supersedes ID] [--now EPOCH]
  search  --db P --query Q [--limit N] [--lang CODE] [--now EPOCH]
  prune   --db P [--now EPOCH]

`--now` exists for deterministic tests (epoch seconds). Only the Python
standard library is used (0 MB VRAM, no external packages).
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
import time

DEFAULT_DYNAMIC_DB = os.path.join(
    os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")),
    "kartol",
    "dynamic_knowledge.db",
)

# Keep only Unicode word tokens; strips FTS5 operators and punctuation that
# would otherwise cause sqlite3.OperationalError syntax errors.
_TOKEN_RE = re.compile(r"\w{1,64}", re.UNICODE)

# Red lines: confidence is clamped to [0.0, 1.0]; TTL never below 60s so a
# typo can never create instantly-expired rows.
MIN_TTL_SECS = 60


def sanitize_query(raw: str) -> list[str]:
    """Extract clean search terms from arbitrary user input."""
    tokens = _TOKEN_RE.findall(raw)
    return [t for t in tokens if len(t) >= 1][:32]


def open_db(path: str) -> sqlite3.Connection:
    """Open (creating if needed) the dynamic DB with the 2B schema (WAL)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS dynamic_entries(
            id            INTEGER PRIMARY KEY,
            text          TEXT NOT NULL,
            source        TEXT NOT NULL,
            lang          TEXT NOT NULL DEFAULT 'tr',
            created_at    INTEGER NOT NULL,
            ttl_secs      INTEGER NOT NULL,
            confidence    REAL NOT NULL,
            superseded_by INTEGER DEFAULT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS dynamic_fts USING fts5(
            text, content='dynamic_entries', content_rowid='id', tokenize='unicode61'
        );
        """
    )
    return conn


def add_entry(
    conn: sqlite3.Connection,
    text: str,
    source: str,
    ttl_secs: int = 86400,
    confidence: float = 0.7,
    lang: str = "tr",
    supersedes: int | None = None,
    now: int | None = None,
) -> int:
    """Insert one dynamic entry; returns its row id.

    Clamps `confidence` to [0.0, 1.0] and `ttl_secs` to >= 60. When
    `supersedes` names an existing row, that row is marked
    `superseded_by = new_id` (it stays searchable as superseded until
    `prune_expired` removes it)."""
    created_at = int(time.time()) if now is None else int(now)
    ttl_secs = max(MIN_TTL_SECS, int(ttl_secs))
    confidence = min(1.0, max(0.0, float(confidence)))
    cur = conn.execute(
        "INSERT INTO dynamic_entries(text, source, lang, created_at, ttl_secs, confidence) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (text, source, lang, created_at, ttl_secs, confidence),
    )
    new_id = cur.lastrowid
    conn.execute(
        "INSERT INTO dynamic_fts(rowid, text) VALUES (?, ?)", (new_id, text)
    )
    if supersedes is not None:
        conn.execute(
            "UPDATE dynamic_entries SET superseded_by = ? WHERE id = ?",
            (new_id, int(supersedes)),
        )
    conn.commit()
    return int(new_id)


def search_dynamic(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 5,
    lang: str | None = None,
    now: int | None = None,
) -> list[tuple]:
    """Search ACTIVE rows only: not superseded and not expired.

    Returns tuples `(id, lang, source, score, text, created_at, ttl_secs,
    confidence)` ranked by FTS5 BM25 with a LIKE fallback."""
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


def prune_expired(conn: sqlite3.Connection, now: int | None = None) -> int:
    """Permanently delete expired AND superseded rows; returns deleted count.

    Rebuilds the FTS5 index whenever anything was deleted so the contentless
    external-content table never drifts from `dynamic_entries`."""
    now = int(time.time()) if now is None else int(now)
    cur = conn.execute(
        "DELETE FROM dynamic_entries "
        "WHERE (created_at + ttl_secs) <= ? OR superseded_by IS NOT NULL",
        (now,),
    )
    deleted = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    if deleted > 0:
        conn.execute("INSERT INTO dynamic_fts(dynamic_fts) VALUES('rebuild')")
    conn.commit()
    return deleted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Writable dynamic knowledge CLI (TTL-bound agent memory, "
        "stdlib only, 0 MB VRAM)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="insert one dynamic entry")
    p_add.add_argument("--db", default=DEFAULT_DYNAMIC_DB)
    p_add.add_argument("--text", required=True)
    p_add.add_argument("--source", required=True)
    p_add.add_argument("--ttl-secs", type=int, default=86400)
    p_add.add_argument("--confidence", type=float, default=0.7)
    p_add.add_argument("--lang", default="tr")
    p_add.add_argument("--supersedes", type=int, default=None)
    p_add.add_argument("--now", type=int, default=None,
                       help="override created_at epoch seconds (tests)")

    p_search = sub.add_parser("search", help="search active dynamic entries")
    p_search.add_argument("--db", default=DEFAULT_DYNAMIC_DB)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--lang", default=None)
    p_search.add_argument("--now", type=int, default=None,
                          help="override 'now' epoch seconds (tests)")

    p_prune = sub.add_parser("prune", help="delete expired/superseded entries")
    p_prune.add_argument("--db", default=DEFAULT_DYNAMIC_DB)
    p_prune.add_argument("--now", type=int, default=None,
                         help="override 'now' epoch seconds (tests)")

    args = parser.parse_args(argv)
    conn = open_db(args.db)
    try:
        if args.cmd == "add":
            new_id = add_entry(
                conn,
                args.text,
                args.source,
                ttl_secs=args.ttl_secs,
                confidence=args.confidence,
                lang=args.lang,
                supersedes=args.supersedes,
                now=args.now,
            )
            print(f"added dynamic entry id={new_id}")
        elif args.cmd == "search":
            rows = search_dynamic(
                conn, args.query, limit=max(1, min(10, args.limit)),
                lang=args.lang, now=args.now,
            )
            if not rows:
                print("no matching dynamic entries")
            for i, (eid, rlang, source, score, text, created_at, ttl, conf) in \
                    enumerate(rows, 1):
                rem = max(0, created_at + ttl - (args.now or int(time.time())))
                print(
                    f"[{i}] [DİNAMİK · id={eid} · TTL={rem}s · güven={conf:.2f}] "
                    f"(lang={rlang}, source={source}, score={score:.4f}) "
                    f"{' '.join(text.split())}"
                )
        else:  # prune
            deleted = prune_expired(conn, now=args.now)
            print(f"pruned {deleted} dynamic entries")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())