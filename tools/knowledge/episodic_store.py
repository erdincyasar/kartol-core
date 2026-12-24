#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 18 Step 4D (u-18-4-d): episodic event store + autobiographical summary.

Üç katmanlı bellek mimarisinin ikinci katmanı: episodik olayların SQLite
(WAL) + FTS5 üzerinde saklanması ve otobiyografik yan dosya (sidecar) için
özetlenmesi. Tamamen stdlib-only; harici bağımlılık yok.

Katmanlar:
  1. İşitsel kısa bellek  -> llm_organ sidecar (T/I satırları, RAM)
  2. Episodik olay deposu -> bu dosya (SQLite WAL + FTS5)
  3. Otobiyografik özet   -> build_autobiographical_summary + AUTOBIO sidecar satırı

WIREHEAD KORUMASI (sert kural): doğrulanmamış (evidence_verified == 0)
çıktılar asla "doğrulanmış başarı" olarak yazılmaz/ sayılmaz. Otobiyografik
özet doğrulanmamış girdileri `[unverified]` etiketiyle AYIRIR ve başarı
sayacına KATMAZ.

CLI alt komutları (hepsi `--db <PATH>` alır):
  record          --observation O --prediction P --confidence F --action A
                  --outcome O2 [--prediction-error E] [--verified 0|1]
                  [--t-us US]
  resolve-reward  --event-id ID --reward F [--verified 0|1]
                  [--user-correction TEXT] [--resolved-at-us US]
  query           <QUERY> [--limit N]      (FTS5 araması, JSON-lines çıktı)
  recent          [--limit N]              (JSON-lines çıktı)
  summary         [--limit N]              (otobiyografik özet metni)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Şema ve bağlantı
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic_events (
    event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    t_us              INTEGER NOT NULL,
    observation       TEXT NOT NULL,
    prediction        TEXT NOT NULL,
    confidence        REAL NOT NULL,
    action            TEXT NOT NULL,
    outcome           TEXT NOT NULL,
    prediction_error  REAL NOT NULL,
    user_correction   TEXT NOT NULL DEFAULT '',
    delayed_reward    REAL DEFAULT NULL,
    resolved_at_us    INTEGER DEFAULT NULL,
    evidence_verified INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_episodic_t ON episodic_events(t_us DESC);
-- Contentless FTS5: yalnızca arama için; indekslenen sütunlar insert
-- sonrasında hiç değişmediği için contentless tablonun delete/update
-- kısıtı bizi etkilemez.
CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
    observation, prediction, action, outcome, content=''
);
"""


def open_episodic_db(path: str) -> sqlite3.Connection:
    """SQLite (WAL) episodik veritabanını aç ve şemayı garantile."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Çekirdek işlemler (daemon bunları CLI üzerinden subprocess olarak çağırır)
# ---------------------------------------------------------------------------

def record_event(
    conn: sqlite3.Connection,
    observation: str,
    prediction: str,
    confidence: float,
    action: str,
    outcome: str,
    prediction_error: float,
    t_us: Optional[int] = None,
    evidence_verified: bool = False,
) -> int:
    """Bir episodik olayı kaydet; FTS5 indeksine de yaz. event_id döndürür."""
    if t_us is None:
        t_us = time.time_ns() // 1000
    cur = conn.execute(
        "INSERT INTO episodic_events (t_us, observation, prediction, confidence,"
        " action, outcome, prediction_error, evidence_verified)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            t_us,
            observation,
            prediction,
            float(confidence),
            action,
            outcome,
            float(prediction_error),
            1 if evidence_verified else 0,
        ),
    )
    event_id = int(cur.lastrowid)
    # Contentless FTS5'e rowid ile açıkça yaz (trigger yok; daemon tek yazar).
    conn.execute(
        "INSERT INTO episodic_fts (rowid, observation, prediction, action, outcome)"
        " VALUES (?, ?, ?, ?, ?)",
        (event_id, observation, prediction, action, outcome),
    )
    conn.commit()
    return event_id


def resolve_delayed_reward(
    conn: sqlite3.Connection,
    event_id: int,
    reward: float,
    user_correction: str = "",
    verified: bool = True,
    resolved_at_us: Optional[int] = None,
) -> bool:
    """Gecikmeli ödülü bir olaya işle (ör. ~45 sn sonra gelen kullanıcı onayı).

    `verified=True` yalnızca gerçek dış kanıt (kullanıcı onayı/düzeltmesi)
    varken çağrılmalıdır; varsayılan davranış wirehead'e karşı güvenlidir
    çünkü kayıt anında doğrulanmamış olay zaten `[unverified]` kalır.
    """
    if resolved_at_us is None:
        resolved_at_us = time.time_ns() // 1000
    cur = conn.execute(
        "UPDATE episodic_events SET delayed_reward = ?, user_correction = ?,"
        " evidence_verified = MAX(evidence_verified, ?), resolved_at_us = ?"
        " WHERE event_id = ?",
        (float(reward), user_correction, 1 if verified else 0, resolved_at_us, event_id),
    )
    conn.commit()
    return cur.rowcount > 0


def query_events(conn: sqlite3.Connection, query: str, limit: int = 5) -> list:
    """FTS5 araması. Boş sorgu → en yeni olaylar. Token'lar çift tırnakla
    sarılır ki FTS5 sözdizimi hataları (ör. `AND`, `*`, tire) patlamasın."""
    limit = max(1, int(limit))
    if not query or not query.strip():
        rows = conn.execute(
            "SELECT * FROM episodic_events ORDER BY t_us DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
    tokens = [f'"{t}"' for t in query.split() if t.strip()]
    match = " ".join(tokens)
    rows = conn.execute(
        "SELECT e.* FROM episodic_fts f"
        " JOIN episodic_events e ON e.event_id = f.rowid"
        " WHERE episodic_fts MATCH ? ORDER BY e.t_us DESC LIMIT ?",
        (match, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def recent_events(conn: sqlite3.Connection, limit: int = 10) -> list:
    """En yeni `limit` olay (t_us azalan)."""
    rows = conn.execute(
        "SELECT * FROM episodic_events ORDER BY t_us DESC LIMIT ?",
        (max(1, int(limit)),),
    ).fetchall()
    return [dict(r) for r in rows]


def build_autobiographical_summary(conn: sqlite3.Connection, limit: int = 10) -> str:
    """Son N olaydan otobiyografik özet metni üret (AUTOBIO sidecar satırı).

    WIREHEAD KORUMASI: yalnızca `evidence_verified = 1` (veya kullanıcı
    düzeltmesi taşuyan) girdiler doğrulanmış sayılır; doğrulanmamış
    girdiler `[unverified]` etiketiyle ayrıca listelenir ve başarı
    sayacına katılmaz.
    """
    rows = conn.execute(
        "SELECT * FROM episodic_events ORDER BY t_us DESC LIMIT ?",
        (max(1, int(limit)),),
    ).fetchall()
    verified_lines = []
    unverified_lines = []
    for r in rows:
        label = "- {} | eylem={} | sonuç={} | hata={:.2f}".format(
            r["observation"], r["action"], r["outcome"], r["prediction_error"]
        )
        if r["delayed_reward"] is not None:
            label += " | ödül={:.2f}".format(r["delayed_reward"])
        if r["user_correction"]:
            label += " | düzeltme={}".format(r["user_correction"])
        if r["evidence_verified"] == 1 or r["user_correction"]:
            verified_lines.append("- [verified] " + label)
        else:
            unverified_lines.append("- [unverified] " + label)
    header = "otobiyografik özet (verified={}, unverified={})".format(
        len(verified_lines), len(unverified_lines)
    )
    lines = [header]
    # Doğrulanmışlar önce: model güvenle okuyabilsin diye.
    lines.extend(verified_lines)
    lines.extend(unverified_lines)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_rows(rows: list) -> None:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="episodic_store.py",
        description="Phase 18 Step 4D: episodik olay deposu (SQLite WAL + FTS5)"
        " + otobiyografik özet. stdlib-only, çevrimdışı.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="episodik olay kaydet")
    p_rec.add_argument("--db", required=True)
    p_rec.add_argument("--observation", required=True)
    p_rec.add_argument("--prediction", required=True)
    p_rec.add_argument("--confidence", type=float, required=True)
    p_rec.add_argument("--action", required=True)
    p_rec.add_argument("--outcome", required=True)
    p_rec.add_argument("--prediction-error", type=float, required=True)
    p_rec.add_argument("--verified", choices=("0", "1"), default="0")
    p_rec.add_argument("--t-us", type=int, default=None)

    p_res = sub.add_parser("resolve-reward", help="gecikmeli ödülü işle")
    p_res.add_argument("--db", required=True)
    p_res.add_argument("--event-id", type=int, required=True)
    p_res.add_argument("--reward", type=float, required=True)
    p_res.add_argument("--verified", choices=("0", "1"), default="1")
    p_res.add_argument("--user-correction", default="")
    p_res.add_argument("--resolved-at-us", type=int, default=None)

    p_q = sub.add_parser("query", help="FTS5 araması (JSON-lines)")
    p_q.add_argument("--db", required=True)
    p_q.add_argument("query_text")
    p_q.add_argument("--limit", type=int, default=5)

    p_recent = sub.add_parser("recent", help="en yeni olaylar (JSON-lines)")
    p_recent.add_argument("--db", required=True)
    p_recent.add_argument("--limit", type=int, default=10)

    p_sum = sub.add_parser("summary", help="otobiyografik özet metni")
    p_sum.add_argument("--db", required=True)
    p_sum.add_argument("--limit", type=int, default=10)

    args = parser.parse_args(argv)
    conn = open_episodic_db(args.db)
    try:
        if args.cmd == "record":
            eid = record_event(
                conn,
                observation=args.observation,
                prediction=args.prediction,
                confidence=args.confidence,
                action=args.action,
                outcome=args.outcome,
                prediction_error=args.prediction_error,
                t_us=args.t_us,
                evidence_verified=args.verified == "1",
            )
            print(f"event_id={eid}")
        elif args.cmd == "resolve-reward":
            ok = resolve_delayed_reward(
                conn,
                event_id=args.event_id,
                reward=args.reward,
                user_correction=args.user_correction,
                verified=args.verified == "1",
                resolved_at_us=args.resolved_at_us,
            )
            print("resolved=1" if ok else "resolved=0")
            return 0 if ok else 1
        elif args.cmd == "query":
            _print_rows(query_events(conn, args.query_text, args.limit))
        elif args.cmd == "recent":
            _print_rows(recent_events(conn, args.limit))
        elif args.cmd == "summary":
            print(build_autobiographical_summary(conn, args.limit))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())