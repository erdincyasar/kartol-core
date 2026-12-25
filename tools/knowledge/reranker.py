#!/usr/bin/env python3
"""Phase 18 Step 4C — governor-gated CPU INT8 cross-encoder reranker CLI.

Cold-path companion to the pure-Rust `1024D INT8 HNSW` index
(`src/cognition/hnsw_int8.rs`). This CLI:

1. Builds candidate lists from SQLite FTS5 (BM25, via `query_knowledge.py`)
   and, when a `KHNSW` index file plus a query vector are available, from a
   pure-Python HNSW search over the saved INT8 graph.
2. Fuses both ranked lists with Reciprocal Rank Fusion (`RRF_K = 60.0`) and
   keeps the top `RERANK_TOP_K = 20` candidates.
3. Reranks those top-20 candidates ONLY when the deterministic
   `HardwareGovernor` gate allows it (`should_run_reranker`): `Braked` state
   or `cpu_load >= 0.75` short-circuits to the pure RRF order instantly.

0 MB VRAM rule: `CUDA_VISIBLE_DEVICES` is cleared BEFORE any heavy import
and the ONNX session (when a real model is supplied) runs with
`CPUExecutionProvider` only. `onnxruntime` / `transformers` are NEVER
imported at module top level — CI stays stdlib-only; use `--mock` for the
offline lexical-overlap rerank used by the unittest suite.

Run:  python3 tools/knowledge/reranker.py --query "..." [--hnsw-index P]
      [--reranker-onnx P] [--mock] [--governor-state Healthy] [--cpu-load 0.1]
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sqlite3
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime, timezone
import time

from query_knowledge import (  # noqa: E402 - stdlib-only sibling module
    CANDIDATE_K,
    DEFAULT_DB,
    dynamic_search,
    format_snippet,
    fts_search,
    sanitize_query,
)

# ---------------------------------------------------------------------------
# Constants (mirror src/cognition/hnsw_int8.rs)
# ---------------------------------------------------------------------------
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
HNSW_DIM = 1024
HNSW_MAGIC = b"KHNSW"
RRF_K = 60.0
RERANK_TOP_K = 20
CPU_LOAD_THRESHOLD = 0.75

_FNV64_OFFSET = 0xCBF2_9CE4_8422_2325
_FNV64_PRIME = 0x0000_0100_0000_01B3
_U64_MAX = (1 << 64) - 1


# ---------------------------------------------------------------------------
# HardwareGovernor gate
# ---------------------------------------------------------------------------
def should_run_reranker(governor_state: str, cpu_load: float) -> bool:
    """Deterministic gate: rerank ONLY on `Healthy`/`Warning` with CPU < 75%.

    `Braked` (or any CPU load at/above `CPU_LOAD_THRESHOLD`) forces the pure
    RRF answer so the reranker can never contend with the SNN hot loop.
    """
    if governor_state == "Braked":
        return False
    if cpu_load >= CPU_LOAD_THRESHOLD:
        return False
    return True


# ---------------------------------------------------------------------------
# INT8 quantization (mirrors QuantizedVec1024::from_f32)
# ---------------------------------------------------------------------------
def quantize_query(vec: list[float]) -> tuple[list[int], float]:
    """Quantize a 1024-D f32 vector exactly like the Rust `from_f32`."""
    if len(vec) != HNSW_DIM:
        raise ValueError(f"query vector dim {len(vec)} != {HNSW_DIM}")
    max_abs = max((abs(v) for v in vec), default=0.0)
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    q: list[int] = []
    for v in vec:
        r = v / scale
        if r > 127.5:
            r = 127.0
        elif r < -127.5:
            r = -127.0
        q.append(int(round(r)))
    return q, scale


def _cos_i8(a: list[int], b: list[int]) -> float:
    dot = 0
    for x, y in zip(a, b):
        dot += x * y
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# KHNSW binary parser (format written by HnswInt8Index::save_atomic)
# ---------------------------------------------------------------------------
class HnswNode:
    __slots__ = ("doc_id", "q", "scale", "links")

    def __init__(self, doc_id: int, q: list[int], scale: float, links: list):
        self.doc_id = doc_id
        self.q = q
        self.scale = scale
        self.links = links


class HnswIndexFile:
    __slots__ = ("entry", "top_layer", "nodes")

    def __init__(self, entry, top_layer: int, nodes: list):
        self.entry = entry
        self.top_layer = top_layer
        self.nodes = nodes


def _fnv1a(data: bytes) -> int:
    h = _FNV64_OFFSET
    for b in data:
        h ^= b
        h = (h * _FNV64_PRIME) & _U64_MAX
    return h


def load_hnsw_index(path: str) -> HnswIndexFile:
    """Parse a `KHNSW` file; raises ValueError on magic/checksum corruption."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < len(HNSW_MAGIC) + 4 * 8 + 8:
        raise ValueError("KHNSW file too short")
    if data[: len(HNSW_MAGIC)] != HNSW_MAGIC:
        raise ValueError("KHNSW magic mismatch")
    body = data[: -8]
    checksum = struct.unpack_from("<Q", data, len(data) - 8)[0]
    if _fnv1a(body) != checksum:
        raise ValueError("KHNSW FNV-1a checksum mismatch")

    off = len(HNSW_MAGIC)
    (count,) = struct.unpack_from("<Q", body, off)
    off += 8
    (entry,) = struct.unpack_from("<Q", body, off)
    off += 8
    (top_layer,) = struct.unpack_from("<Q", body, off)
    off += 8
    off += 8  # seed (unused for search)

    nodes: list[HnswNode] = []
    for _ in range(count):
        q = list(struct.unpack_from(f"<{HNSW_DIM}b", body, off))
        off += HNSW_DIM
        (scale,) = struct.unpack_from("<f", body, off)
        off += 4
        (doc_id,) = struct.unpack_from("<Q", body, off)
        off += 8
        (nlev,) = struct.unpack_from("<I", body, off)
        off += 4
        links: list = []
        for _l in range(nlev):
            (llen,) = struct.unpack_from("<I", body, off)
            off += 4
            ids = list(struct.unpack_from(f"<{llen}I", body, off))
            off += 4 * llen
            links.append(ids)
        nodes.append(HnswNode(doc_id, q, scale, links))
    return HnswIndexFile(None if entry == _U64_MAX else entry, top_layer, nodes)


def hnsw_search_py(idx: HnswIndexFile, q: list[int], k: int, ef: int = 64):
    """Pure-Python HNSW search: greedy descent + layer-0 beam (ef candidates).

    Mirrors the Rust `HnswInt8Index::search` semantics (quantized cosine on
    the saved INT8 graph) but runs at cold-path speed; returns
    `[(doc_id, score), ...]` sorted by descending score.
    """
    nodes = idx.nodes
    if not nodes or idx.entry is None or idx.entry >= len(nodes):
        return []

    cur = idx.entry
    # Greedy descent through the upper layers.
    for layer in range(idx.top_layer, 0, -1):
        best = _cos_i8(q, nodes[cur].q)
        changed = True
        while changed:
            changed = False
            links = nodes[cur].links[layer] if layer < len(nodes[cur].links) else ()
            for nb in links:
                if nb >= len(nodes):
                    continue
                s = _cos_i8(q, nodes[nb].q)
                if s > best:
                    best = s
                    cur = nb
                    changed = True

    # ef-bounded beam search at layer 0.
    visited = {cur}
    frontier: list[tuple[float, int]] = [(-_cos_i8(q, nodes[cur].q), cur)]
    results: list[tuple[float, int]] = []  # min-heap on (score, node)
    while frontier:
        neg_s, n = heapq.heappop(frontier)
        if results and len(results) >= ef and -neg_s < results[0][0]:
            break
        links = nodes[n].links[0] if nodes[n].links else ()
        for nb in links:
            if nb in visited or nb >= len(nodes):
                continue
            visited.add(nb)
            s = _cos_i8(q, nodes[nb].q)
            if len(results) < ef:
                heapq.heappush(results, (s, nb))
                heapq.heappush(frontier, (-s, nb))
            elif s > results[0][0]:
                heapq.heapreplace(results, (s, nb))
                heapq.heappush(frontier, (-s, nb))

    ordered = sorted(results, key=lambda r: -r[0])
    return [(nodes[n].doc_id, s) for s, n in ordered[:k]]


# ---------------------------------------------------------------------------
# RRF fusion over (chunk_id, lang, source, score, text) rows
# ---------------------------------------------------------------------------
def rrf_fuse_rows(ranked_lists: list[list[tuple]]) -> list[tuple[float, tuple]]:
    """RRF over row lists; returns `[(rrf_score, row), ...]` desc-ordered.

    Same formula as `query_knowledge.rrf_fuse` / Rust `rrf_fuse`
    (`1 / (RRF_K + rank)`, 1-based rank) but keeps the fused score for
    display and keeps ties in first-seen order via a stable sort.
    """
    scores: dict[int, float] = {}
    meta: dict[int, tuple] = {}
    for rows in ranked_lists:
        for rank, row in enumerate(rows, 1):
            cid = row[0]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            meta[cid] = row
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(scores[cid], meta[cid]) for cid, _ in ordered]


# ---------------------------------------------------------------------------
# Rerank backends
# ---------------------------------------------------------------------------
def mock_lexical_rerank(query: str, fused: list[tuple[float, tuple]]) -> list[tuple[float, tuple]]:
    """Offline `--mock` rerank: query-token coverage of each candidate.

    Score = |query tokens ∩ chunk tokens| / |query tokens| (case-folded).
    Ties keep the incoming (RRF) order via a stable sort. Used by CI so the
    suite needs no external packages.
    """
    q_tokens = {t.casefold() for t in sanitize_query(query)}
    if not q_tokens:
        return fused

    def coverage(row: tuple) -> float:
        text_tokens = {t.casefold() for t in sanitize_query(row[4])}
        return len(q_tokens & text_tokens) / len(q_tokens)

    return sorted(fused, key=lambda pair: -coverage(pair[1]))[:RERANK_TOP_K]


def onnx_rerank(onnx_path: str, query: str, fused: list[tuple[float, tuple]]) -> list[tuple[float, tuple]]:
    """Real CPU INT8 cross-encoder rerank via `bge-reranker-v2-m3` ONNX.

    Lazy-imports `onnxruntime` (and `transformers` for the tokenizer) AFTER
    clearing `CUDA_VISIBLE_DEVICES`; any failure degrades to the incoming
    RRF order with a stderr warning (never crashes the cold path).
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import onnxruntime as ort  # lazy import — stdlib-only CI never hits this
        from transformers import AutoTokenizer  # lazy import

        model_dir = os.path.dirname(os.path.abspath(onnx_path)) or None
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir if model_dir and os.path.isdir(model_dir) else DEFAULT_RERANKER_MODEL
        )
        session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        scored = []
        for rrf_score, row in fused:
            enc = tokenizer(
                query, row[4], truncation=True, padding=True,
                return_tensors="np",
            )
            feeds = {name: enc[name] for name in ("input_ids", "attention_mask", "token_type_ids")
                     if name in enc}
            out = session.run(None, feeds)
            logits = out[0].reshape(-1)[0]
            scored.append((float(logits), rrf_score, row))
        scored.sort(key=lambda t: -t[0])
        return [(rrf, row) for _logit, rrf, row in scored][:RERANK_TOP_K]
    except Exception as exc:  # missing package OR model load error
        print(
            f"warning: --reranker-onnx could not load '{onnx_path}' ({exc}); "
            "returning pure RRF order.",
            file=sys.stderr,
        )
        return fused


# ---------------------------------------------------------------------------
# Query vector resolution
# ---------------------------------------------------------------------------
def parse_query_vec(raw: str):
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


def resolve_query_vector(args):
    """Best-effort 1024-D query vector; None degrades to FTS5-only candidates."""
    if args.query_vec_json is not None:
        vec = parse_query_vec(args.query_vec_json)
    elif args.embed_onnx is not None:
        from query_knowledge import embed_query_onnx  # lazy, stdlib-only path

        vec = embed_query_onnx(args.embed_onnx, args.query)
    else:
        vec = None
    if vec is not None and len(vec) != HNSW_DIM:
        print(
            f"warning: query vector dim {len(vec)} != {HNSW_DIM}; "
            "skipping the HNSW candidate list.",
            file=sys.stderr,
        )
        return None
    return vec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 18 Step 4C — governor-gated top-20 CPU INT8 "
        "cross-encoder reranker over HNSW + FTS5 RRF candidates."
    )
    parser.add_argument("--db", default=DEFAULT_DB, help="knowledge DB path")
    parser.add_argument("--dynamic-db", metavar="PATH",
                        help="optional writable dynamic knowledge DB; active "
                             "rows are appended with [DİNAMİK ...] tags")
    parser.add_argument("--query", required=True, help="search query text")
    parser.add_argument("--limit", type=int, default=RERANK_TOP_K,
                        help=f"results to print after rerank (default "
                             f"{RERANK_TOP_K}, clamped 1..{RERANK_TOP_K})")
    parser.add_argument("--max-chars", type=int, default=320,
                        help="max snippet characters (default 320)")
    parser.add_argument("--lang", metavar="CODE", help="optional document lang filter")
    parser.add_argument("--hnsw-index", metavar="PATH",
                        help="KHNSW binary index written by "
                             "HnswInt8Index::save_atomic (pure-Python search)")
    parser.add_argument("--hnsw-hits-json", metavar="JSON",
                        help="precomputed [[doc_id, score], ...] hits from "
                             "pure-Rust HnswInt8Index (skips Python KHNSW load)")
    parser.add_argument("--reranker-onnx", metavar="PATH",
                        help="exported bge-reranker-v2-m3 ONNX model "
                             "(CPUExecutionProvider only)")
    parser.add_argument("--embed-onnx", metavar="PATH",
                        help="1024-D semantic-eye ONNX used to embed the "
                             "query for the HNSW side (CPU only)")
    parser.add_argument("--query-vec-json", metavar="JSON",
                        help="precomputed query embedding as a JSON array "
                             "(deterministic testing without any model)")
    parser.add_argument("--mock", action="store_true",
                        help="offline lexical-overlap rerank (CI; no "
                             "onnxruntime/transformers needed)")
    parser.add_argument("--governor-state", default="Healthy",
                        choices=["Healthy", "Warning", "Braked"],
                        help="HardwareGovernor state (default Healthy)")
    parser.add_argument("--cpu-load", type=float, default=0.0,
                        help="current CPU load in [0,1] (default 0.0)")
    args = parser.parse_args(argv)

    limit = max(1, min(RERANK_TOP_K, args.limit))
    max_chars = max(40, min(2000, args.max_chars))

    if not os.path.exists(args.db):
        print(f"knowledge base not initialized at {args.db}")
        return 0

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        # Candidate list 1: FTS5 BM25 (+ LIKE fallback) via query_knowledge.
        lexical = fts_search(
            conn, args.query, CANDIDATE_K, max_chars, args.lang, None
        )

        # Candidate list 2: HNSW — prefer precomputed pure-Rust hits when
        # supplied via --hnsw-hits-json (< 1 ms in Rust RAM); otherwise fall
        # back to pure-Python search over small --hnsw-index files.
        hnsw_rows: list[tuple] = []
        pre_hits: list[tuple[int, float]] = []
        if args.hnsw_hits_json is not None:
            try:
                parsed_hits = json.loads(args.hnsw_hits_json)
                if isinstance(parsed_hits, list):
                    for pair in parsed_hits:
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            pre_hits.append((int(pair[0]), float(pair[1])))
            except Exception as exc:
                print(
                    f"warning: invalid --hnsw-hits-json ({exc}); FTS5-only candidates.",
                    file=sys.stderr,
                )
        elif args.hnsw_index is not None:
            if not os.path.exists(args.hnsw_index):
                print(
                    f"warning: --hnsw-index '{args.hnsw_index}' not found; "
                    "FTS5-only candidates.",
                    file=sys.stderr,
                )
            else:
                try:
                    idx = load_hnsw_index(args.hnsw_index)
                except (ValueError, struct.error, OSError) as exc:
                    print(
                        f"warning: KHNSW index unusable ({exc}); "
                        "FTS5-only candidates.",
                        file=sys.stderr,
                    )
                    idx = None
                if idx is not None:
                    qvec = resolve_query_vector(args)
                    if qvec is None:
                        print(
                            "warning: no query vector available; skipping the "
                            "HNSW candidate list.",
                            file=sys.stderr,
                        )
                    else:
                        q, _scale = quantize_query(qvec)
                        pre_hits = hnsw_search_py(idx, q, RERANK_TOP_K)

        if pre_hits:
            ids = {doc_id for doc_id, _s in pre_hits}
            placeholders = ",".join("?" * len(ids))
            fetched = {
                row[0]: row
                for row in conn.execute(
                    "SELECT c.id, d.lang, d.source, 0.0 AS score, c.text "
                    f"FROM chunks c JOIN documents d ON d.id = c.doc_id "
                    f"WHERE c.id IN ({placeholders})",
                    tuple(ids),
                ).fetchall()
            }
            hnsw_rows = [
                fetched[doc_id]
                for doc_id, _s in pre_hits
                if doc_id in fetched
                and (args.lang is None or fetched[doc_id][1] == args.lang)
            ]

        fused = rrf_fuse_rows([lexical, hnsw_rows])[:RERANK_TOP_K]
    finally:
        conn.close()

    dyn_rows: list = []
    if args.dynamic_db is not None and os.path.exists(args.dynamic_db):
        try:
            dconn = sqlite3.connect(f"file:{args.dynamic_db}?mode=ro", uri=True)
            try:
                dyn_rows = dynamic_search(dconn, args.query, limit, args.lang)
            except sqlite3.OperationalError:
                dyn_rows = []
            finally:
                dconn.close()
        except sqlite3.Error:
            dyn_rows = []

    if not fused and not dyn_rows:
        print("no matching knowledge chunks")
        return 0

    # HardwareGovernor gate: Braked / CPU >= 75% returns pure RRF instantly.
    if fused:
        if not should_run_reranker(args.governor_state, args.cpu_load):
            print(
                f"reranker skipped: governor state={args.governor_state} "
                f"cpu_load={args.cpu_load:.2f}; returning pure RRF order.",
                file=sys.stderr,
            )
        elif args.mock:
            fused = mock_lexical_rerank(args.query, fused)
        elif args.reranker_onnx is not None:
            fused = onnx_rerank(args.reranker_onnx, args.query, fused)

    if fused and dyn_rows:
        dyn_cap = min(len(dyn_rows), max(1, limit // 2))
        core_cap = min(len(fused), limit - dyn_cap)
        dyn_cap = min(len(dyn_rows), limit - core_cap)
        fused = fused[:core_cap]
        dyn_rows = dyn_rows[:dyn_cap]
    else:
        fused = fused[:limit]
        dyn_rows = dyn_rows[:limit]

    now_epoch = int(time.time())
    out_idx = 0
    for score, row in fused:
        out_idx += 1
        _cid, lang, source, _bm25, text = row
        snippet = format_snippet(text, max_chars)
        print(
            f"[{out_idx}] [ÇEKİRDEK] (lang={lang}, source={source}, "
            f"score={score:.4f}) {snippet}"
        )
    for _eid, dlang, source, score, text, created_at, ttl, conf in dyn_rows:
        out_idx += 1
        day = datetime.fromtimestamp(created_at, tz=timezone.utc).strftime("%Y-%m-%d")
        rem = max(0, created_at + ttl - now_epoch)
        snippet = format_snippet(text, max_chars)
        print(
            f"[{out_idx}] [DİNAMİK · {day} · TTL={rem}s · güven={conf:.2f}] "
            f"(lang={dlang}, source={source}, score={score:.4f}) {snippet}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())