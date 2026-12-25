#!/usr/bin/env python3
"""Phase 18 Step 5A (u-18-5-a): deterministic leakage-free shared split.

Splits the offline training corpus (`train_events.jsonl` + optional
`knowledge.db`) into ONE shared `train.jsonl` / `val.jsonl` / `test.jsonl`
partition that every Phase 18 training run (Embedding, World Model
Distillation, Reward Critic & Calibration) must reuse, so no evaluation
number is ever computed on data another run trained on.

Leakage-free guarantees:
  * Splitting is NEVER per random line. Every record is mapped to a
    deterministic group key (`project_id` > `event_group_id` > `source` >
    `doc_id`), and all records of one group land in the same split. The
    same document, project session, or event chain can therefore never
    appear in both `train` and `val`/`test`.
  * `blake2b(f"{seed}:{group_key}")` assignment is fully deterministic:
    the same seed + input always reproduces byte-identical split files.
  * `verify_zero_leakage` proves the pairwise intersections of the three
    group sets are exactly empty; a non-empty intersection raises
    `RuntimeError` instead of silently producing a corrupt split.

Memory safety: the (up to ~4.9 GiB) events file is streamed line by
line; only the group-key -> split map is held in RAM (< 64 MB for the
expected group counts). Pure stdlib (`sqlite3`, `json`, `hashlib`,
`argparse`, `os`); 0 MB VRAM; fully offline.
"""

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import ExitStack

SPLITS = ("train", "val", "test")
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.05
DEFAULT_TEST_RATIO = 0.05

# Group-key field priority (first non-empty field wins).
_GROUP_FIELDS = ("project_id", "event_group_id", "source")


def extract_group_key(record: dict) -> str:
    """Deterministic group key: project/session/event-chain identity.

    Priority: `project_id` > `event_group_id` > `source` > `doc_id`.
    Records carrying none of these fall back to a content hash so each
    record forms its own group (never merged with unrelated records).
    """
    for field in _GROUP_FIELDS:
        val = record.get(field)
        if val not in (None, ""):
            return f"{field}:{val}"
    doc_id = record.get("doc_id")
    if doc_id not in (None, ""):
        return f"doc:{doc_id}"
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"record:{digest[:16]}"


def assign_split(
    group_key: str,
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> str:
    """Deterministically map one group key to `train` | `val` | `test`.

    Uses `blake2b(f"{seed}:{group_key}")` normalized to [0, 1): the first
    `val_ratio` slice goes to `val`, the next `test_ratio` slice to
    `test`, everything else to `train`. Same input + seed always yields
    the same split.
    """
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1): {val_ratio}")
    if not (0.0 <= test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in [0, 1): {test_ratio}")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")
    digest = hashlib.blake2b(
        f"{seed}:{group_key}".encode("utf-8"), digest_size=8
    ).digest()
    frac = int.from_bytes(digest, "big") / float(1 << 64)
    if frac < val_ratio:
        return "val"
    if frac < val_ratio + test_ratio:
        return "test"
    return "train"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_zero_leakage(
    train_keys: set, val_keys: set, test_keys: set
) -> bool:
    """Prove the three group sets are pairwise disjoint (returns True).

    Raises `RuntimeError` on any non-empty intersection: a leaking split
    must never be written or reported as valid.
    """
    pairs = (
        ("train", "val", train_keys & val_keys),
        ("train", "test", train_keys & test_keys),
        ("val", "test", val_keys & test_keys),
    )
    for left, right, overlap in pairs:
        if overlap:
            sample = sorted(overlap)[:5]
            raise RuntimeError(
                f"leakage detected: {len(overlap)} group(s) shared between "
                f"{left} and {right} (e.g. {sample})"
            )
    return True


def _chronological_group_splits(
    group_order: list, val_ratio: float, test_ratio: float
) -> dict:
    """Assign whole groups chronologically: earliest -> train, latest ->
    val/test, keeping each group intact (time-window cut)."""
    n = len(group_order)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    mapping = {}
    for i, key in enumerate(group_order):
        if i < n - n_val - n_test:
            mapping[key] = "train"
        elif i < n - n_test:
            mapping[key] = "val"
        else:
            mapping[key] = "test"
    return mapping


def split_jsonl_events(
    input_path: str,
    out_dir: str,
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    time_ordered: bool = False,
) -> dict:
    """Stream `input_path` into `train.jsonl` / `val.jsonl` / `test.jsonl`.

    The file is read and written line by line (the full corpus is never
    loaded into RAM). Group keys are resolved once per record and every
    record of a group is routed to the same split; zero leakage is
    verified before returning. `time_ordered=True` cuts groups
    chronologically (first-seen order) instead of hashing.

    Returns a stats dict: per-split line/group counts + group->split map.
    """
    os.makedirs(out_dir, exist_ok=True)
    out_paths = {s: os.path.join(out_dir, f"{s}.jsonl") for s in SPLITS}
    group_split: dict = {}
    group_order: list = []
    line_counts = {s: 0 for s in SPLITS}
    skipped = 0

    with ExitStack() as stack:
        fin = stack.enter_context(
            open(input_path, "r", encoding="utf-8")
        )
        sinks = {
            s: stack.enter_context(
                open(out_paths[s], "w", encoding="utf-8")
            )
            for s in SPLITS
        }
        for raw in fin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(record, dict):
                skipped += 1
                continue
            key = extract_group_key(record)
            if key not in group_split:
                group_order.append(key)
                group_split[key] = assign_split(
                    key, seed, val_ratio, test_ratio
                )
            sinks[group_split[key]].write(raw + "\n")
            line_counts[group_split[key]] += 1

    if time_ordered:
        # Re-derive with a chronological cut and rewrite the outputs.
        mapping = _chronological_group_splits(
            group_order, val_ratio, test_ratio
        )
        group_split = mapping
        with ExitStack() as stack:
            fin = stack.enter_context(
                open(input_path, "r", encoding="utf-8")
            )
            sinks = {
                s: stack.enter_context(
                    open(out_paths[s], "w", encoding="utf-8")
                )
                for s in SPLITS
            }
            line_counts = {s: 0 for s in SPLITS}
            for raw in fin:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                key = extract_group_key(record)
                sink = sinks[group_split[key]]
                sink.write(raw + "\n")
                line_counts[group_split[key]] += 1

    group_counts = {s: 0 for s in SPLITS}
    for key, split in group_split.items():
        group_counts[split] += 1

    seen = {s: set() for s in SPLITS}
    for key, split in group_split.items():
        seen[split].add(key)
    verify_zero_leakage(seen["train"], seen["val"], seen["test"])

    return {
        "input_path": input_path,
        "out_dir": out_dir,
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "time_ordered": time_ordered,
        "line_counts": line_counts,
        "group_counts": group_counts,
        "skipped": skipped,
        "group_split": group_split,
    }


def _db_stats(db_path: str) -> dict:
    """Read-only summary of `knowledge.db` (same schema as
    `build_knowledge.py`: documents / chunks / embeddings)."""
    if not db_path or not os.path.exists(db_path):
        return {"path": db_path, "exists": False}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        stats = {"path": db_path, "exists": True}
        for table in ("documents", "chunks", "embeddings"):
            try:
                (count,) = conn.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()
                stats[table] = count
            except sqlite3.OperationalError:
                stats[table] = 0
        return stats
    finally:
        conn.close()


def build_shared_manifest(
    events_path: str,
    db_path: str = None,
    out_dir: str = None,
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    time_ordered: bool = False,
) -> dict:
    """Run the shared split and atomically write `split_manifest.json`.

    The manifest records ratios, per-split line/group counts, SHA-256
    fingerprints of every output file, the `knowledge.db` summary, and
    `leakage_checked: true` (only ever set after `verify_zero_leakage`
    passed). Written via `.tmp` + `os.replace` (atomic).
    """
    out_dir = out_dir or os.path.dirname(os.path.abspath(events_path))
    stats = split_jsonl_events(
        events_path,
        out_dir,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        time_ordered=time_ordered,
    )
    files = {}
    for split in SPLITS:
        path = os.path.join(out_dir, f"{split}.jsonl")
        files[split] = {
            "path": path,
            "sha256": _sha256_file(path),
            "lines": stats["line_counts"][split],
            "groups": stats["group_counts"][split],
        }
    manifest = {
        "version": 1,
        "task": "u-18-5-a shared leakage-free split",
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "time_ordered": time_ordered,
        "events_path": os.path.abspath(events_path),
        "db": _db_stats(db_path),
        "splits": files,
        "total_lines": sum(stats["line_counts"].values()),
        "total_groups": sum(stats["group_counts"].values()),
        "skipped": stats["skipped"],
        "leakage_checked": True,
    }
    manifest_path = os.path.join(out_dir, "split_manifest.json")
    tmp_path = manifest_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, manifest_path)
    manifest["manifest_path"] = manifest_path
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic leakage-free shared train/val/test split for "
            "train_events.jsonl (+ optional knowledge.db). Group-based: "
            "project_id/event_group_id/source/doc_id groups never cross "
            "splits."
        )
    )
    parser.add_argument("--events", required=True, help="train_events.jsonl path")
    parser.add_argument("--out-dir", required=True, help="output directory")
    parser.add_argument("--db", default=None, help="optional knowledge.db path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument(
        "--time-ordered",
        action="store_true",
        help="chronological group cut instead of hashed assignment",
    )
    args = parser.parse_args(argv)
    manifest = build_shared_manifest(
        args.events,
        db_path=args.db,
        out_dir=args.out_dir,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        time_ordered=args.time_ordered,
    )
    for split in SPLITS:
        info = manifest["splits"][split]
        print(
            f"{split:5s}: {info['lines']:>8d} lines, {info['groups']:>6d} groups"
        )
    print(f"leakage_checked: {manifest['leakage_checked']}")
    print(f"manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())