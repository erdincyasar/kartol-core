#!/usr/bin/env python3
"""Phase 18 Step 5A (u-18-5-a) tests for the shared dataset splitter.

Pure stdlib `unittest`; runs fully offline with 0 MB VRAM. Covers:
  * zero group leakage across train/val/test (60 projects x 10 events),
  * deterministic reproducibility with a fixed seed (bit-identical
    split files + manifest SHA-256 fingerprints),
  * chronological group cut (`time_ordered`) keeping groups intact,
  * shared `split_manifest.json` generation over `knowledge.db` +
    `train_events.jsonl` with `leakage_checked == True`.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import split_dataset as splitter  # noqa: E402


def _write_synthetic_events(path: str, n_projects: int = 60, per: int = 10):
    """Write n_projects * per JSONL events; every event of one project
    carries the same `project_id` (group identity)."""
    with open(path, "w", encoding="utf-8") as fh:
        for p in range(n_projects):
            for i in range(per):
                fh.write(
                    json.dumps(
                        {
                            "doc_id": p * per + i,
                            "chunk_idx": i,
                            "lang": "tr" if p % 2 == 0 else "en",
                            "project_id": f"proj_{p:03d}",
                            "source": f"src_{p:03d}",
                            "text": f"proje {p} olay {i} govde metni",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def _read_lines(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class SplitDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kartol_split_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_split_dataset_zero_group_leakage_across_splits(self):
        """600 events / 60 projects: group sets are pairwise disjoint and
        the manifest reports leakage_checked == True."""
        events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(events, n_projects=60, per=10)
        out_a = os.path.join(self.tmp, "run_a")

        manifest = splitter.build_shared_manifest(events, out_dir=out_a)

        self.assertTrue(manifest["leakage_checked"])
        self.assertEqual(manifest["total_groups"], 60)
        self.assertEqual(manifest["total_lines"], 600)

        # Group sets read back from the actual split files must be
        # pairwise disjoint (independent of the in-memory map).
        group_sets = {}
        for split in ("train", "val", "test"):
            records = _read_lines(os.path.join(out_a, f"{split}.jsonl"))
            group_sets[split] = {r["project_id"] for r in records}
        self.assertTrue(
            splitter.verify_zero_leakage(
                group_sets["train"], group_sets["val"], group_sets["test"]
            )
        )
        # Every project's 10 events landed entirely in one split.
        for split, records in (
            (s, _read_lines(os.path.join(out_a, f"{s}.jsonl")))
            for s in ("train", "val", "test")
        ):
            per_group = {}
            for r in records:
                per_group.setdefault(r["project_id"], 0)
                per_group[r["project_id"]] += 1
            for pid, cnt in per_group.items():
                self.assertEqual(cnt, 10, f"project {pid} split in {split}")

    def test_split_dataset_is_deterministic_with_seed(self):
        """Same seed twice -> bit-identical split files and identical
        manifest SHA-256 fingerprints."""
        events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(events, n_projects=40, per=5)
        out_a = os.path.join(self.tmp, "run_a")
        out_b = os.path.join(self.tmp, "run_b")

        manifest_a = splitter.build_shared_manifest(events, out_dir=out_a)
        manifest_b = splitter.build_shared_manifest(events, out_dir=out_b)

        for split in ("train", "val", "test"):
            self.assertEqual(
                manifest_a["splits"][split]["sha256"],
                manifest_b["splits"][split]["sha256"],
                f"{split} fingerprint differs across identical runs",
            )
            self.assertEqual(
                _sha256_file(os.path.join(out_a, f"{split}.jsonl")),
                _sha256_file(os.path.join(out_b, f"{split}.jsonl")),
            )
        # Manifest content (minus the out-dir-dependent absolute paths)
        # is identical across runs.
        for key in ("seed", "val_ratio", "test_ratio",
                    "total_lines", "total_groups", "leakage_checked"):
            self.assertEqual(manifest_a[key], manifest_b[key])
        for split in ("train", "val", "test"):
            for field in ("sha256", "lines", "groups"):
                self.assertEqual(
                    manifest_a["splits"][split][field],
                    manifest_b["splits"][split][field],
                )
        # A different seed produces a (different) valid assignment too.
        out_c = os.path.join(self.tmp, "run_c")
        splitter.build_shared_manifest(events, out_dir=out_c, seed=7)
        self.assertTrue(
            os.path.exists(os.path.join(out_c, "split_manifest.json"))
        )

    def test_time_ordered_cut_keeps_groups_intact(self):
        """Chronological mode cuts whole groups by first-seen order."""
        events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(events, n_projects=20, per=3)
        out = os.path.join(self.tmp, "time_run")

        stats = splitter.split_jsonl_events(
            events, out, time_ordered=True, val_ratio=0.1, test_ratio=0.1
        )
        self.assertTrue(stats["group_split"])
        # 20 groups, 10% val + 10% test -> 2 val, 2 test, 16 train groups.
        self.assertEqual(stats["group_counts"]["val"], 2)
        self.assertEqual(stats["group_counts"]["test"], 2)
        self.assertEqual(stats["group_counts"]["train"], 16)
        self.assertEqual(
            sum(stats["line_counts"].values()), 20 * 3
        )

    def test_shared_manifest_with_knowledge_db(self):
        """build_shared_manifest records knowledge.db stats (documents /
        chunks) alongside the split fingerprints."""
        events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(events, n_projects=10, per=4)
        db_path = os.path.join(self.tmp, "knowledge.db")
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE documents(
                id INTEGER PRIMARY KEY, source TEXT, lang TEXT,
                license TEXT, sha256 TEXT UNIQUE, title TEXT);
            CREATE TABLE chunks(
                id INTEGER PRIMARY KEY, doc_id INTEGER, chunk_idx INTEGER,
                text TEXT, token_est INTEGER, split TEXT);
            CREATE TABLE embeddings(
                chunk_id INTEGER PRIMARY KEY, dim INTEGER, vec BLOB);
            INSERT INTO documents(source, lang, license, sha256)
                VALUES ('synthetic', 'tr', 'MIT', 'abc123');
            INSERT INTO chunks(doc_id, chunk_idx, text, token_est, split)
                VALUES (1, 0, 'ornek govde', 3, 'train');
            """
        )
        conn.commit()
        conn.close()

        out = os.path.join(self.tmp, "db_run")
        manifest = splitter.build_shared_manifest(events, db_path=db_path, out_dir=out)

        self.assertTrue(manifest["leakage_checked"])
        self.assertTrue(manifest["db"]["exists"])
        self.assertEqual(manifest["db"]["documents"], 1)
        self.assertEqual(manifest["db"]["chunks"], 1)
        manifest_path = os.path.join(out, "split_manifest.json")
        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as fh:
            on_disk = json.load(fh)
        self.assertTrue(on_disk["leakage_checked"])


if __name__ == "__main__":
    unittest.main()