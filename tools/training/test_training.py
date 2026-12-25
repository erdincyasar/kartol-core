#!/usr/bin/env python3
"""Phase 18 Step 5A (u-18-5-a) + 5B (u-18-5-b) tests for the training
pipeline.

Pure stdlib `unittest`; runs fully offline with 0 MB VRAM. Covers:
  * zero group leakage across train/val/test (60 projects x 10 events),
  * deterministic reproducibility with a fixed seed (bit-identical
    split files + manifest SHA-256 fingerprints),
  * chronological group cut (`time_ordered`) keeping groups intact,
  * shared `split_manifest.json` generation over `knowledge.db` +
    `train_events.jsonl` with `leakage_checked == True`,
  * embedding dry-run: 1024D synthetic vectors, cosine gate > 0.99 and
    the KEMB1024 INT8 pack (Step 5B).
"""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import split_dataset as splitter  # noqa: E402
import train_embedding_qwen3 as trainer  # noqa: E402
import train_world_model_distill as wmdist  # noqa: E402
import train_reward_critic as critic  # noqa: E402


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


class TrainEmbeddingDryRunTests(unittest.TestCase):
    """Step 5B: dry-run pipeline over a shared split manifest."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kartol_embed_")
        self.events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(self.events, n_projects=8, per=3)
        self.out = os.path.join(self.tmp, "splits")
        self.manifest = os.path.join(
            self.tmp, "split_manifest.json"
        )
        shutil.copy(
            splitter.build_shared_manifest(
                self.events, out_dir=self.out
            )["manifest_path"],
            self.manifest,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_train_embedding_qwen3_dry_run_1024d_and_cosine_gate(self):
        """--dry-run produces a 1024D eval report with mean cosine
        > 0.99 and a KEMB1024 INT8 pack, using only the stdlib."""
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "train_embedding_qwen3.py"),
                "--manifest",
                self.manifest,
                "--out-dir",
                self.out,
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        report_path = os.path.join(self.out, "embedding_eval_report.json")
        pack_path = os.path.join(self.out, "embeddings_1024d_int8.bin")
        self.assertTrue(os.path.exists(report_path))
        self.assertTrue(os.path.exists(pack_path))

        with open(report_path, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["model"], trainer.BASE_MODEL)
        self.assertEqual(report["dim"], 1024)
        self.assertGreater(report["mean_cosine"], trainer.COSINE_GATE_MIN)
        self.assertGreater(report["min_cosine"], 0.98)
        self.assertTrue(report["gate_passed"])
        self.assertEqual(report["pack"]["magic"], "KEMB1024")
        self.assertEqual(report["pack"]["count"], report["count"])

        # INT8 pack starts with the KEMB1024 magic and round-trips.
        with open(pack_path, "rb") as fh:
            self.assertEqual(fh.read(8), trainer.INT8_MAGIC)
        doc_ids, vectors = trainer.load_int8_embedding_pack(pack_path)
        self.assertEqual(len(doc_ids), report["count"])
        self.assertEqual(len(vectors), report["count"])
        for vec in vectors:
            self.assertEqual(len(vec), 1024)


class WorldModelDistillDryRunTests(unittest.TestCase):
    """Step 5C: offline dry-run + KWMST01 student weights verification."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kartol_wmdist_")
        self.events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(self.events, n_projects=8, per=3)
        self.manifest = os.path.join(self.tmp, "split_manifest.json")
        shutil.copy(
            splitter.build_shared_manifest(
                self.events, out_dir=os.path.join(self.tmp, "splits")
            )["manifest_path"],
            self.manifest,
        )
        self.out = os.path.join(self.tmp, "distill")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_train_world_model_distill_dry_run_writes_valid_student_weights_bin(self):
        """--dry-run writes a valid KWMST01 bin; verify checks magic,
        18-2B/18-3A capacities and the FNV-1a checksum; a single
        corrupted byte must be rejected."""
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "train_world_model_distill.py"),
                "--manifest",
                self.manifest,
                "--out-dir",
                self.out,
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        bin_path = os.path.join(self.out, "student_weights.bin")
        report_path = os.path.join(
            self.out, "world_model_distill_report.json"
        )
        self.assertTrue(os.path.exists(bin_path))
        self.assertTrue(os.path.exists(report_path))

        with open(bin_path, "rb") as fh:
            self.assertEqual(fh.read(8), wmdist.STUDENT_MAGIC)
        info = wmdist.verify_student_weights_bin(bin_path)
        self.assertEqual(info["latent_dim"], 512)
        self.assertEqual(info["event_dim"], 256)
        self.assertEqual(info["action_dim"], 64)
        self.assertEqual(info["rank"], 64)
        self.assertEqual(info["snn_neurons"], 65_536)
        self.assertEqual(info["snn_synapses"], 1_048_576)
        self.assertEqual(info["synapse_count"], 4096)

        with open(report_path, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["checksum"], info["checksum"])

        # Flip one payload byte -> checksum mismatch must raise.
        with open(bin_path, "r+b") as fh:
            fh.seek(wmdist.HEADER_STRUCT.size + 100)
            b = fh.read(1)
            fh.seek(wmdist.HEADER_STRUCT.size + 100)
            fh.write(bytes([b[0] ^ 0xFF]))
        with self.assertRaises(ValueError):
            wmdist.verify_student_weights_bin(bin_path)


class RewardCriticDryRunTests(unittest.TestCase):
    """Step 5D: offline dry-run + KCRIT01/KCALB01 verification."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kartol_critic_")
        self.events = os.path.join(self.tmp, "train_events.jsonl")
        _write_synthetic_events(self.events, n_projects=8, per=3)
        self.manifest = os.path.join(self.tmp, "split_manifest.json")
        shutil.copy(
            splitter.build_shared_manifest(
                self.events, out_dir=os.path.join(self.tmp, "splits")
            )["manifest_path"],
            self.manifest,
        )
        self.out = os.path.join(self.tmp, "critic")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_train_reward_critic_dry_run_exports_valid_bins_and_improves_brier(self):
        """--dry-run exports valid KCRIT01/KCALB01 bins, meets the
        KCC-GATE-2 targets (ECE <= 0.08, >= 15% Brier improvement)
        and rejects a single corrupted byte via the checksum."""
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "train_reward_critic.py"),
                "--manifest",
                self.manifest,
                "--out-dir",
                self.out,
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        critic_path = os.path.join(self.out, "critic_weights.bin")
        calib_path = os.path.join(self.out, "calibration_bins.bin")
        report_path = os.path.join(self.out, "critic_eval_report.json")
        for p in (critic_path, calib_path, report_path):
            self.assertTrue(os.path.exists(p), p)

        with open(critic_path, "rb") as fh:
            self.assertEqual(fh.read(8), critic.CRITIC_MAGIC)
        with open(calib_path, "rb") as fh:
            self.assertEqual(fh.read(8), critic.CALIB_MAGIC)
        info = critic.verify_critic_and_calib_bins(critic_path, calib_path)
        self.assertEqual(info["critic"]["input_dim"], 512)
        self.assertEqual(info["critic"]["hidden_dim"], 256)
        self.assertEqual(info["critic"]["action_dim"], 8)
        self.assertEqual(info["calib"]["num_bins"], 16)
        self.assertEqual(len(info["calib"]["edges"]), 17)
        self.assertEqual(len(info["calib"]["calibrated_probs"]), 16)
        # Monotonicity guarantee of the exported mapping.
        probs = info["calib"]["calibrated_probs"]
        self.assertTrue(
            all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))
        )

        with open(report_path, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertTrue(report["dry_run"])
        self.assertLessEqual(report["calibrated_ece"], 0.08)
        self.assertGreaterEqual(report["brier_improvement_pct"], 15.0)
        self.assertTrue(report["gate_passed"])

        # Flip one payload byte in each bin -> checksum rejection.
        for path, hdr in ((critic_path, critic.CRITIC_HEADER.size),
                          (calib_path, critic.CALIB_HEADER.size)):
            with open(path, "r+b") as fh:
                fh.seek(hdr + 50)
                b = fh.read(1)
                fh.seek(hdr + 50)
                fh.write(bytes([b[0] ^ 0xFF]))
            with self.assertRaises(ValueError):
                critic.verify_critic_and_calib_bins(critic_path, calib_path)

    def test_fast_fnv1a_and_wm_student_loader_parity(self):
        """Phase 18.2: fast streaming C/Python FNV-1a updater matches _fnv1a64
        bit-for-bit across multi-chunk streams, and critic's KWMST01 transition
        loader unpacks all 5 exact WorldModel shapes cleanly."""
        updater = trainer._build_fast_fnv1a_updater()
        chunks = [b"kartol-chunk-1" * 97, b"\x00\xff\x80\x7f" * 256, b"end-tail"]
        stream_h = trainer.FNV64_OFFSET
        for c in chunks:
            stream_h = updater(c, stream_h)
        ref_h = trainer._fnv1a64(b"".join(chunks))
        self.assertEqual(stream_h, ref_h)

        # Build a real KWMST01 dry-run bin and unpack transition matrices in critic.
        wm_out = os.path.join(self.tmp, "wm_for_critic")
        wmdist.run_dry_run(self.manifest, wm_out, seed=7)
        bin_path = os.path.join(wm_out, "student_weights.bin")
        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        mats = critic._load_wm_transition_from_student_bin(bin_path)
        self.assertEqual(mats["v_z"].shape, (64, 512))
        self.assertEqual(mats["u_z"].shape, (512, 64))
        self.assertEqual(mats["w_o"].shape, (512, 256))
        self.assertEqual(mats["w_a"].shape, (512, 64))
        self.assertEqual(mats["b_z"].shape, (512,))


if __name__ == "__main__":
    unittest.main()