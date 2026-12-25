#!/usr/bin/env python3
"""Phase 9 Step 1A — offline unittest suite for the knowledge sidecar.

Runs completely offline (no internet, no pip installs). Uses only stdlib.

Run:  python3 -m unittest tools/knowledge/test_knowledge.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build_knowledge.py")
QUERY = os.path.join(HERE, "query_knowledge.py")
DYNAMIC = os.path.join(HERE, "dynamic_knowledge.py")
SEMANTIC = os.path.join(HERE, "semantic_eye.py")
RERANKER = os.path.join(HERE, "reranker.py")
EPISODIC = os.path.join(HERE, "episodic_store.py")

# Phase 18 Step 4D: import the episodic store module directly (stdlib only).
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import episodic_store as episodic  # noqa: E402

PY = sys.executable or "python3"

TR_TEXT = (
    "# Türkçe Doküman\n\n"
    "Kartol çekirdeği, saf Rust ile yazılmış olay güdümlü bir bilişsel "
    "sistemdir. Bu belge, Türkçe dilinde bilgi tabanı altyapısını test "
    "etmek için kullanılır. Sinir ağı eğitiminde çok dilli veri çok "
    "önemlidir ve bu corpus tam olarak bu amaç için hazırlanmıştır.\n\n"
    "Bilgi tabanı sorgulama aracı yalnızca standart kütüphane kullanır."
)

EN_TEXT = (
    "# English Document\n\n"
    "The Kartol core is an event-driven cognitive system written in pure "
    "Rust. This document exists to verify that the knowledge base ingests "
    "English markdown files correctly. Multilingual training data is "
    "essential for a robust offline SNN pipeline.\n\n"
    "The query tool uses only the Python standard library, so no heavy "
    "machine-learning packages are required at query time."
)


def run_build(local_dir: str, db_path: str, extra=()) -> subprocess.CompletedProcess:
    cmd = [PY, BUILD, "--db", db_path, "--local-dir", local_dir, *extra]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


class KnowledgeBuildTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.corpus = os.path.join(self.tmp, "corpus")
        os.makedirs(self.corpus)
        with open(os.path.join(self.corpus, "turkish.md"), "w", encoding="utf-8") as fh:
            fh.write(TR_TEXT)
        with open(os.path.join(self.corpus, "english.txt"), "w", encoding="utf-8") as fh:
            fh.write(EN_TEXT)
        self.db1 = os.path.join(self.tmp, "kb1.db")
        self.db2 = os.path.join(self.tmp, "kb2.db")

    def tearDown(self):
        self._tmp.cleanup()

    # 1. Deterministic ingestion & SHA-256 deduplication.
    def test_ingest_and_dedup(self):
        r = run_build(self.corpus, self.db1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("docs inserted:      2", r.stdout)

        conn = sqlite3.connect(self.db1)
        docs = conn.execute("SELECT source, lang FROM documents ORDER BY id").fetchall()
        conn.close()
        self.assertEqual(len(docs), 2)
        langs = {os.path.basename(s): l for s, l in docs}
        self.assertEqual(langs["turkish.md"], "tr")
        self.assertEqual(langs["english.txt"], "en")

        # Re-ingesting the same corpus into a fresh DB must skip duplicates.
        r2 = run_build(self.corpus, self.db1)  # same DB: everything is a duplicate
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("docs inserted:      0", r2.stdout)
        self.assertIn("dedup skipped:      2", r2.stdout)

    # 2. Document-level train/test split reproducibility with fixed seed.
    def test_split_reproducible(self):
        r1 = run_build(self.corpus, self.db1)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        r2 = run_build(self.corpus, self.db2)
        self.assertEqual(r2.returncode, 0, r2.stderr)

        def splits(db):
            conn = sqlite3.connect(db)
            rows = conn.execute(
                "SELECT d.source, c.chunk_idx, c.split "
                "FROM chunks c JOIN documents d ON d.id=c.doc_id "
                "ORDER BY d.source, c.chunk_idx"
            ).fetchall()
            conn.close()
            return rows

        self.assertEqual(splits(self.db1), splits(self.db2))
        # Every chunk of a document must share the same split (no leakage).
        conn = sqlite3.connect(self.db1)
        bad = conn.execute(
            "SELECT doc_id FROM chunks GROUP BY doc_id "
            "HAVING COUNT(DISTINCT split) > 1"
        ).fetchall()
        conn.close()
        self.assertEqual(bad, [])

    # 3. FTS5 search returns relevant TR and EN snippets (incl. punctuation queries).
    def test_fts_search(self):
        r = run_build(self.corpus, self.db1)
        self.assertEqual(r.returncode, 0, r.stderr)

        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "bilişsel sistem"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("lang=tr", out.stdout)

        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "cognitive Rust system"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("lang=en", out.stdout)

        # Punctuation-heavy query must not raise sqlite3.OperationalError.
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1,
             "--query", 'Rust! (pure) -- "event-driven"? *AND* NOT :'],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("Traceback", out.stderr)

        # Empty result path exits 0 with the documented message.
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "zzzqqxx-no-such-term"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("no matching knowledge chunks", out.stdout)

    # 4. --export-events writes valid JSONL with required fields.
    def test_export_events(self):
        events_path = os.path.join(self.tmp, "train_events.jsonl")
        r = run_build(self.corpus, self.db1,
                      extra=["--export-events", events_path, "--seed", "7"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.exists(events_path))

        conn = sqlite3.connect(self.db1)
        train_count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE split='train'"
        ).fetchone()[0]
        conn.close()

        with open(events_path, encoding="utf-8") as fh:
            lines = [ln for ln in fh if ln.strip()]
        self.assertEqual(len(lines), train_count)
        for ln in lines:
            ev = json.loads(ln)  # must be valid JSON
            for key in ("doc_id", "chunk_idx", "lang", "source", "text"):
                self.assertIn(key, ev)
            self.assertIsInstance(ev["chunk_idx"], int)
            self.assertIn(ev["lang"], ("tr", "en"))

    # 5. Query CLI clamps limit and handles a missing DB gracefully.
    def test_query_cli_robustness(self):
        run_build(self.corpus, self.db1)
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "Kartol", "--limit", "99"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        n_lines = len([ln for ln in out.stdout.splitlines() if ln.startswith("[")])
        self.assertLessEqual(n_lines, 10)

        missing = os.path.join(self.tmp, "nope.db")
        out = subprocess.run(
            [PY, QUERY, "--db", missing, "--query", "anything"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("not initialized", out.stdout)

    # 6. Phase 9 Step 1C — hybrid RRF search with synthetic 384D embeddings
    # (fully offline: no internet, no pip packages).
    def test_hybrid_rrf_retrieves_semantic_match_without_lexical_overlap(self):
        r = run_build(self.corpus, self.db1)
        self.assertEqual(r.returncode, 0, r.stderr)

        dim = 384
        qvec = [math.sin(i * 0.61) for i in range(dim)]
        # Turkish chunks get the query vector itself (cosine == 1.0); English
        # chunks get a deterministic but misaligned vector.
        en_vec = [math.sin(i * 0.37) for i in range(dim)]

        conn = sqlite3.connect(self.db1)
        rows = conn.execute(
            "SELECT c.id, d.lang FROM chunks c JOIN documents d ON d.id=c.doc_id"
        ).fetchall()
        conn.close()
        self.assertTrue(rows)
        conn = sqlite3.connect(self.db1)
        for cid, lang in rows:
            blob = struct.pack(f"<{dim}f", *(qvec if lang == "tr" else en_vec))
            conn.execute(
                "INSERT OR REPLACE INTO embeddings(chunk_id, dim, vec) "
                "VALUES (?, ?, ?)",
                (cid, dim, blob),
            )
        conn.commit()
        conn.close()

        # Query token with zero lexical overlap with the corpus: FTS5 and the
        # LIKE fallback both return nothing, so RRF must rank purely by the
        # semantic cosine list — the TR chunk (cosine 1.0) has to be #1.
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "zzzqqxx",
             "--query-vec-json", json.dumps(qvec)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("Traceback", out.stderr)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("[")]
        self.assertTrue(lines, out.stdout)
        self.assertIn("lang=tr", lines[0])

        # Malformed --query-vec-json degrades gracefully to FTS-only mode.
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "Kartol",
             "--query-vec-json", "not-json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("lang=", out.stdout)

    # 6b. Phase 17 Step 2A — --device defaults to cpu (0 MB VRAM red line)
    # and an unloadable embed model degrades cleanly to FTS5-only, exit 0.
    def test_query_embed_model_defaults_to_cpu_and_falls_back_cleanly(self):
        r = run_build(self.corpus, self.db1)
        self.assertEqual(r.returncode, 0, r.stderr)

        # Import the query CLI in-process so the CUDA_VISIBLE_DEVICES side
        # effect of embed_query() is observable (a subprocess would hide it).
        import importlib.util

        spec = importlib.util.spec_from_file_location("query_knowledge", QUERY)
        qk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qk)

        # Clear any inherited GPU visibility so the assertion below proves
        # the CLI itself sets it, not the ambient environment.
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

        import io
        from contextlib import redirect_stdout, redirect_stderr

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = qk.main(
                ["--db", self.db1, "--query", "Kartol",
                 "--embed-model", "nonexistent-local-model-xyz",
                 "--device", "cpu"]
            )
        self.assertEqual(code, 0)
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertIn("warning:", stderr.getvalue())
        # FTS5-only fallback still returns real results.
        lines = [ln for ln in stdout.getvalue().splitlines() if ln.startswith("[")]
        self.assertTrue(lines, stdout.getvalue())
        # 0 MB VRAM guarantee: CPU mode must hide GPUs from the process.
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")

    # 7. Phase 9 Step 1C — --lang / --source filters (FTS-only fallback path).
    def test_lang_filter(self):
        r = run_build(self.corpus, self.db1)
        self.assertEqual(r.returncode, 0, r.stderr)

        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "Kartol", "--lang", "tr"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("[")]
        self.assertTrue(lines, out.stdout)
        self.assertTrue(all("lang=tr" in ln for ln in lines), out.stdout)

        # --source substring filter narrows results to the Turkish document.
        out = subprocess.run(
            [PY, QUERY, "--db", self.db1, "--query", "Kartol",
             "--source", "turkish"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("[")]
        self.assertTrue(lines, out.stdout)
        self.assertTrue(all("turkish" in ln for ln in lines), out.stdout)

    # 8. Phase 9 Step 4A — cloud_pilot_runner.py offline dry-run (stdlib only).
    def test_cloud_pilot_runner_offline_dry_run(self):
        runner = os.path.join(HERE, "cloud_pilot_runner.py")
        self.assertTrue(os.path.exists(runner), "cloud_pilot_runner.py missing")
        work = os.path.join(self.tmp, "pilot_out")
        r = subprocess.run(
            [PY, runner, "--mode", "offline-dry-run",
             "--local-dir", self.corpus, "--work-dir", work],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)

        db_path = os.path.join(work, "knowledge.db")
        events_path = os.path.join(work, "train_events.jsonl")
        manifest_path = os.path.join(work, "pilot_manifest.json")
        for p in (db_path, events_path, manifest_path):
            self.assertTrue(os.path.exists(p), f"missing artifact: {p}")

        # Manifest is valid JSON and its hashes match the actual artifacts.
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest["mode"], "offline-dry-run")
        self.assertIn("knowledge_db", manifest["files"])
        self.assertIn("train_events", manifest["files"])
        for info in manifest["files"].values():
            self.assertTrue(os.path.exists(info["path"]), info["path"])
            with open(info["path"], "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            self.assertEqual(digest, info["sha256"], info["path"])

        # The DB actually contains train chunks; the event stream is valid JSONL.
        conn = sqlite3.connect(db_path)
        try:
            n_train = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE split='train'").fetchone()[0]
        finally:
            conn.close()
        self.assertGreater(n_train, 0)
        with open(events_path, encoding="utf-8") as fh:
            events = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertTrue(events, "event stream is empty")
        self.assertIn("text", events[0])

        # Laptop integration commands are printed for copy-paste.
        self.assertIn("cp knowledge.db", r.stdout)
        self.assertIn("kartol-train", r.stdout)


class Phase9BugfixRegressionTest(unittest.TestCase):
    """Regression guards for the Phase 9 pre-training bugfix (task-9)."""

    def test_hf_pilot_sources_use_verified_dataset_ids(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_knowledge", BUILD)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ids = {repo for _s, _l, _lab, repo, _cfg, _lic in mod.HF_PILOT_SOURCES}
        for good in ("ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0",
                     "HuggingFaceTB/smollm-corpus",
                     "HuggingFaceFW/fineweb-edu"):
            self.assertIn(good, ids)
        for bad in ("cosmosturkish/cosmos_tv3_tr", "maxadler/babyLM"):
            self.assertNotIn(bad, ids)
        self.assertAlmostEqual(sum(s for s, *_ in mod.HF_PILOT_SOURCES), 1.0)

    def test_verified_hf_sources_have_configs_and_licenses(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_knowledge", BUILD)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        by_repo = {
            repo: (share, lang, label, cfg, lic)
            for share, lang, label, repo, cfg, lic in mod.HF_PILOT_SOURCES
        }
        self.assertEqual(len(by_repo), 3)
        self.assertAlmostEqual(sum(s for s, *_ in mod.HF_PILOT_SOURCES), 1.0)
        self.assertEqual(by_repo["ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0"][3], None)
        self.assertEqual(by_repo["ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0"][4], "CC-BY-4.0")
        self.assertEqual(by_repo["HuggingFaceTB/smollm-corpus"][3], "cosmopedia-v2")
        self.assertEqual(by_repo["HuggingFaceTB/smollm-corpus"][4], "ODC-By-1.0")
        self.assertEqual(by_repo["HuggingFaceFW/fineweb-edu"][3], "sample-10BT")
        self.assertEqual(by_repo["HuggingFaceFW/fineweb-edu"][4], "ODC-By-1.0")

    def test_nfc_normalization_and_quality_filter(self):
        import importlib.util
        import unicodedata
        spec = importlib.util.spec_from_file_location("build_knowledge", BUILD)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        decomposed = "Tu\u0308rkc\u0327e I\u0307stanbul o\u0308g\u0306renme " * 6
        norm = mod.normalize_text(decomposed)
        self.assertEqual(norm, unicodedata.normalize("NFC", norm))
        self.assertIn("İstanbul", norm)
        self.assertTrue(mod.is_acceptable_text(norm, min_chars=80))
        self.assertFalse(mod.is_acceptable_text("short text", min_chars=80))
        self.assertFalse(mod.is_acceptable_text("abc\x00def" * 20, min_chars=10))
        self.assertFalse(mod.is_acceptable_text("\x07\x08\x0b" * 40, min_chars=10))

    def test_quota_excludes_duplicates_and_resumes_progress(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_knowledge", BUILD)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "resume.db")
            conn = mod.open_db(db)
            try:
                doc1 = "First unique educational document about spiking neural networks and plasticity. " * 2
                doc2 = "Second unique educational document about neuromodulators and homeostasis. " * 2
                doc3 = "Third unique educational document about basal ganglia competition and replay. " * 2
                stream = [
                    {"text": doc1},
                    {"text": doc1},  # duplicate: must NOT count toward quota
                    {"text": "tiny"},  # too short: must NOT count toward quota
                    {"text": doc2},
                    {"text": doc3},
                ]
                counter, mode = mod.make_token_counter("estimate")
                self.assertEqual(mode, "char_estimate_fallback")
                # First run stops after accepting doc1 + doc2 (target = tokens(doc1) + 1)
                t1 = counter(mod.normalize_text(doc1))
                ins1, skp1 = mod.ingest_stream_source(
                    conn, stream, source_key="hf:test", lang="en", label="test",
                    license_str="ODC-By-1.0", target_tokens=t1 + 1,
                    token_counter=counter, min_chars=80, resume=True,
                )
                self.assertEqual(ins1, 2)
                self.assertEqual(skp1, 2)
                row = conn.execute(
                    "SELECT rows_seen, tokens_accepted, docs_inserted FROM ingest_progress WHERE source='hf:test'"
                ).fetchone()
                self.assertEqual(row[0], 4)  # saw doc1, dup, tiny, doc2
                self.assertEqual(row[2], 2)
                # Second run with higher quota resumes at row 4 and ingests doc3 without double-counting
                ins2, skp2 = mod.ingest_stream_source(
                    conn, stream, source_key="hf:test", lang="en", label="test",
                    license_str="ODC-By-1.0", target_tokens=row[1] + 500,
                    token_counter=counter, min_chars=80, resume=True,
                )
                self.assertEqual(ins2, 1)
                self.assertEqual(skp2, 0)
                row2 = conn.execute(
                    "SELECT rows_seen, docs_inserted FROM ingest_progress WHERE source='hf:test'"
                ).fetchone()
                self.assertEqual(row2, (5, 3))
            finally:
                conn.close()

    def test_urchin_trainer_uses_next_token_target(self):
        src_path = os.path.join(os.path.dirname(HERE), "urchin", "train_urchin.py")
        with open(src_path, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("tokens[:, t + 1]", src)
        self.assertNotIn("tokens[:, t])", src)
        self.assertIn("for t in range(seq_len - 1):", src)
        self.assertIn("seq_len must be >= 2", src)

    def test_urchin_byte256_tokenizer_matches_utf8_bytes(self):
        # Phase 10 Step 1B: ByteTokenizer is stdlib-only (no torch import at
        # module level) and must match Rust `str::as_bytes()` bit-for-bit.
        src_path = os.path.join(os.path.dirname(HERE), "urchin", "train_urchin.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_urchin", src_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tok = mod.ByteTokenizer()
        self.assertEqual(tok.vocab_size, 256)
        text = "Türkçe İstanbul ğüşiöç"
        self.assertEqual(tok.build(text), 256)
        self.assertEqual(tok.encode(text), list(text.encode("utf-8")))
        # Multi-byte Turkish characters must expand to >1 UTF-8 byte each
        # (lossless parity with the Rust daemon's byte streaming).
        self.assertGreater(len(tok.encode("İ")), 1)
        self.assertGreater(len(tok.encode("ğ")), 1)

    def test_urchin_event_stream_loader_reads_jsonl(self):
        # Phase 17 Step 3B: stdlib-only JSONL event-stream corpus loader —
        # must work without PyTorch and skip malformed records deterministically.
        src_path = os.path.join(os.path.dirname(HERE), "urchin", "train_urchin.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_urchin_evt", src_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train_events.jsonl")
            lines = ["{not json", "", json.dumps(["a", "list", "not", "an", "object"]),
                     json.dumps({"text": "   ", "label": ""}),
                     json.dumps({"event": "fallback event text"})]
            for i in range(30):
                lines.append(json.dumps({"text": f"event record number {i}", "label": "e2e"}))
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            train_text, val_text = mod.load_corpus_from_event_stream(path)
        self.assertTrue(train_text.strip())
        self.assertTrue(val_text.strip())
        # 31 usable records -> cut = int(31 * 0.9) = 27 train / 4 val lines.
        self.assertEqual(len(train_text.split("\n")), 27)
        self.assertEqual(len(val_text.split("\n")), 4)
        self.assertIn("fallback event text", train_text)
        self.assertIn("event record number 29", val_text)
        # Fewer than 10 usable records must fail cleanly (SystemExit).
        with tempfile.TemporaryDirectory() as tmp:
            small = os.path.join(tmp, "small.jsonl")
            with open(small, "w", encoding="utf-8") as fh:
                fh.write('{"text": "only one"}\n')
            with self.assertRaises(SystemExit):
                mod.load_corpus_from_event_stream(small)

    def test_parallel_local_ingest_is_bit_identical_to_single_worker(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            corpus_20 = os.path.join(tmp_dir, "corpus_20")
            os.makedirs(corpus_20, exist_ok=True)
            for i in range(20):
                with open(os.path.join(corpus_20, f"doc_{i:02d}.txt"), "w", encoding="utf-8") as fh:
                    fh.write(f"Document {i} about spiking neural networks and plasticity.\n" * 5)

            db1 = os.path.join(tmp_dir, "w1.db")
            ev1 = os.path.join(tmp_dir, "w1.jsonl")
            db4 = os.path.join(tmp_dir, "w4.db")
            ev4 = os.path.join(tmp_dir, "w4.jsonl")

            r1 = subprocess.run(
                [PY, BUILD, "--local-dir", corpus_20, "--db", db1,
                 "--workers", "1", "--export-events", ev1],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)

            r4 = subprocess.run(
                [PY, BUILD, "--local-dir", corpus_20, "--db", db4,
                 "--workers", "4", "--export-events", ev4],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)

            with open(ev1, "rb") as f1, open(ev4, "rb") as f4:
                self.assertEqual(
                    hashlib.sha256(f1.read()).hexdigest(),
                    hashlib.sha256(f4.read()).hexdigest(),
                )

            c1 = sqlite3.connect(db1)
            c4 = sqlite3.connect(db4)
            try:
                self.assertEqual(
                    c1.execute("SELECT id, sha256 FROM documents ORDER BY id").fetchall(),
                    c4.execute("SELECT id, sha256 FROM documents ORDER BY id").fetchall(),
                )
                self.assertEqual(
                    c1.execute("SELECT id, split FROM chunks ORDER BY id").fetchall(),
                    c4.execute("SELECT id, split FROM chunks ORDER BY id").fetchall(),
                )
            finally:
                c1.close()
                c4.close()

    def test_cloud_pilot_profile_resolution(self):
        runner_path = os.path.join(HERE, "cloud_pilot_runner.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("cloud_pilot_runner", runner_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cpu_hw = mod.resolve_hardware_profile("auto", cpu_count=8, n_gpu=0)
        self.assertEqual(cpu_hw["profile"], "cpu")
        self.assertEqual(cpu_hw["device"], "cpu")
        self.assertEqual(cpu_hw["urchin_batch_size"], 16)

        local_hw = mod.resolve_hardware_profile("auto", cpu_count=16, n_gpu=1)
        self.assertEqual(local_hw["profile"], "local-gpu")
        self.assertEqual(local_hw["device"], "cuda:0")
        self.assertEqual(local_hw["workers"], 12)
        self.assertEqual(local_hw["urchin_batch_size"], 256)

        kaggle_hw = mod.resolve_hardware_profile("auto", cpu_count=4, n_gpu=2)
        self.assertEqual(kaggle_hw["profile"], "kaggle-2xt4")
        self.assertEqual(kaggle_hw["device"], "cuda:all")
        self.assertEqual(kaggle_hw["workers"], 4)
        self.assertEqual(kaggle_hw["urchin_batch_size"], 256)

        override_hw = mod.resolve_hardware_profile(
            "kaggle-2xt4", cpu_count=4, n_gpu=2, device="cuda:1", urchin_batch_size=64
        )
        self.assertEqual(override_hw["device"], "cuda:1")
        self.assertEqual(override_hw["urchin_batch_size"], 64)


class DynamicKnowledgeTest(unittest.TestCase):
    """Phase 17 Step 2B — writable dynamic knowledge DB roundtrip.

    Covers add / search / prune with deterministic `--now` overrides, TTL
    expiry, supersession, FTS integrity after prune, and the unified
    `[ÇEKİRDEK]` / `[DİNAMİK ...]` search output.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        self.db = os.path.join(self.tmp, "dynamic_knowledge.db")

    def run_dyn(self, cmd: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [PY, DYNAMIC, cmd, "--db", self.db, *args],
            capture_output=True, text=True, check=False,
        )

    # 1. add -> search (TTL + supersession) -> prune roundtrip.
    def test_add_search_prune_roundtrip(self):
        now = 1_700_000_000

        # id=1: already expired at `now` (created long ago, short TTL).
        r = self.run_dyn("add", "--text", "kartol bayat notu",
                         "--source", "unit_test", "--ttl-secs", "120",
                         "--now", str(now - 100_000))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("added dynamic entry id=1", r.stdout)

        # id=2: active for now, but superseded by id=3 right after.
        r = self.run_dyn("add", "--text", "kartol eski notu",
                         "--source", "unit_test", "--now", str(now))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("added dynamic entry id=2", r.stdout)

        # id=3: the live replacement entry.
        r = self.run_dyn("add", "--text", "kartol guncel notu",
                         "--source", "unit_test", "--supersedes", "2",
                         "--now", str(now))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("added dynamic entry id=3", r.stdout)

        # Search at `now`: only the active, unexpired, un-superseded row.
        r = self.run_dyn("search", "--query", "kartol", "--now", str(now))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("kartol guncel notu", r.stdout)
        self.assertNotIn("kartol bayat notu", r.stdout)
        self.assertNotIn("kartol eski notu", r.stdout)
        self.assertIn("TTL=", r.stdout)
        self.assertIn("güven=", r.stdout)

        # Prune deletes exactly the expired (id=1) and superseded (id=2) rows.
        r = self.run_dyn("prune", "--now", str(now))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("pruned 2 dynamic entries", r.stdout)

        conn = sqlite3.connect(self.db)
        try:
            ids = sorted(row[0] for row in conn.execute("SELECT id FROM dynamic_entries"))
        finally:
            conn.close()
        self.assertEqual(ids, [3])

        # FTS index must stay valid after the prune rebuild.
        r = self.run_dyn("search", "--query", "kartol", "--now", str(now))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("kartol guncel notu", r.stdout)

    # 2. Unified query CLI output tags core and dynamic rows separately.
    def test_unified_search_tags_core_and_dynamic(self):
        corpus = os.path.join(self.tmp, "corpus")
        os.makedirs(corpus)
        with open(os.path.join(corpus, "turkish.md"), "w", encoding="utf-8") as fh:
            fh.write(TR_TEXT)
        core_db = os.path.join(self.tmp, "knowledge.db")
        r = run_build(corpus, core_db)
        self.assertEqual(r.returncode, 0, r.stderr)

        # Seed the dynamic DB with the real clock (default TTL -> active).
        r = self.run_dyn("add", "--text", "kartol dinamik hafiza birimi eklendi",
                         "--source", "unit_test")
        self.assertEqual(r.returncode, 0, r.stderr)

        out = subprocess.run(
            [PY, QUERY, "--db", core_db, "--dynamic-db", self.db,
             "--query", "kartol", "--limit", "5"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("[ÇEKİRDEK]", out.stdout)
        self.assertIn("[DİNAMİK · ", out.stdout)
        self.assertIn("TTL=", out.stdout)
        self.assertIn("güven=", out.stdout)
        # Backward compatibility: attribution fields from Phase 9 remain.
        self.assertIn("lang=", out.stdout)
        self.assertIn("source=", out.stdout)
        self.assertLessEqual(len(out.stdout.strip().splitlines()), 5)

    # 3. Missing dynamic DB contributes no rows and never errors.
    def test_missing_dynamic_db_is_tolerated(self):
        corpus = os.path.join(self.tmp, "corpus")
        os.makedirs(corpus)
        with open(os.path.join(corpus, "turkish.md"), "w", encoding="utf-8") as fh:
            fh.write(TR_TEXT)
        core_db = os.path.join(self.tmp, "knowledge.db")
        r = run_build(corpus, core_db)
        self.assertEqual(r.returncode, 0, r.stderr)

        missing = os.path.join(self.tmp, "no_such_dynamic.db")
        out = subprocess.run(
            [PY, QUERY, "--db", core_db, "--dynamic-db", missing,
             "--query", "Kartol"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("[ÇEKİRDEK]", out.stdout)
        self.assertNotIn("[DİNAMİK", out.stdout)


class ProCurriculumTest(unittest.TestCase):
    """Phase 17 Step 3A — pro-curriculum profile: sources, schema extraction,
    near-dedup, self-repo ingest and cloud-runner wiring (all offline)."""

    def setUp(self):
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import build_knowledge as bk
        self.bk = bk
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    # 1. Source table: six weighted sources, valid licenses and schema kinds.
    def test_pro_curriculum_sources_weights_licenses_and_schemas(self):
        bk = self.bk
        sources = bk.PRO_CURRICULUM_SOURCES
        self.assertEqual(len(sources), 6)
        total = sum(s[0] for s in sources)
        self.assertAlmostEqual(total, 1.0, delta=1e-6)
        repo_ids = {s[3] for s in sources}
        self.assertEqual(len(repo_ids), 6)
        # Phase 18 Step 4A: healthy 6/6 source set (broken rLLM-FinQA and
        # convfinqa replaced; Toucan pinned to its "SFT" config).
        self.assertIn("Josephgflowers/Finance-Instruct-500k", repo_ids)
        self.assertIn("sujet-ai/Sujet-Finance-Instruct-177k", repo_ids)
        self.assertNotIn("rLLM/rLLM-FinQA-Dataset", repo_ids)
        self.assertNotIn("sharick008/convfinqa", repo_ids)
        toucan = [s for s in sources if s[3] == "Agent-Ark/Toucan-1.5M"]
        self.assertEqual(len(toucan), 1)
        self.assertEqual(toucan[0][4], "SFT")
        for s in sources:
            share, lang, label, repo_id, config_name, license_str, schema_kind = s
            self.assertGreater(share, 0.0)
            self.assertIn(lang, ("en", "tr"))
            self.assertTrue(label)
            self.assertTrue(license_str.strip())
            self.assertIn(schema_kind, ("text", "qa_cot", "finqa", "messages"))
        # Backward compatibility: the legacy pilot mix is untouched.
        self.assertEqual(len(bk.HF_PILOT_SOURCES), 3)

    # 2. Row extraction covers every curriculum schema kind.
    def test_extract_row_text_handles_all_curriculum_schemas(self):
        bk = self.bk
        # text schema: text / content fallback, empty -> None
        self.assertEqual(bk.extract_row_text({"text": "hello"}, "text"), "hello")
        self.assertEqual(bk.extract_row_text({"content": "hi"}, "text"), "hi")
        self.assertIsNone(bk.extract_row_text({"text": "   "}, "text"))
        # qa_cot schema
        cot = bk.extract_row_text(
            {"problem": "2+2?", "solution": "4"}, "qa_cot")
        self.assertIn("Problem:\n2+2?", cot)
        self.assertIn("Solution:\n4", cot)
        # finqa schema: pre_text list flattening + question + answer
        fin = bk.extract_row_text(
            {"pre_text": ["a", "b"], "question": "q?", "answer": "42"},
            "finqa")
        self.assertIn("a\nb", fin)
        self.assertIn("q?", fin)
        self.assertIn("42", fin)
        # messages schema: role/from + content/value turns
        msg = bk.extract_row_text(
            {"messages": [{"role": "user", "content": "hi"},
                          {"from": "gpt", "value": "hello"}]},
            "messages")
        self.assertIn("user: hi", msg)
        self.assertIn("gpt: hello", msg)
        # messages fallbacks: plain text, then prompt + response
        self.assertEqual(bk.extract_row_text(
            {"messages": [], "text": "plain"}, "messages"), "plain")
        self.assertEqual(bk.extract_row_text(
            {"prompt": "p", "response": "r"}, "messages"), "p\nr")

    # 2b. Phase 18 Step 4A: instruct-style user/assistant columns in both
    # "finqa" and "messages" schemas.
    def test_extract_row_text_supports_instruct_user_assistant_columns(self):
        bk = self.bk
        # finqa schema: user/assistant pair
        fin = bk.extract_row_text(
            {"user": "What was Apple's 2023 revenue?", "assistant": "383 billion USD"},
            "finqa")
        self.assertIn("What was Apple's 2023 revenue?", fin)
        self.assertIn("383 billion USD", fin)
        # finqa schema: user_prompt/output pair
        fin = bk.extract_row_text(
            {"user_prompt": "Define EBITDA.", "output": "Earnings before interest, taxes, depreciation and amortization."},
            "finqa")
        self.assertIn("Define EBITDA.", fin)
        self.assertIn("Earnings before interest", fin)
        # finqa schema: instruction/input/output triple
        fin = bk.extract_row_text(
            {"instruction": "Summarize.", "input": "Some quarterly report text.", "output": "A concise summary."},
            "finqa")
        self.assertIn("Summarize.", fin)
        self.assertIn("Some quarterly report text.", fin)
        self.assertIn("A concise summary.", fin)
        # messages schema: same three shapes without a turn list
        msg = bk.extract_row_text(
            {"user": "hi", "assistant": "hello"}, "messages")
        self.assertEqual(msg, "hi\nhello")
        msg = bk.extract_row_text(
            {"user_prompt": "Define EBITDA.", "output": "A profitability metric."},
            "messages")
        self.assertEqual(msg, "Define EBITDA.\nA profitability metric.")
        msg = bk.extract_row_text(
            {"instruction": "Summarize.", "input": "Report text.", "output": "Summary."},
            "messages")
        self.assertEqual(msg, "Summarize.\nSummary.")
        # Legacy precedence preserved: real messages turns win over flat pairs.
        msg = bk.extract_row_text(
            {"messages": [{"role": "user", "content": "turn"}], "user": "flat"},
            "messages")
        self.assertEqual(msg, "user: turn")

    # 3. Near-dedup: minor edits caught, unrelated docs kept.
    def test_near_dedup_catches_minor_edit_and_keeps_distinct_docs(self):
        bk = self.bk
        base = ("The quick brown fox jumps over the lazy dog near the "
                "river bank. " * 12)
        idx = bk.NearDedupIndex()
        self.assertFalse(idx.is_duplicate(base))
        edited = base.replace("quick brown fox", "quick-brown fox") \
            + " small edit at the end."
        self.assertTrue(idx.is_duplicate(edited))
        self.assertFalse(idx.is_duplicate(TR_TEXT))
        self.assertTrue(idx.is_duplicate(base))

    # 4. Self-repo ingest with a real (whitespace) token counter.
    def test_ingest_self_repo_and_real_token_counter(self):
        bk = self.bk
        repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(os.path.join(repo, "src"))
        os.makedirs(os.path.join(repo, "docs"))
        with open(os.path.join(repo, "src", "a.rs"), "w",
                  encoding="utf-8") as fh:
            fh.write(f"fn main() {{ println!(\"{TR_TEXT}\"); }}\n")
        with open(os.path.join(repo, "docs", "b.md"), "w",
                  encoding="utf-8") as fh:
            fh.write(TR_TEXT)
        db_path = os.path.join(self.tmp.name, "self.db")
        conn = bk.open_db(db_path)
        try:
            inserted, skipped = bk.ingest_self_repo(
                conn, repo, token_counter=lambda s: len(s.split()))
            self.assertEqual((inserted, skipped), (2, 0))
            rows = conn.execute(
                "SELECT source, license FROM documents ORDER BY source").fetchall()
            self.assertEqual(
                [r[0] for r in rows],
                ["kartol-self:docs/b.md", "kartol-self:src/a.rs"])
            self.assertTrue(all(r[1] == "MIT" for r in rows))
            # The custom counter must have been used: chunks.token_est equals
            # the whitespace-split word count of each stored chunk.
            chunks = conn.execute(
                "SELECT text, token_est FROM chunks").fetchall()
            self.assertTrue(chunks)
            for text, est in chunks:
                self.assertEqual(est, len(text.split()))
        finally:
            conn.close()

    # 5. Cloud runner: pro-curriculum mode wiring and hf-pilot compatibility.
    def test_cloud_pilot_runner_accepts_pro_curriculum_mode(self):
        import cloud_pilot_runner as cpr
        calls: list[tuple[str, list]] = []
        original_run = cpr.run
        try:
            cpr.run = lambda cmd, what: calls.append((what, list(cmd)))
            work = os.path.join(self.tmp.name, "pilot_out")
            rc = cpr.main(["--mode", "pro-curriculum",
                           "--profile", "kaggle-2xt4",
                           "--work-dir", work])
            self.assertEqual(rc, 0)
            build_calls = [c for what, c in calls if what == "knowledge build"]
            self.assertEqual(len(build_calls), 1)
            cmd = build_calls[0]
            self.assertIn("--profile", cmd)
            self.assertIn("pro-curriculum", cmd)
            self.assertIn("80000000", cmd)
            self.assertIn("--include-self-repo", cmd)
            self.assertNotIn("--hf-pilot", cmd)
            manifest_path = os.path.join(work, "pilot_manifest.json")
            self.assertTrue(os.path.exists(manifest_path))
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
            self.assertEqual(manifest["mode"], "pro-curriculum")
            self.assertEqual(manifest["max_tokens"], 80_000_000)
            self.assertEqual(len(manifest["sources"]), 6)
            repo_ids = {s["repo_id"] for s in manifest["sources"]}
            self.assertIn("HuggingFaceFW/fineweb-2", repo_ids)
            self.assertTrue(all("schema" in s for s in manifest["sources"]))

            calls.clear()
            rc = cpr.main(["--mode", "hf-pilot", "--work-dir", work])
            self.assertEqual(rc, 0)
            build_calls = [c for what, c in calls if what == "knowledge build"]
            self.assertEqual(len(build_calls), 1)
            cmd = build_calls[0]
            self.assertIn("--hf-pilot", cmd)
            self.assertIn("1000000", cmd)
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
            self.assertEqual(manifest["mode"], "hf-pilot")
            self.assertEqual(manifest["max_tokens"], 1_000_000)
            self.assertEqual(len(manifest["sources"]), 3)
        finally:
            cpr.run = original_run


class SemanticEye1024Test(unittest.TestCase):
    """Phase 18 Step 4B — 1024-D blockwise INT8 semantic eye contract."""

    @staticmethod
    def _load_semantic_eye():
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import importlib

        import semantic_eye  # noqa: PLC0415 - lazy test import

        return importlib.reload(semantic_eye)

    def test_semantic_eye_1024d_blockwise_int8_passes_cosine_099_gate(self):
        se = self._load_semantic_eye()
        vecs = se.mock_fp32_vectors(count=32, dim=1024)
        int8_vecs = [se.quantize_int8_blockwise(v) for v in vecs]
        deq = [se.dequantize_int8_blockwise(q, s) for (q, s) in int8_vecs]
        gate = se.verify_int8_cosine_gate(vecs, deq)
        self.assertTrue(gate.passed, f"gate failed: {gate}")
        self.assertGreater(gate.mean_cosine, 0.99)
        self.assertGreater(gate.min_cosine, se.MIN_SAMPLE_COSINE)
        self.assertEqual(gate.count, 32)

    def test_semantic_eye_gate_rejects_corrupted_quantization(self):
        se = self._load_semantic_eye()
        vecs = se.mock_fp32_vectors(count=32, dim=1024)
        int8_vecs = [se.quantize_int8_blockwise(v) for v in vecs]
        # Corrupt every other quantized vector so the gate must reject.
        corrupted = []
        for i, (q, s) in enumerate(int8_vecs):
            if i % 2 == 0:
                q = list(q)
                for j in range(0, len(q), 7):
                    q[j] = -q[j]
                corrupted.append((q, s))
            else:
                corrupted.append((q, s))
        deq = [se.dequantize_int8_blockwise(q, s) for (q, s) in corrupted]
        gate = se.verify_int8_cosine_gate(vecs, deq)
        self.assertFalse(gate.passed)

    def test_semantic_eye_cli_mock_gate_and_query_flag(self):
        # CLI mock gate exits 0 and reports a passing cosine gate.
        r = subprocess.run(
            [PY, SEMANTIC, "verify-gate", "--mock"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        payload = json.loads(r.stdout)
        self.assertTrue(payload["passed"])
        self.assertGreater(payload["mean_cosine"], 0.99)

        # Query CLI exposes the Phase 18 Step 4B flags.
        h = subprocess.run(
            [PY, QUERY, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(h.returncode, 0)
        self.assertIn("--onnx-model", h.stdout)
        self.assertIn("--embed-dim", h.stdout)


class RerankerGovernorTest(unittest.TestCase):
    """Phase 18 Step 4C — governor gate + offline top-20 mock rerank."""

    @staticmethod
    def _load_reranker():
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import importlib

        import reranker  # noqa: PLC0415 - lazy test import

        return importlib.reload(reranker)

    def test_reranker_governor_gate_and_mock_top20_rerank(self):
        rk = self._load_reranker()

        # 1. Deterministic HardwareGovernor gate.
        self.assertFalse(rk.should_run_reranker("Braked", 0.10))
        self.assertFalse(rk.should_run_reranker("Healthy", 0.75))  # >= 75% CPU
        self.assertFalse(rk.should_run_reranker("Warning", 0.90))
        self.assertTrue(rk.should_run_reranker("Healthy", 0.20))
        self.assertTrue(rk.should_run_reranker("Warning", 0.74))

        # 2. Mock top-20 rerank: 25 fused candidates where lexical coverage
        #    order differs from the incoming (RRF) order; the reranker must
        #    cap at RERANK_TOP_K and surface the best-covered chunk first.
        query = "alpha beta gamma delta"
        q_tokens = {"alpha", "beta", "gamma", "delta"}
        fused = []
        for cid in range(25):
            if cid == 0:
                text = "alpha beta gamma delta all four terms present"
            else:
                text = "alpha " + ("filler " * (cid + 1))  # only 1/4 coverage
            fused.append((1.0 / (cid + 1), (cid + 100, "en", "src.md", 0.0, text)))
        reranked = rk.mock_lexical_rerank(query, fused)
        self.assertEqual(len(reranked), rk.RERANK_TOP_K)  # capped at top-20
        self.assertEqual(reranked[0][1][0], 100)  # full-coverage chunk first
        # Remaining slots keep RRF order among equal-coverage candidates.
        self.assertEqual([row[0] for row in (r[1] for r in reranked[1:])],
                         list(range(101, 120)))

        # 3. CLI end-to-end: built DB, --mock rerank exits 0 with core rows;
        #    Braked governor state skips the reranker (stderr note, exit 0).
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus")
            os.makedirs(corpus)
            with open(os.path.join(corpus, "doc.md"), "w", encoding="utf-8") as fh:
                fh.write(TR_TEXT)
            db = os.path.join(tmp, "kb.db")
            b = run_build(corpus, db)
            self.assertEqual(b.returncode, 0, b.stderr)

            ok = subprocess.run(
                [PY, RERANKER, "--db", db, "--query", "bilişsel sistem",
                 "--mock", "--governor-state", "Healthy"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("[ÇEKİRDEK]", ok.stdout)
            self.assertIn("lang=tr", ok.stdout)

            braked = subprocess.run(
                [PY, RERANKER, "--db", db, "--query", "bilişsel sistem",
                 "--mock", "--governor-state", "Braked"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(braked.returncode, 0, braked.stderr)
            self.assertIn("reranker skipped", braked.stderr)
            self.assertIn("[ÇEKİRDEK]", braked.stdout)


class EpisodicStoreTests(unittest.TestCase):
    """Phase 18 Step 4D — episodic SQLite store + autobiographical summary."""

    def test_episodic_store_record_delayed_reward_and_fts_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "episodic.db")
            conn = episodic.open_episodic_db(db)
            try:
                t0 = 1_000_000
                # Kaydet: doğrulanmış keşif olayı (daemon'ın yerel nedensel
                # atıf yolu `--verified 1` ile yazar).
                eid = episodic.record_event(
                    conn,
                    observation="oda sessiz, yeni pencere açıldı",
                    prediction="keşif bilgilere yol açacak",
                    confidence=0.7,
                    action="N_EXPLORE",
                    outcome="pending",
                    prediction_error=0.3,
                    t_us=t0,
                    evidence_verified=True,
                )
                self.assertIsInstance(eid, int)
                # ~45 sn sonra gecikmeli ödül: kullanıcı onayı geldi.
                ok = episodic.resolve_delayed_reward(
                    conn,
                    event_id=eid,
                    reward=0.8,
                    user_correction="kullanıcı keşfi onayladı",
                    verified=True,
                    resolved_at_us=t0 + 45_000_000,
                )
                self.assertTrue(ok)
                row = conn.execute(
                    "SELECT * FROM episodic_events WHERE event_id = ?", (eid,)
                ).fetchone()
                self.assertEqual(row["delayed_reward"], 0.8)
                self.assertEqual(row["resolved_at_us"], t0 + 45_000_000)
                self.assertEqual(row["evidence_verified"], 1)
                # FTS5 sorgusu olayı bulmalı (token tırnaklara sarılır).
                hits = episodic.query_events(conn, "keşif", limit=5)
                self.assertIn(eid, [h["event_id"] for h in hits])
                # CLI uçtan uca: record `event_id=` basar, resolve-reward çalışır.
                rec = subprocess.run(
                    [PY, EPISODIC, "record", "--db", db,
                     "--observation", "CLI olay", "--prediction", "CLI tahmin",
                     "--confidence", "0.5", "--action", "N_OBSERVE",
                     "--outcome", "success", "--prediction-error", "0.5",
                     "--verified", "1"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(rec.returncode, 0, rec.stderr)
                self.assertTrue(rec.stdout.startswith("event_id="), rec.stdout)
                cli_eid = int(rec.stdout.strip().split("=", 1)[1])
                res = subprocess.run(
                    [PY, EPISODIC, "resolve-reward", "--db", db,
                     "--event-id", str(cli_eid), "--reward", "0.9"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("resolved=1", res.stdout)
            finally:
                conn.close()

    def test_episodic_store_autobiographical_summary_marks_unverified(self):
        # WIREHEAD KORUMASI: doğrulanmamış girdiler `[unverified]` olarak
        # işaretlenir ve doğrulanmış başarı sayacına katılmaz.
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "episodic.db")
            conn = episodic.open_episodic_db(db)
            try:
                episodic.record_event(
                    conn,
                    observation="gerçek doğrulanmış başarı",
                    prediction="tahmin",
                    confidence=0.9,
                    action="N_CONSOLIDATE",
                    outcome="success",
                    prediction_error=0.1,
                    t_us=100,
                    evidence_verified=True,
                )
                episodic.record_event(
                    conn,
                    observation="ham doğrulanmamış LLM iddiası",
                    prediction="tahmin",
                    confidence=0.2,
                    action="N_OBSERVE",
                    outcome="failure",
                    prediction_error=0.8,
                    t_us=200,
                    evidence_verified=False,
                )
                summary = episodic.build_autobiographical_summary(conn, limit=10)
                self.assertIn("verified=1", summary)
                self.assertIn("unverified=1", summary)
                self.assertIn("- [verified]", summary)
                self.assertIn("- [unverified]", summary)
                # Doğrulanmamış metin YALNIZCA [unverified] satırında görünür;
                # doğrulanmış satıra asla sızmaz (wirehead koruması).
                verified_lines = [
                    ln for ln in summary.splitlines() if ln.startswith("- [verified]")
                ]
                self.assertEqual(len(verified_lines), 1)
                self.assertIn("gerçek doğrulanmış başarı", verified_lines[0])
                self.assertNotIn("ham doğrulanmamış", verified_lines[0])
                unverified_lines = [
                    ln for ln in summary.splitlines() if ln.startswith("- [unverified]")
                ]
                self.assertEqual(len(unverified_lines), 1)
                self.assertIn("ham doğrulanmamış", unverified_lines[0])
            finally:
                conn.close()

    def test_reranker_precomputed_rust_hnsw_hits_and_dynamic_db(self):
        """Phase 18.2: reranker.py accepts precomputed Rust --hnsw-hits-json
        (skipping Python KHNSW load) and merges active --dynamic-db rows."""
        import dynamic_knowledge as dyn
        with tempfile.TemporaryDirectory() as tmp:
            core_db = os.path.join(tmp, "knowledge.db")
            conn = sqlite3.connect(core_db)
            conn.executescript("""
                CREATE TABLE documents(id INTEGER PRIMARY KEY, source TEXT NOT NULL, lang TEXT NOT NULL, license TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL, title TEXT);
                CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL, chunk_idx INTEGER NOT NULL, text TEXT NOT NULL, token_est INTEGER NOT NULL, split TEXT NOT NULL);
                CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='unicode61');
            """)
            conn.execute("INSERT INTO documents VALUES (1, 'rust_hnsw.md', 'en', 'MIT', 'h1', 'HNSW')")
            conn.execute("INSERT INTO chunks VALUES (42, 1, 0, 'pure rust semantic vector hit without lexical overlap', 8, 'train')")
            conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (42, 'pure rust semantic vector hit without lexical overlap')")
            conn.commit()
            conn.close()

            dyn_db = os.path.join(tmp, "dynamic_knowledge.db")
            dconn = dyn.open_db(dyn_db)
            try:
                dyn.add_entry(dconn, "kartol phase18 live observation", source="daemon", ttl_secs=3600, confidence=0.95, lang="en")
            finally:
                dconn.close()

            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(HERE, "reranker.py"),
                    "--db", core_db,
                    "--dynamic-db", dyn_db,
                    "--query", "kartol phase18",
                    "--hnsw-hits-json", "[[42, 0.9876]]",
                    "--mock",
                    "--limit", "5",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[ÇEKİRDEK]", proc.stdout)
            self.assertIn("pure rust semantic vector hit", proc.stdout)
            self.assertIn("[DİNAMİK", proc.stdout)
            self.assertIn("kartol phase18 live observation", proc.stdout)


if __name__ == "__main__":
    unittest.main()