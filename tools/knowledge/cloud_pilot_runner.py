#!/usr/bin/env python3
"""KARTOL Phase 9 — Cloud pilot runner (Step 4A, finalization).

Single, clean entry-point designed to run on Kaggle (2xT4), Colab Pro
(A100/L4) — or locally — to produce the full Phase 9 artifact set:

  1. `knowledge.db`       — fixed-seed pilot knowledge database
                            (offline-dry-run: `--local-dir` .txt/.md ingest,
                             stdlib only; hf-pilot: 40% TR + 40% EN + 20% EN
                             HuggingFace mix via `build_knowledge.py`),
  2. `train_events.jsonl` — deterministic event stream for `kartol-train`,
  3. `urchin.bin`         — optional URCHIN sequence weights
                            (`--train-urchin`, requires PyTorch),
  4. `pilot_manifest.json`— file sizes, SHA-256 hashes, elapsed time.

It then prints the exact copy-paste commands to bring everything back to
the local kartol-core laptop.

Examples:
  # Offline dry-run (stdlib only, no network, no GPU):
  python3 tools/knowledge/cloud_pilot_runner.py \
      --mode offline-dry-run --local-dir ./my_corpus --work-dir ./kartol_pilot_out

  # Full cloud pilot on Kaggle/Colab:
  python3 tools/knowledge/cloud_pilot_runner.py \
      --mode hf-pilot --max-tokens 1000000 --with-embeddings --train-urchin
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build_knowledge.py")
URCHIN_TRAINER = os.path.normpath(
    os.path.join(HERE, "..", "urchin", "train_urchin.py"))
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

PY = sys.executable or "python3"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, what):
    print(f"[pilot] running {what}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        print(f"error: {what} failed with exit code {r.returncode}",
              file=sys.stderr)
        sys.exit(r.returncode)
    print(f"[pilot] {what} done in {time.time() - t0:.1f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", default="./kartol_pilot_out",
                    help="output directory (default ./kartol_pilot_out)")
    ap.add_argument("--mode", choices=["offline-dry-run", "hf-pilot"],
                    default="offline-dry-run",
                    help="offline-dry-run: stdlib-only local ingest; "
                         "hf-pilot: streaming HuggingFace pilot mix")
    ap.add_argument("--local-dir",
                    help="corpus directory for --mode offline-dry-run")
    ap.add_argument("--max-tokens", type=int, default=1_000_000,
                    help="token budget for --mode hf-pilot (default 1000000)")
    ap.add_argument("--seed", type=int, default=42,
                    help="deterministic seed (default 42)")
    ap.add_argument("--with-embeddings", action="store_true",
                    help="compute 384D MiniLM embeddings on GPU/CPU")
    ap.add_argument("--train-urchin", action="store_true",
                    help="also train URCHIN weights (requires PyTorch)")
    args = ap.parse_args(argv)

    if args.mode == "offline-dry-run" and not args.local_dir:
        ap.error("--mode offline-dry-run requires --local-dir <corpus>")

    work = os.path.abspath(args.work_dir)
    os.makedirs(work, exist_ok=True)
    db_path = os.path.join(work, "knowledge.db")
    events_path = os.path.join(work, "train_events.jsonl")
    urchin_path = os.path.join(work, "urchin.bin")
    manifest_path = os.path.join(work, "pilot_manifest.json")

    t_start = time.time()

    # ---- 1+2. knowledge.db + train_events.jsonl ---------------------------
    build_cmd = [PY, BUILD, "--db", db_path,
                 "--seed", str(args.seed),
                 "--export-events", events_path]
    if args.mode == "offline-dry-run":
        build_cmd += ["--local-dir", os.path.abspath(args.local_dir)]
    else:
        build_cmd += ["--hf-pilot", "--max-tokens", str(args.max_tokens)]
    if args.with_embeddings:
        build_cmd += ["--embed-model", EMBED_MODEL]
    run(build_cmd, "knowledge build")

    # ---- 3. optional URCHIN training ---------------------------------------
    ran_urchin = False
    if args.train_urchin:
        run([PY, URCHIN_TRAINER, "--db", db_path,
             "--out", urchin_path, "--seed", str(args.seed)],
            "URCHIN training")
        ran_urchin = True

    # ---- 4. manifest --------------------------------------------------------
    elapsed = time.time() - t_start
    files = {}
    for name, path in [("knowledge_db", db_path),
                       ("train_events", events_path),
                       ("urchin_bin", urchin_path)]:
        if os.path.exists(path):
            files[name] = {
                "path": path,
                "size_bytes": os.path.getsize(path),
                "sha256": sha256_of_file(path),
            }
    manifest = {
        "mode": args.mode,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "with_embeddings": bool(args.with_embeddings),
        "train_urchin": ran_urchin,
        "elapsed_seconds": round(elapsed, 2),
        "files": files,
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    # ---- laptop integration commands ----------------------------------------
    print()
    print("=== pilot complete — bring the artifacts back to your laptop ===")
    print(f"manifest: {manifest_path}")
    for name, info in files.items():
        print(f"  {name:14s} {info['size_bytes']:>12,} bytes  "
              f"sha256={info['sha256'][:16]}...")
    print()
    print("# 1) copy artifacts from the cloud session to the laptop, then:")
    print("  cp knowledge.db ~/.local/state/kartol/knowledge.db")
    if ran_urchin:
        print("  cp urchin.bin ~/.local/state/kartol/urchin.bin")
    print()
    print("# 2) pretrain the SNN from the exported events (offline, CPU):")
    print("  cargo run --release --bin kartol-train -- \\")
    print("      --events train_events.jsonl \\")
    print("      --out ~/.local/state/kartol/kartol.chk")
    print()
    print("# 3) run the daemon with knowledge search + URCHIN sequence organ:")
    print("  cargo run --release --bin kartol-daemon -- \\")
    print("      --urchin-weights ~/.local/state/kartol/urchin.bin")
    print()
    print(f"total elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())