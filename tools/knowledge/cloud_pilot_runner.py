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

  # Pro-curriculum build (~65M-100M tokens) on Kaggle/Colab:
  python3 tools/knowledge/cloud_pilot_runner.py \
      --mode pro-curriculum --profile kaggle-2xt4 --max-tokens 80000000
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
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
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


def _probe_visible_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def resolve_hardware_profile(
    profile: str = "auto",
    cpu_count: int | None = None,
    n_gpu: int | None = None,
    device: str | None = None,
    workers: int = 0,
    embed_batch_size: int | None = None,
    urchin_batch_size: int | None = None,
    urchin_seq_len: int | None = None,
    amp: bool = False,
) -> dict:
    """Resolve hardware-aware defaults while honoring explicit CLI overrides."""
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    gpus = n_gpu if n_gpu is not None else _probe_visible_gpus()

    resolved_profile = profile
    if resolved_profile == "auto":
        if gpus >= 2:
            resolved_profile = "kaggle-2xt4"
        elif gpus == 1:
            resolved_profile = "local-gpu"
        else:
            resolved_profile = "cpu"

    if resolved_profile == "kaggle-2xt4":
        defaults = {
            "device": "cuda:all",
            "workers": min(4, cpus),
            "embed_batch_size": 256,
            "urchin_batch_size": 256,
            "urchin_seq_len": 64,
            "amp": True,
        }
    elif resolved_profile == "local-gpu":
        defaults = {
            "device": "cuda:0",
            "workers": min(12, cpus),
            "embed_batch_size": 256,
            "urchin_batch_size": 256,
            "urchin_seq_len": 64,
            "amp": True,
        }
    else:
        defaults = {
            "device": "cpu",
            "workers": min(8, cpus),
            "embed_batch_size": 64,
            "urchin_batch_size": 16,
            "urchin_seq_len": 32,
            "amp": False,
        }

    return {
        "profile": resolved_profile,
        "visible_gpus": gpus,
        "device": device if device is not None else defaults["device"],
        "workers": workers if workers > 0 else defaults["workers"],
        "embed_batch_size": (
            embed_batch_size if embed_batch_size is not None else defaults["embed_batch_size"]
        ),
        "urchin_batch_size": (
            urchin_batch_size if urchin_batch_size is not None else defaults["urchin_batch_size"]
        ),
        "urchin_seq_len": (
            urchin_seq_len if urchin_seq_len is not None else defaults["urchin_seq_len"]
        ),
        "amp": amp or defaults["amp"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", default="./kartol_pilot_out",
                    help="output directory (default ./kartol_pilot_out)")
    ap.add_argument("--mode", choices=["offline-dry-run", "hf-pilot",
                                       "pro-curriculum"],
                    default="offline-dry-run",
                    help="offline-dry-run: stdlib-only local ingest; "
                         "hf-pilot: streaming HuggingFace pilot mix; "
                         "pro-curriculum: 65M-100M token curriculum mix "
                         "plus self-repo ingest")
    ap.add_argument("--local-dir",
                    help="corpus directory for --mode offline-dry-run")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="token budget for --mode hf-pilot (default 1000000) "
                         "or --mode pro-curriculum (default 80000000)")
    ap.add_argument("--seed", type=int, default=42,
                    help="deterministic seed (default 42)")
    ap.add_argument("--profile",
                    choices=["auto", "local-gpu", "kaggle-2xt4", "cpu"],
                    default="auto",
                    help="hardware throughput profile (default auto)")
    ap.add_argument("--workers", type=int, default=0,
                    help="CPU worker threads (0 = profile default)")
    ap.add_argument("--with-embeddings", action="store_true",
                    help="compute 384D MiniLM embeddings on GPU/CPU")
    ap.add_argument("--embed-batch-size", type=int, default=None,
                    help="embedding batch size (default: profile-tuned)")
    ap.add_argument("--device",
                    choices=["auto", "cpu", "cuda:0", "cuda:1", "cuda:all"],
                    default=None,
                    help="device for embeddings/URCHIN (default: profile-tuned)")
    ap.add_argument("--resume", action="store_true",
                    help="resume interrupted HF streaming, embeddings, and URCHIN checkpoints")
    ap.add_argument("--tokenizer", choices=["auto", "tiktoken", "estimate"],
                    default="auto",
                    help="token counting mode for build_knowledge.py (default auto)")
    ap.add_argument("--train-urchin", action="store_true",
                    help="also train URCHIN weights (requires PyTorch)")
    ap.add_argument("--urchin-epochs", type=int, default=3,
                    help="URCHIN training epochs (default 3)")
    ap.add_argument("--urchin-batch-size", type=int, default=None,
                    help="URCHIN batch size (default: profile-tuned)")
    ap.add_argument("--urchin-seq-len", type=int, default=None,
                    help="URCHIN BPTT sequence length (default: profile-tuned)")
    ap.add_argument("--amp", action="store_true",
                    help="enable FP16 AMP for URCHIN training on CUDA")
    args = ap.parse_args(argv)

    if args.mode == "offline-dry-run" and not args.local_dir:
        ap.error("--mode offline-dry-run requires --local-dir <corpus>")
    if args.max_tokens is None:
        args.max_tokens = (80_000_000 if args.mode == "pro-curriculum"
                           else 1_000_000)

    hw = resolve_hardware_profile(
        profile=args.profile,
        device=args.device,
        workers=args.workers,
        embed_batch_size=args.embed_batch_size,
        urchin_batch_size=args.urchin_batch_size,
        urchin_seq_len=args.urchin_seq_len,
        amp=args.amp,
    )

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
                 "--tokenizer", args.tokenizer,
                 "--workers", str(hw["workers"]),
                 "--export-events", events_path]
    if args.mode == "offline-dry-run":
        build_cmd += ["--local-dir", os.path.abspath(args.local_dir)]
    elif args.mode == "pro-curriculum":
        build_cmd += ["--profile", "pro-curriculum",
                      "--max-tokens", str(args.max_tokens),
                      "--include-self-repo", REPO_ROOT]
    else:
        build_cmd += ["--hf-pilot", "--max-tokens", str(args.max_tokens)]
    if args.resume:
        build_cmd += ["--resume"]
    if args.with_embeddings:
        build_cmd += [
            "--embed-model", EMBED_MODEL,
            "--device", hw["device"],
            "--embed-batch-size", str(hw["embed_batch_size"]),
        ]
    run(build_cmd, "knowledge build")

    # ---- 3. optional URCHIN training ---------------------------------------
    ran_urchin = False
    if args.train_urchin:
        ckpt_dir = os.path.join(work, "urchin_ckpt")
        urchin_cmd = [
            PY, URCHIN_TRAINER,
            "--db", db_path,
            "--out", urchin_path,
            "--seed", str(args.seed),
            "--device", hw["device"],
            "--epochs", str(args.urchin_epochs),
            "--batch-size", str(hw["urchin_batch_size"]),
            "--seq-len", str(hw["urchin_seq_len"]),
            "--checkpoint-dir", ckpt_dir,
        ]
        latest_ckpt = os.path.join(ckpt_dir, "urchin_latest.pt")
        if args.resume and os.path.exists(latest_ckpt):
            urchin_cmd += ["--resume", latest_ckpt]
        if hw["amp"]:
            urchin_cmd += ["--amp"]
        run(urchin_cmd, "URCHIN training")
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
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import build_knowledge as bk
    _, token_count_mode = bk.make_token_counter(args.tokenizer)
    if args.mode == "pro-curriculum":
        sources_meta = [
            {
                "share": share,
                "lang": lang,
                "label": label,
                "repo_id": repo_id,
                "config": config_name,
                "split": "train",
                "license": license_str,
                "schema": schema_kind,
            }
            for share, lang, label, repo_id, config_name, license_str, schema_kind
            in bk.PRO_CURRICULUM_SOURCES
        ]
    else:
        sources_meta = [
            {
                "share": share,
                "lang": lang,
                "label": label,
                "repo_id": repo_id,
                "config": config_name,
                "split": "train",
                "license": license_str,
            }
            for share, lang, label, repo_id, config_name, license_str in bk.HF_PILOT_SOURCES
        ]
    manifest = {
        "profile": hw["profile"],
        "resolved_device": hw["device"],
        "workers": hw["workers"],
        "visible_gpus": hw["visible_gpus"],
        "mode": args.mode,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "device": args.device,
        "token_count_mode": token_count_mode,
        "sources": sources_meta,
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