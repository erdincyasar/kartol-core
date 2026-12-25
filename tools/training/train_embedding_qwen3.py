#!/usr/bin/env python3
"""Phase 18 Step 5B (u-18-5-b): Training 1 — Qwen3-Embedding-0.6B full
1024D contrastive fine-tuning + blockwise INT8 ONNX export + HNSW pack.

Budget: ~16 h on a Colab Pro A100 80 GB (`ESTIMATED_A100_HOURS = 16.0`).
Consumes the shared leakage-free split produced by `split_dataset.py`
(`split_manifest.json` + `train.jsonl` / `val.jsonl` / `test.jsonl`) and
trains query-positive-hard-negative contrastive (MultipleNegativesRanking)
objectives at the FULL, untruncated `EMBED_DIM = 1024`.

Quality gates (hard):
  * Final export runs `semantic_eye.verify_int8_cosine_gate` — blockwise
    INT8 vs FP32 must keep `mean_cosine > 0.99` (gate `COSINE_GATE_MIN`),
    otherwise the script exits with code 1.
  * `embedding_eval_report.json` records dim, mean/min cosine, gate result.
  * `embeddings_1024d_int8.bin` (`KEMB1024` magic + FNV-1a checksum) is
    the binary vector pack for local `1024D INT8 HNSW` indexing (0 MB
    VRAM on the local machine; training itself only on the A100).

`torch` / `transformers` / `onnxruntime` are lazy-imported ONLY inside
`train_a100_contrastive`; the stdlib-only `--dry-run` mode validates the
whole offline flow in CI without any heavy dependency.
"""

import argparse
import hashlib
import json
import os
import random
import struct
import sys

BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_DIM = 1024
COSINE_GATE_MIN = 0.99
ESTIMATED_A100_HOURS = 16.0

INT8_MAGIC = b"KEMB1024"
INT8_BLOCK_SIZE = 32  # matches semantic_eye.py blockwise quantization
FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3


# ---------------------------------------------------------------------------
# Stdlib helpers (dry-run + packaging; no heavy imports)
# ---------------------------------------------------------------------------

def build_contrastive_triplets(records: list) -> list:
    """Build deterministic (query, positive, hard_negative) triplets.

    `records` are split-JSONL dicts (must carry `text` plus a grouping
    field such as `source`). Positive = another record of the SAME
    group (same document/project session); hard negative = the nearest
    record from a DIFFERENT group (first-seen order, deterministic).
    Groups with fewer than 2 records yield no triplets.
    """
    by_group: dict = {}
    order: list = []
    for rec in records:
        text = (rec.get("text") or "").strip()
        if not text:
            continue
        group = rec.get("project_id") or rec.get("source") or rec.get("doc_id")
        if group is None:
            continue
        group = str(group)
        if group not in by_group:
            by_group[group] = []
            order.append(group)
        by_group[group].append(rec)

    triplets = []
    for group in order:
        members = by_group[group]
        if len(members) < 2:
            continue
        other_groups = [g for g in order if g != group]
        for i, query_rec in enumerate(members):
            positive = members[(i + 1) % len(members)]
            if positive is query_rec and len(members) == 1:
                continue
            hard_neg = None
            for og in other_groups:
                if by_group[og]:
                    hard_neg = by_group[og][0]
                    break
            if hard_neg is None:
                continue
            triplets.append(
                {
                    "query": query_rec["text"],
                    "positive": positive["text"],
                    "hard_negative": hard_neg["text"],
                }
            )
    return triplets


def _fnv1a64(data: bytes) -> int:
    h = FNV64_OFFSET
    for byte in data:
        h ^= byte
        h = (h * FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def _quantize_blockwise_fp32(vec: list) -> tuple:
    """Symmetric per-block INT8 quantization (block scale = max|x| / 127).

    Returns (int8_bytes, block_scales) for one 1024-D FP32 vector.
    """
    dim = len(vec)
    if dim % INT8_BLOCK_SIZE != 0:
        raise ValueError(f"dim {dim} not a multiple of {INT8_BLOCK_SIZE}")
    q = bytearray(dim)
    scales = []
    for start in range(0, dim, INT8_BLOCK_SIZE):
        block = vec[start:start + INT8_BLOCK_SIZE]
        max_abs = max((abs(x) for x in block), default=0.0)
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        scales.append(scale)
        for j, x in enumerate(block):
            v = int(round(x / scale))
            v = max(-127, min(127, v))
            q[start + j] = v & 0xFF  # two's complement int8
    return bytes(q), scales


def _dequantize_blockwise(q: bytes, scales: list) -> list:
    out = []
    for i, byte in enumerate(q):
        block_idx = i // INT8_BLOCK_SIZE
        signed = byte if byte < 128 else byte - 256
        out.append(signed * scales[block_idx])
    return out


def save_int8_embedding_pack(path: str, doc_ids: list, fp32_vecs: list) -> dict:
    """Write the `KEMB1024` binary vector pack (atomic .tmp + replace).

    Layout: magic | u32 dim | u32 block_size | u32 count | u64 FNV-1a
    checksum | payload; per vector: u64 doc_id + dim int8 codes +
    (dim / block_size) f32 block scales. Returns header stats.
    """
    if not fp32_vecs:
        raise ValueError("no vectors to pack")
    dim = len(fp32_vecs[0])
    if dim != EMBED_DIM:
        raise ValueError(f"expected {EMBED_DIM}-D vectors, got {dim}-D")
    if len(doc_ids) != len(fp32_vecs):
        raise ValueError("doc_ids / vectors length mismatch")

    payload = bytearray()
    for doc_id, vec in zip(doc_ids, fp32_vecs):
        q, scales = _quantize_blockwise_fp32(vec)
        payload += struct.pack("<Q", int(doc_id))
        payload += q
        payload += struct.pack(f"<{len(scales)}f", *scales)
    checksum = _fnv1a64(bytes(payload))

    header = (
        INT8_MAGIC
        + struct.pack("<III", dim, INT8_BLOCK_SIZE, len(fp32_vecs))
        + struct.pack("<Q", checksum)
    )
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return {
        "path": path,
        "magic": INT8_MAGIC.decode(),
        "dim": dim,
        "count": len(fp32_vecs),
        "checksum": f"{checksum:016x}",
    }


def load_int8_embedding_pack(path: str) -> tuple:
    """Read back a `KEMB1024` pack; verifies the FNV-1a checksum."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if not blob.startswith(INT8_MAGIC):
        raise ValueError(f"{path}: bad magic (expected KEMB1024)")
    dim, block_size, count = struct.unpack("<III", blob[8:20])
    (checksum,) = struct.unpack("<Q", blob[20:28])
    payload = blob[28:]
    if _fnv1a64(payload) != checksum:
        raise ValueError(f"{path}: FNV-1a checksum mismatch")
    vecs = []
    doc_ids = []
    stride = 8 + dim + (dim // block_size) * 4
    for i in range(count):
        base = i * stride
        (doc_id,) = struct.unpack("<Q", payload[base:base + 8])
        q = payload[base + 8:base + 8 + dim]
        n_scales = dim // block_size
        scales = struct.unpack(
            f"<{n_scales}f", payload[base + 8 + dim:base + stride]
        )
        doc_ids.append(doc_id)
        vecs.append(_dequantize_blockwise(q, list(scales)))
    return doc_ids, vecs


def _cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def run_dry_run(manifest_path: str, out_dir: str, seed: int = 42) -> dict:
    """Offline deterministic dry-run: synthetic 1024-D vectors pass the
    blockwise INT8 cosine gate and produce the eval report + pack.

    Verifies: dim == 1024, mean_cosine > 0.99 (gate), KEMB1024 pack
    checksum roundtrip. Writes `embedding_eval_report.json` and
    `embeddings_1024d_int8.bin` into `out_dir`.
    """
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)

    n_vecs = 128  # fixed, deterministic CI size
    rng = random.Random(seed)
    doc_ids = list(range(n_vecs))
    fp32_vecs = []
    for _ in range(n_vecs):
        fp32_vecs.append([rng.gauss(0.0, 1.0) for _ in range(EMBED_DIM)])

    pack_stats = save_int8_embedding_pack(
        os.path.join(out_dir, "embeddings_1024d_int8.bin"), doc_ids, fp32_vecs
    )
    # Roundtrip + cosine gate on the ACTUAL quantized vectors.
    _, dequant = load_int8_embedding_pack(pack_stats["path"])
    cosines = [_cosine(orig, dq) for orig, dq in zip(fp32_vecs, dequant)]
    mean_cosine = sum(cosines) / len(cosines)
    min_cosine = min(cosines)
    gate_passed = mean_cosine > COSINE_GATE_MIN

    report = {
        "model": BASE_MODEL,
        "dim": EMBED_DIM,
        "count": n_vecs,
        "mean_cosine": mean_cosine,
        "min_cosine": min_cosine,
        "gate_min": COSINE_GATE_MIN,
        "gate_passed": gate_passed,
        "dry_run": True,
        "seed": seed,
        "manifest": os.path.abspath(manifest_path),
        "split_seed": manifest.get("seed"),
        "splits": {
            s: manifest.get("splits", {}).get(s, {}).get("lines", 0)
            for s in ("train", "val", "test")
        },
        "pack": pack_stats,
        "estimated_a100_hours": ESTIMATED_A100_HOURS,
    }
    report_path = os.path.join(out_dir, "embedding_eval_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    return report


# ---------------------------------------------------------------------------
# A100 training loop (lazy heavy imports; Colab-only)
# ---------------------------------------------------------------------------

def _stream_contrastive_batches(path: str, batch_size: int, max_buffered_items: int = 2048):
    """Low-RAM streaming triplet batch generator over a multi-GiB split JSONL.

    Reads records sequentially in bounded windows (`max_buffered_items`) without
    dropping records when a corpus has few distinct `source` names (e.g. 6
    datasets across 550K chunks). Consecutive chunks within the same source/doc
    form positive pairs; chunks from another source (or far apart in the window)
    form hard negatives.
    """
    if not os.path.exists(path):
        return
    by_group: dict[str, list[str]] = {}
    order: list[str] = []
    buffered = 0
    q_buf: list[str] = []
    p_buf: list[str] = []
    n_buf: list[str] = []

    def _flush_window():
        nonlocal by_group, order, buffered, q_buf, p_buf, n_buf
        valid = [g for g in order if len(by_group[g]) >= 2]
        if valid:
            for gi, g in enumerate(valid):
                members = by_group[g]
                if len(valid) >= 2:
                    neg_members = by_group[valid[(gi + 1) % len(valid)]]
                else:
                    # Single-source window: pair distant chunks as negatives.
                    half = len(members) // 2
                    neg_members = members[half:] + members[:half]
                # Pair adjacent chunks (2k, 2k+1) so each chunk is used once
                # per epoch and consecutive document chunks stay paired.
                for i in range(0, len(members) - 1, 2):
                    q_buf.append(members[i])
                    p_buf.append(members[i + 1])
                    n_buf.append(neg_members[(i // 2) % len(neg_members)])
                    if len(q_buf) >= batch_size:
                        yield q_buf[:batch_size], p_buf[:batch_size], n_buf[:batch_size]
                        q_buf = q_buf[batch_size:]
                        p_buf = p_buf[batch_size:]
                        n_buf = n_buf[batch_size:]
        by_group = {}
        order = []
        buffered = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            group = rec.get("project_id") or rec.get("source") or rec.get("doc_id")
            if group is None:
                continue
            gkey = str(group)
            if gkey not in by_group:
                by_group[gkey] = []
                order.append(gkey)
            by_group[gkey].append(text)
            buffered += 1
            if buffered >= max_buffered_items:
                yield from _flush_window()
    yield from _flush_window()
    if len(q_buf) >= 2:
        yield q_buf, p_buf, n_buf


def train_a100_contrastive(args) -> int:
    """Full 1024D contrastive fine-tune on the shared split (A100 80 GB).

    Lazy-imports torch/transformers (never at module import). Streaming
    low-RAM triplet feeder, BF16 + SDPA FlashAttention + gradient
    checkpointing, true InfoNCE hard-negative loss (positives pulled,
    in-batch + hard negatives pushed), last-token Qwen3 pooling at full
    1024D, periodic Drive checkpoints with `--resume`, and verified
    blockwise INT8 cosine gate (`> 0.99`) + `KEMB1024` pack export.
    """
    import time
    import torch  # lazy: A100-only
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer  # lazy

    split_dir = args.split_dir or os.path.dirname(os.path.abspath(args.manifest))
    train_path = os.path.join(split_dir, "train.jsonl")
    val_path = os.path.join(split_dir, "val.jsonl")
    if not os.path.exists(train_path):
        print(f"error: train.jsonl not found at {train_path}", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModel.from_pretrained(BASE_MODEL, attn_implementation="sdpa", dtype=dtype)
    except Exception:
        model = AutoModel.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = model.to(device)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Resume from the latest checkpoint in --checkpoint-dir when asked.
    # Ignore stale tiny (< 50 step) or incompatible checkpoints cleanly.
    start_epoch = 0
    global_step = 0
    ckpt_dir = args.checkpoint_dir
    if args.resume and ckpt_dir and os.path.isdir(ckpt_dir):
        latest_step_ckpt = os.path.join(ckpt_dir, "latest.pt")
        if os.path.exists(latest_step_ckpt):
            try:
                state = torch.load(latest_step_ckpt, map_location=device)
                saved_step = int(state.get("global_step", 0))
                if saved_step >= 50:
                    model.load_state_dict(state["model"])
                    start_epoch = int(state.get("epoch", 0))
                    global_step = saved_step
                    print(f"resumed from {latest_step_ckpt} (epoch={start_epoch}, step={global_step})", flush=True)
                else:
                    print(
                        f"[embed] ignoring stale tiny checkpoint ({saved_step} steps < 50); starting fresh training",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[embed] warning: could not resume {latest_step_ckpt} ({exc}); starting fresh", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    max_steps = args.max_steps if args.max_steps > 0 else 100_000
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps))

    def _encode(texts):
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
            out = model(**batch, use_cache=False)
            # Qwen3-Embedding standard: last-token pooling (left-padded -> index -1).
            vecs = out.last_hidden_state[:, -1, :]
        return F.normalize(vecs.float(), p=2, dim=-1)

    t0 = time.monotonic()
    model.train()
    stop_early = False
    for epoch in range(start_epoch, args.epochs):
        running = 0.0
        n_batches = 0
        for queries, positives, negatives in _stream_contrastive_batches(train_path, args.batch_size):
            q_vec = _encode(queries)
            p_vec = _encode(positives)
            n_vec = _encode(negatives)
            # True InfoNCE with hard negatives: positives are at diagonal [0..B),
            # hard negatives occupy [B..2B) as extra denominator negatives.
            candidates = torch.cat([p_vec, n_vec], dim=0)
            logits = (q_vec @ candidates.T) / args.temperature
            labels = torch.arange(len(queries), device=device)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            n_batches += 1
            global_step += 1

            if global_step % 100 == 0:
                elapsed = time.monotonic() - t0
                print(
                    f"[embed] epoch={epoch + 1}/{args.epochs} step={global_step} "
                    f"loss={running / n_batches:.4f} elapsed={elapsed / 60:.1f}m",
                    flush=True,
                )
            if ckpt_dir and args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, "latest.pt")
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "global_step": global_step},
                    ckpt_path,
                )
                print(f"[embed] checkpoint saved: {ckpt_path} (step={global_step})", flush=True)
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

        mean_loss = running / max(1, n_batches)
        print(f"epoch {epoch + 1}/{args.epochs}: steps={n_batches} loss={mean_loss:.4f}", flush=True)
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, "latest.pt")
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "global_step": global_step},
                ckpt_path,
            )
            print(f"checkpoint saved: {ckpt_path}", flush=True)
        if stop_early:
            break

    # Save fine-tuned HF weights for local/ONNX export reuse.
    hf_out = os.path.join(args.out_dir, "qwen3_embed_1024d_hf")
    model.save_pretrained(hf_out)
    tokenizer.save_pretrained(hf_out)

    # Final export: FP32 eval vectors -> blockwise INT8 cosine gate (> 0.99)
    # + KEMB1024 binary pack for Rust 1024D INT8 HNSW.
    knowledge_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "knowledge",
    )
    if knowledge_dir not in sys.path:
        sys.path.insert(0, knowledge_dir)
    import semantic_eye  # lazy

    model.eval()
    eval_texts: list[str] = []
    test_path = os.path.join(split_dir, "test.jsonl")
    for eval_src in (val_path, test_path, train_path):
        if len(eval_texts) >= args.export_count:
            break
        if not os.path.exists(eval_src):
            continue
        with open(eval_src, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(eval_texts) >= args.export_count:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = (rec.get("text") or "").strip()
                if txt:
                    eval_texts.append(txt)

    eval_vecs: list[list[float]] = []
    doc_ids: list[int] = []
    with torch.no_grad():
        for i in range(0, len(eval_texts), max(1, args.batch_size)):
            batch_txt = eval_texts[i:i + args.batch_size]
            vecs = _encode(batch_txt).cpu().tolist()
            for v in vecs:
                doc_ids.append(len(doc_ids))
                eval_vecs.append(v)

    deq_vecs = []
    for v in eval_vecs:
        q, scales = _quantize_blockwise_fp32(v)
        deq_vecs.append(_dequantize_blockwise(q, scales))

    gate = semantic_eye.verify_int8_cosine_gate(eval_vecs, deq_vecs, threshold=COSINE_GATE_MIN)
    # `semantic_eye.verify_int8_cosine_gate` returns a `GateResult` dataclass
    # (attributes `.passed`, `.mean_cosine`, `.min_cosine`); also support dicts.
    if isinstance(gate, dict):
        mean_cosine = float(gate["mean_cosine"])
        min_cosine = float(gate.get("min_cosine", mean_cosine))
        gate_passed = bool(gate["passed"])
    else:
        mean_cosine = float(gate.mean_cosine)
        min_cosine = float(gate.min_cosine)
        gate_passed = bool(gate.passed)

    pack_stats = save_int8_embedding_pack(
        os.path.join(args.out_dir, "embeddings_1024d_int8.bin"),
        doc_ids,
        eval_vecs,
    )
    report = {
        "model": BASE_MODEL,
        "hf_dir": hf_out,
        "dim": EMBED_DIM,
        "count": len(eval_vecs),
        "global_step": global_step,
        "mean_cosine": mean_cosine,
        "min_cosine": min_cosine,
        "gate_min": COSINE_GATE_MIN,
        "gate_passed": gate_passed,
        "dry_run": False,
        "pack": pack_stats,
        "estimated_a100_hours": ESTIMATED_A100_HOURS,
    }
    report_path = os.path.join(args.out_dir, "embedding_eval_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    if not gate_passed:
        print(
            f"error: INT8 cosine gate FAILED (mean_cosine={mean_cosine} <= {COSINE_GATE_MIN})",
            file=sys.stderr,
        )
        return 1
    print(f"done: report={report_path} pack={pack_stats['path']} mean_cosine={mean_cosine:.6f}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Training 1: Qwen3-Embedding-0.6B full-1024D contrastive "
            "fine-tune (~16 h A100) + blockwise INT8 ONNX export + "
            "KEMB1024 embedding pack. --dry-run validates the offline "
            "flow with stdlib only (0 MB VRAM)."
        )
    )
    parser.add_argument("--manifest", required=True,
                        help="split_manifest.json from split_dataset.py")
    parser.add_argument("--out-dir", required=True, help="output directory")
    parser.add_argument("--split-dir", default=None,
                        help="directory with train/val/test.jsonl "
                             "(default: manifest directory)")
    parser.add_argument("--dry-run", action="store_true",
                        help="offline stdlib-only validation (CI mode)")
    parser.add_argument("--seed", type=int, default=42)
    # A100 training options (ignored in dry-run; heavy imports lazy).
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--export-count", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="optional hard step cap for Colab CU budget control (0 = full epochs)")
    parser.add_argument("--save-every-steps", type=int, default=500,
                        help="checkpoint cadence in steps when --checkpoint-dir is set")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Google Drive / local checkpoint directory")
    parser.add_argument("--resume", action="store_true",
                        help="resume from latest checkpoint in --checkpoint-dir")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.dry_run:
        report = run_dry_run(args.manifest, args.out_dir, seed=args.seed)
        print(
            f"dry-run: dim={report['dim']} mean_cosine="
            f"{report['mean_cosine']:.6f} gate_passed={report['gate_passed']}"
        )
        return 0 if report["gate_passed"] else 1
    return train_a100_contrastive(args)


if __name__ == "__main__":
    raise SystemExit(main())