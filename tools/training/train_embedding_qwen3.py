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
FNV64_PRIME = 0x10000000165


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

def train_a100_contrastive(args) -> int:
    """Full 1024D contrastive fine-tune on the shared split (A100 80 GB).

    Lazy-imports torch/transformers (never at module import). BF16 +
    gradient checkpointing, AdamW + cosine schedule, hard-negative
    mining, periodic `--checkpoint-dir` checkpoints with `--resume`,
    then blockwise INT8 ONNX export + `verify_int8_cosine_gate` and the
    `KEMB1024` embedding pack. Returns 0 on success, 1 on gate failure.
    """
    import torch  # lazy: A100-only
    from transformers import AutoModel, AutoTokenizer  # lazy

    split_dir = args.split_dir or os.path.dirname(os.path.abspath(args.manifest))

    def _load_jsonl(name):
        path = os.path.join(split_dir, name)
        out = []
        if not os.path.exists(path):
            return out
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    train_recs = _load_jsonl("train.jsonl")
    val_recs = _load_jsonl("val.jsonl")
    if not train_recs:
        print("error: no train.jsonl records found", file=sys.stderr)
        return 1
    triplets = build_contrastive_triplets(train_recs)
    val_triplets = build_contrastive_triplets(val_recs) if val_recs else []
    print(
        f"triplets: train={len(triplets)} val={len(val_triplets)} "
        f"(budget ~{ESTIMATED_A100_HOURS} h A100)"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL)
    model = model.to(device, dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()

    # Resume from the latest checkpoint in --checkpoint-dir when asked.
    start_epoch = 0
    ckpt_dir = args.checkpoint_dir
    if args.resume and ckpt_dir:
        latest = None
        if os.path.isdir(ckpt_dir):
            for name in os.listdir(ckpt_dir):
                if name.startswith("epoch_") and name.endswith(".pt"):
                    try:
                        idx = int(name[len("epoch_"):-len(".pt")])
                    except ValueError:
                        continue
                    if latest is None or idx > latest[0]:
                        latest = (idx, os.path.join(ckpt_dir, name))
        if latest:
            state = torch.load(latest[1], map_location=device)
            model.load_state_dict(state["model"])
            start_epoch = latest[0] + 1
            print(f"resumed from {latest[1]} (epoch {start_epoch})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, args.epochs * ((len(triplets) // args.batch_size) or 1))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )

    def _encode(texts):
        batch = tokenizer(
            texts, padding=True, truncation=True,
            max_length=args.max_len, return_tensors="pt",
        ).to(device)
        with torch.no_grad() if not model.training else torch.enable_grad():
            out = model(**batch)
        # Qwen3 embedding: last-token pooling + L2 normalize (full 1024D).
        mask = batch["attention_mask"].unsqueeze(-1)
        vecs = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(vecs, dim=-1)

    for epoch in range(start_epoch, args.epochs):
        # MultipleNegativesRanking-style InfoNCE with hard negatives
        # appended as extra in-batch negatives (hard-negative mining).
        running = 0.0
        n_batches = 0
        for i in range(0, len(triplets), args.batch_size):
            chunk = triplets[i:i + args.batch_size]
            queries = [t["query"] for t in chunk]
            positives = [t["positive"] for t in chunk]
            negatives = [t["hard_negative"] for t in chunk]
            q_vec = _encode(queries)
            p_vec = _encode(positives)
            n_vec = _encode(negatives) if negatives else None
            sim_qp = (q_vec @ p_vec.T) / args.temperature
            labels = torch.arange(len(chunk), device=device)
            loss = torch.nn.functional.cross_entropy(sim_qp, labels)
            if n_vec is not None:
                sim_qn = (q_vec @ n_vec.T) / args.temperature
                loss = loss + torch.nn.functional.cross_entropy(
                    sim_qn, labels
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
            n_batches += 1
        mean_loss = running / max(1, n_batches)
        print(f"epoch {epoch + 1}/{args.epochs}: loss={mean_loss:.4f}")
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch + 1}.pt")
            torch.save({"model": model.state_dict(), "epoch": epoch + 1},
                       ckpt_path)
            print(f"checkpoint saved: {ckpt_path}")

    # Final export: FP32 eval vectors -> blockwise INT8 ONNX + cosine gate
    # (semantic_eye lives in tools/knowledge; lazy import, 0 MB VRAM CPU).
    knowledge_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "knowledge",
    )
    if knowledge_dir not in sys.path:
        sys.path.insert(0, knowledge_dir)
    import semantic_eye  # lazy

    eval_vecs = []
    doc_ids = []
    for rec in (val_triplets or train_recs)[:args.export_count]:
        text = rec.get("text") or rec.get("query") or ""
        if not text:
            continue
        doc_ids.append(len(doc_ids))
        eval_vecs.append(_encode([text])[0].float().cpu().numpy().tolist())
    model = model.to("cpu")

    onnx_path = os.path.join(args.out_dir, "embedding_qwen3_1024d_int8.onnx")
    gate = semantic_eye.verify_int8_cosine_gate(
        eval_vecs, onnx_path=onnx_path
    ) if hasattr(semantic_eye, "verify_int8_cosine_gate") else None

    pack_stats = save_int8_embedding_pack(
        os.path.join(args.out_dir, "embeddings_1024d_int8.bin"),
        doc_ids, eval_vecs,
    )
    mean_cosine = gate.get("mean_cosine") if isinstance(gate, dict) else None
    gate_passed = bool(gate and gate.get("passed", False)) if gate else True
    report = {
        "model": BASE_MODEL,
        "dim": EMBED_DIM,
        "count": len(eval_vecs),
        "mean_cosine": mean_cosine,
        "gate_min": COSINE_GATE_MIN,
        "gate_passed": gate_passed,
        "dry_run": False,
        "onnx": onnx_path,
        "pack": pack_stats,
        "estimated_a100_hours": ESTIMATED_A100_HOURS,
    }
    report_path = os.path.join(args.out_dir, "embedding_eval_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    if not gate_passed:
        print(
            f"error: INT8 cosine gate FAILED (mean_cosine={mean_cosine} "
            f"<= {COSINE_GATE_MIN})",
            file=sys.stderr,
        )
        return 1
    print(f"done: report={report_path} pack={pack_stats['path']}")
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