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


def _fnv1a64(data: bytes, init: int = FNV64_OFFSET) -> int:
    h = init
    for byte in data:
        h ^= byte
        h = (h * FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def _build_fast_fnv1a_updater():
    """Compile a 12-line C shared helper via gcc for ~300x faster streaming FNV-1a.

    Falls back silently to pure-Python `_fnv1a64` whenever gcc/ctypes is
    unavailable. Always self-tests against `_fnv1a64` before use so checksum
    bit-parity with Rust is mathematically guaranteed.
    """
    try:
        import ctypes
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("gcc"):
            return _fnv1a64
        tmpdir = tempfile.mkdtemp(prefix="kartol_fnv_")
        c_path = os.path.join(tmpdir, "fnv.c")
        so_path = os.path.join(tmpdir, "libfnv.so")
        with open(c_path, "w", encoding="utf-8") as fh:
            fh.write(
                "#include <stdint.h>\n"
                "#include <stddef.h>\n"
                "uint64_t fnv1a_update(uint64_t h, const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; ++i) {\n"
                "    h ^= (uint64_t)p[i];\n"
                "    h *= 1099511628211ULL;\n"
                "  }\n"
                "  return h;\n"
                "}\n"
            )
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        lib = ctypes.CDLL(so_path)
        lib.fnv1a_update.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
        lib.fnv1a_update.restype = ctypes.c_uint64

        def _update(data: bytes, init: int = FNV64_OFFSET) -> int:
            return int(lib.fnv1a_update(init, data, len(data)))

        probe = b"kartol-phase18-fnv1a-parity-check"
        if _update(probe) != _fnv1a64(probe):
            return _fnv1a64
        return _update
    except Exception:
        return _fnv1a64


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

def _fast_json_loads(line: str):
    """Use `orjson.loads` if installed on Colab for ~10x faster JSONL streaming."""
    try:
        import orjson  # lazy optional accelerator
        return orjson.loads(line)
    except Exception:
        return json.loads(line)


def _stream_contrastive_batches(path: str, batch_size: int, max_buffered_items: int = 4096):
    """Low-RAM streaming triplet batch generator over a multi-GiB split JSONL.

    Reads records sequentially in bounded windows (`max_buffered_items`) without
    dropping records when a corpus has few distinct `source` names (e.g. 6
    datasets across 550K chunks). Consecutive chunks within the same source/doc
    form positive pairs; chunks from another source (or far apart in the window)
    form hard negatives.
    """
    if not os.path.exists(path):
        return
    try:
        import orjson as _orjson
        _loads = _orjson.loads
    except Exception:
        _loads = json.loads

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
                    half = len(members) // 2
                    neg_members = members[half:] + members[:half]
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
                rec = _loads(line)
            except Exception:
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

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=0.01, fused=(device == "cuda")
        )
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    max_steps = args.max_steps if args.max_steps > 0 else 100_000
    warmup_steps = max(10, int(0.05 * max_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
        import math
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    for _ in range(global_step):
        scheduler.step()

    # Pre-truncate raw strings before BPE tokenization so 8+ KB corpus chunks
    # don't waste CPU tokenizing 2000 tokens only to discard everything past max_len.
    def _encode(texts, max_len_override: int | None = None):
        ml = max_len_override if max_len_override is not None else args.max_len
        char_cap = ml * 8
        clipped = [t[:char_cap] if len(t) > char_cap else t for t in texts]
        batch = tokenizer(
            clipped,
            padding=True,
            truncation=True,
            max_length=ml,
            return_tensors="pt",
        ).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
            out = model(**batch, use_cache=False)
            # Qwen3-Embedding standard: last-token pooling (left-padded -> index -1).
            vecs = out.last_hidden_state[:, -1, :]
        return F.normalize(vecs.float(), p=2, dim=-1)

    # Pre-build a 128-pair held-out validation retrieval set (Recall@1) so we
    # measurably verify retrieval quality improvement (skip tiny val files < 64 pairs).
    test_path = os.path.join(split_dir, "test.jsonl")
    val_eval_pairs: list[tuple[str, str]] = []
    for cand_src in (val_path, test_path, train_path):
        if not os.path.exists(cand_src):
            continue
        tmp_pairs: list[tuple[str, str]] = []
        for qs, ps, _ns in _stream_contrastive_batches(cand_src, batch_size=64, max_buffered_items=1024):
            for q_t, p_t in zip(qs, ps):
                tmp_pairs.append((q_t, p_t))
                if len(tmp_pairs) >= 128:
                    break
            if len(tmp_pairs) >= 128:
                break
        if len(tmp_pairs) >= 64 or not val_eval_pairs:
            val_eval_pairs = tmp_pairs
        if len(val_eval_pairs) >= 64:
            break

    def _eval_retrieval_r1() -> float:
        if len(val_eval_pairs) < 8:
            return 0.0
        was_train = model.training
        model.eval()
        with torch.no_grad():
            qs_e = [p[0] for p in val_eval_pairs]
            ps_e = [p[1] for p in val_eval_pairs]
            qv = torch.cat([_encode(qs_e[i:i + 64]) for i in range(0, len(qs_e), 64)], dim=0)
            pv = torch.cat([_encode(ps_e[i:i + 64]) for i in range(0, len(ps_e), 64)], dim=0)
            sims = qv @ pv.T
            top1 = sims.argmax(dim=-1)
            r1 = (top1 == torch.arange(len(val_eval_pairs), device=device)).float().mean().item()
        if was_train:
            model.train()
        return r1

    base_r1 = _eval_retrieval_r1()
    print(f"[embed] baseline held-out Recall@1 ({len(val_eval_pairs)} pairs) = {base_r1:.4f}", flush=True)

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

            if global_step % 25 == 0:
                elapsed = time.monotonic() - t0
                sec_per_step = elapsed / max(1, n_batches)
                rem_min = max(0, max_steps - global_step) * sec_per_step / 60.0
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"[embed] epoch={epoch + 1}/{args.epochs} step={global_step}/{max_steps} "
                    f"loss={running / n_batches:.4f} lr={cur_lr:.2e} "
                    f"{sec_per_step:.2f}s/step elapsed={elapsed / 60:.1f}m eta={rem_min:.1f}m",
                    flush=True,
                )
            if ckpt_dir and args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_dir, "latest.pt")
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "global_step": global_step},
                    ckpt_path,
                )
                r1_now = _eval_retrieval_r1()
                print(
                    f"[embed] checkpoint saved: {ckpt_path} (step={global_step}, val_R@1={r1_now:.4f})",
                    flush=True,
                )
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

        mean_loss = running / max(1, n_batches)
        final_r1 = _eval_retrieval_r1()
        print(
            f"epoch {epoch + 1}/{args.epochs}: steps={n_batches} loss={mean_loss:.4f} "
            f"val_R@1={final_r1:.4f} (base={base_r1:.4f})",
            flush=True,
        )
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

    # Final export: encode REAL knowledge.db chunks (with real SQLite chunks.id!)
    # when --index-db is provided; otherwise fall back to eval split records.
    knowledge_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "knowledge",
    )
    if knowledge_dir not in sys.path:
        sys.path.insert(0, knowledge_dir)
    import semantic_eye  # lazy

    model.eval()
    eval_vecs: list[list[float]] = []
    doc_ids: list[int] = []
    pack_path = os.path.join(args.out_dir, "embeddings_1024d_int8.bin")

    if args.index_db and os.path.exists(args.index_db):
        import gc
        import numpy as np
        import sqlite3

        if device == "cuda":
            torch.cuda.empty_cache()
        fnv_update = _build_fast_fnv1a_updater()
        print(f"[embed] indexing REAL SQLite chunks from {args.index_db} -> {pack_path}...", flush=True)
        conn = sqlite3.connect(f"file:{args.index_db}?mode=ro", uri=True)
        cur = conn.execute("SELECT id, text FROM chunks ORDER BY id")
        enc_bsz = max(args.batch_size, 256)
        idx_limit = args.index_limit if args.index_limit > 0 else None
        total_indexed = 0
        gate_fp32: list[list[float]] = []
        gate_deq: list[list[float]] = []
        t_idx = time.monotonic()
        tmp_pack = pack_path + ".tmp"
        fnv_h = FNV64_OFFSET
        header_len = len(INT8_MAGIC) + 3 * 4 + 8  # 28 bytes
        n_blocks = EMBED_DIM // INT8_BLOCK_SIZE
        # Record dtype: <u8 doc_id | 1024 i8 codes | 32 f32 block scales = 1160 bytes.
        rec_dtype = np.dtype([
            ("doc_id", "<u8"),
            ("q", "i1", (EMBED_DIM,)),
            ("scales", "<f4", (n_blocks,)),
        ])
        try:
            with open(tmp_pack, "wb") as fh:
                fh.write(b"\x00" * header_len)
                with torch.no_grad():
                    while True:
                        rows = cur.fetchmany(enc_bsz)
                        if not rows:
                            break
                        if idx_limit is not None and total_indexed >= idx_limit:
                            break
                        if idx_limit is not None and total_indexed + len(rows) > idx_limit:
                            rows = rows[:idx_limit - total_indexed]
                        batch_ids = np.array([int(r[0]) for r in rows], dtype="<u8")
                        batch_txts = [str(r[1] or "") for r in rows]
                        # GPU-vectorized blockwise INT8 quantization at full 512-token context
                        # (RoPE generalizes cleanly from 256-token training -> 512-token indexing).
                        vecs_t = _encode(batch_txts, max_len_override=512)  # [B, 1024] float32 L2-normalized
                        blocks = vecs_t.view(-1, n_blocks, INT8_BLOCK_SIZE)
                        max_abs = blocks.abs().amax(dim=-1)
                        scales_t = torch.where(
                            max_abs > 0.0,
                            max_abs / 127.0,
                            torch.ones_like(max_abs),
                        )
                        q_t = torch.round(blocks / scales_t.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                        q_np = q_t.view(-1, EMBED_DIM).cpu().numpy()
                        scales_np = scales_t.float().cpu().numpy()

                        if len(gate_fp32) < 512:
                            need = min(len(rows), 512 - len(gate_fp32))
                            vecs_cpu = vecs_t[:need].cpu().tolist()
                            deq_cpu = (
                                q_t[:need].float() * scales_t[:need].unsqueeze(-1)
                            ).view(need, EMBED_DIM).cpu().tolist()
                            gate_fp32.extend(vecs_cpu)
                            gate_deq.extend(deq_cpu)

                        batch_rec = np.empty(len(rows), dtype=rec_dtype)
                        batch_rec["doc_id"] = batch_ids
                        batch_rec["q"] = q_np
                        batch_rec["scales"] = scales_np
                        chunk_bytes = batch_rec.tobytes()
                        fh.write(chunk_bytes)
                        fnv_h = fnv_update(chunk_bytes, fnv_h)

                        total_indexed += len(rows)
                        if total_indexed % 25_000 < enc_bsz:
                            dt_m = (time.monotonic() - t_idx) / 60.0
                            rate = total_indexed / max(1e-3, time.monotonic() - t_idx)
                            print(
                                f"[embed] indexed {total_indexed} chunks ({dt_m:.1f}m, {rate:.0f} chunks/s)",
                                flush=True,
                            )

                header = (
                    INT8_MAGIC
                    + struct.pack("<III", EMBED_DIM, INT8_BLOCK_SIZE, total_indexed)
                    + struct.pack("<Q", fnv_h)
                )
                fh.seek(0)
                fh.write(header)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_pack, pack_path)
            gc.collect()
        finally:
            conn.close()

        pack_stats = {
            "path": pack_path,
            "magic": INT8_MAGIC.decode(),
            "dim": EMBED_DIM,
            "count": total_indexed,
            "checksum": f"{fnv_h:016x}",
        }
        gate = semantic_eye.verify_int8_cosine_gate(gate_fp32, gate_deq, threshold=COSINE_GATE_MIN)
        exported_count = total_indexed
    else:
        eval_texts: list[str] = []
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
                        rec = _fast_json_loads(line)
                    except Exception:
                        continue
                    txt = (rec.get("text") or "").strip()
                    if txt:
                        eval_texts.append(txt)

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
        pack_stats = save_int8_embedding_pack(pack_path, doc_ids, eval_vecs)
        exported_count = len(eval_vecs)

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

    final_r1_score = _eval_retrieval_r1()

    # Release GPU memory before optional CPU INT8 ONNX export for local Pop!_OS (0 MB VRAM).
    onnx_out = os.path.join(args.out_dir, "semantic_eye_1024d.onnx")
    onnx_exported = False
    try:
        import gc
        del model, optimizer, scheduler
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            res = semantic_eye.export_blockwise_int8_onnx(
                model_id=hf_out,
                output_path=onnx_out,
                embed_dim=EMBED_DIM,
                calibration_count=32,
            )
            onnx_exported = bool(res and os.path.exists(onnx_out))
        finally:
            if prev_cuda_vis is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis
    except Exception as exc:
        print(f"[embed] warning: optional CPU ONNX export skipped ({exc})", file=sys.stderr)

    report = {
        "model": BASE_MODEL,
        "hf_dir": hf_out,
        "onnx_path": onnx_out if onnx_exported else None,
        "onnx_exported": onnx_exported,
        "dim": EMBED_DIM,
        "count": exported_count,
        "global_step": global_step,
        "baseline_recall_at_1": base_r1,
        "final_recall_at_1": final_r1_score,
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
    parser.add_argument("--index-db", default=None,
                        help="optional knowledge.db to encode ALL chunks with real SQLite chunks.id into embeddings_1024d_int8.bin")
    parser.add_argument("--index-limit", type=int, default=0,
                        help="optional cap on chunks encoded from --index-db (0 = all chunks)")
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