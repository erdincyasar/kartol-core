#!/usr/bin/env python3
"""URCHIN sequence-prediction trainer (Phase 9 — Step 3B; Phase 17 — Step 3B).

Self-contained PyTorch trainer for the Dale-law LIF recurrent layer used by
the Rust `SequencePredictionOrgan` (kartol-core) at 128 neurons (`URCN1`)
or 256 neurons (`URCN2`, `--neurons 256`). Ready for
Kaggle 2xT4, Colab Pro A100/L4, or a local RTX 4060 — `torch` is imported
lazily at runtime so this file can be inspected (and its module-level
helpers imported) on machines without PyTorch.

Training setup:
  - Universal UTF-8 byte-level tokenizer by default (`--tokenizer-mode
    byte256`, vocab_size = 256, byte values 0..=255 — matches Rust
    `str::as_bytes()` bit-for-bit, no external vocab files needed);
    legacy `--tokenizer-mode char` keeps the character-level tokenizer
    (built from the corpus, id 0 = unknown).
  - Next-token prediction: input t_0..t_{n-1}, target t_1..t_n.
  - Surrogate-gradient BPTT through the multi-step lateral settling loop
    (Sigmoid surrogate, alpha = 4.0).
  - Dale's Law enforced STRUCTURALLY during training via a fixed per-column
    sign reparameterization: source neurons 0..n_exc (excitatory) can only
    produce non-negative outgoing weights; n_exc..n (inhibitory) only
    non-positive ones; no self-connections (n_exc/n = 102/128 or 205/256).
  - AdamW + cosine LR schedule.
  - Logs real tokens/s, peak VRAM (CUDA) / peak RSS, and train/val loss
    per epoch, then exports the weights via `write_urcn1` / `write_urcn2`
    (URCN1/URCN2 binary, directly readable by
    `SequencePredictionOrgan::load_urcn1` / `load_urcn2` / `load_urcn_auto`).

Corpus sources (exactly one required):
  --text-file <path>   plain UTF-8 text (last 10% held out as validation)
  --db <knowledge.db>  knowledge.db `chunks` table: split='train' for
                       training, split='test' for validation
  --event-stream <path>  JSONL event-stream export (records carrying a
                       non-empty `text`/`label`/`event` string; stdlib-only
                       loader, last 10% of records held out as validation)

Examples:
  python3 tools/urchin/train_urchin.py --text-file corpus.txt --epochs 3 \
      --out urchin.bin
  python3 tools/urchin/train_urchin.py --db knowledge.db --vocab-size 256 \
      --epochs 5 --out urchin.bin
  python3 tools/urchin/train_urchin.py --event-stream train_events.jsonl \
      --neurons 256 --out urchin_v2.bin
"""

import argparse
import json
import math
import os
import sqlite3
import sys
import time

# ---------------------------------------------------------------------------
# Architecture constants — must match Rust `sequence_organ.rs` / URCN1 layout.
# ---------------------------------------------------------------------------
URCHIN_NEURONS = 128
URCHIN_EXCITATORY = 102          # ~80% excitatory (Dale's Law split)
# Phase 17 Step 3B: 256-neuron URCN2 variant (205 excitatory / 51 inhibitory).
URCHIN_NEURONS_V2 = 256
URCHIN_EXCITATORY_V2 = 205       # ~80% excitatory (Dale's Law split)
SETTLE_STEPS = 8                 # lateral settling steps per token
ALPHA_EXC = 0.5                  # input drive gain
ALPHA_REF = 0.9                  # membrane / reset trace decay
V_TH = 1.0                       # spike threshold
W_RESET = 0.1                    # spike-after reset + refractory bump
SURROGATE_ALPHA = 4.0            # Sigmoid surrogate gradient sharpness
LN2 = math.log(2.0)              # softplus centering constant


# ---------------------------------------------------------------------------
# Corpus loading (stdlib only — safe without torch).
# ---------------------------------------------------------------------------
def load_corpus_from_db(db_path):
    """Read (train_text, val_text) from a knowledge.db `chunks` table."""
    if not os.path.exists(db_path):
        raise SystemExit(f"error: database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "chunks" not in tables:
            raise SystemExit("error: database has no `chunks` table")
        train = "\n".join(r[0] for r in conn.execute(
            "SELECT text FROM chunks WHERE split='train' ORDER BY id"))
        val = "\n".join(r[0] for r in conn.execute(
            "SELECT text FROM chunks WHERE split='test' ORDER BY id"))
    finally:
        conn.close()
    if not train.strip():
        raise SystemExit("error: no `train` split rows found in database")
    if not val.strip():
        # Fall back to a deterministic tail slice of train.
        cut = max(1, int(len(train) * 0.9))
        val, train = train[cut:], train[:cut]
    return train, val


def load_corpus_from_file(path):
    """Read (train_text, val_text) from a UTF-8 text file (last 10% = val)."""
    if not os.path.exists(path):
        raise SystemExit(f"error: text file not found: {path}")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if len(text) < 256:
        raise SystemExit("error: text file too small to train on")
    cut = max(1, int(len(text) * 0.9))
    return text[:cut], text[cut:]


def load_corpus_from_event_stream(path):
    """Read (train_text, val_text) from a JSONL event-stream export.

    Phase 17 Step 3B: stdlib-only reader for `export_events`-style JSONL.
    Accepts records carrying a non-empty string `text`, `label`, or `event`
    field (first match wins); blank lines, malformed JSON, non-object
    records, and records without usable text are skipped deterministically.
    Requires at least 10 usable records. The validation split is the last
    10% of records (order-preserving, deterministic).
    """
    if not os.path.exists(path):
        raise SystemExit(f"error: event stream file not found: {path}")
    records = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            for key in ("text", "label", "event"):
                val = rec.get(key)
                if isinstance(val, str) and val.strip():
                    records.append(val.strip())
                    break
    if len(records) < 10:
        raise SystemExit(
            f"error: event stream has only {len(records)} usable records "
            "(need >= 10 records with a non-empty text/label/event string)")
    cut = max(1, int(len(records) * 0.9))
    train_text = "\n".join(records[:cut])
    val_text = "\n".join(records[cut:])
    if not val_text.strip():
        # Guarantee a non-empty validation split even on boundary inputs.
        val_text = records[-1]
        train_text = "\n".join(records[:-1])
    return train_text, val_text


class CharTokenizer:
    """Deterministic character-level tokenizer; id 0 is reserved for unknown."""

    def __init__(self, vocab_size):
        self.max_id = max(2, vocab_size - 1)
        self.char_to_id = {}

    def build(self, text):
        chars = sorted(set(text))[: self.max_id]
        self.char_to_id = {c: i + 1 for i, c in enumerate(chars)}
        return len(self.char_to_id) + 1

    def encode(self, text):
        m = self.char_to_id
        return [m.get(c, 0) for c in text]


class ByteTokenizer:
    """Universal lossless UTF-8 byte tokenizer (vocab_size = 256, ids 0..255).
    Matches Rust `str::as_bytes()` 100% bit-for-bit without external vocab files.
    """
    vocab_size = 256

    def build(self, _text):
        return 256

    def encode(self, text):
        return list(text.encode("utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Trainer (torch imported lazily inside `train`).
# ---------------------------------------------------------------------------
def train(args):
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        raise SystemExit(
            "error: PyTorch is required for training "
            "(pip install torch). The stdlib-only fixture generator "
            "tools/urchin/export_urcn1.py works without it.")

    from export_urcn1 import write_urcn1, write_urcn2  # same directory

    torch.manual_seed(args.seed)

    # Phase 17 Step 3B: parameterized neuron count (128 = URCN1, 256 = URCN2).
    n_neurons = int(args.neurons)
    n_exc = URCHIN_EXCITATORY if n_neurons == 128 else URCHIN_EXCITATORY_V2

    # ---- corpus -----------------------------------------------------------
    if args.db:
        train_text, val_text = load_corpus_from_db(args.db)
    elif args.event_stream:
        train_text, val_text = load_corpus_from_event_stream(args.event_stream)
    else:
        train_text, val_text = load_corpus_from_file(args.text_file)

    if args.tokenizer_mode == "byte256":
        # Phase 10 Step 1B: universal lossless UTF-8 byte tokenizer — matches
        # Rust `str::as_bytes()` bit-for-bit, no external vocab files needed.
        tok = ByteTokenizer()
        vocab_size = tok.build(train_text)
        print(f"[urchin] tokenizer: byte256 (universal UTF-8 bytes, vocab {vocab_size})")
    else:
        tok = CharTokenizer(args.vocab_size)
        vocab_size = tok.build(train_text)
        print(f"[urchin] vocab size: {vocab_size} (cap {args.vocab_size})")

    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
    print(f"[urchin] train tokens: {len(train_ids)}  val tokens: {len(val_ids)}")

    use_data_parallel = False
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda:all":
        if not torch.cuda.is_available():
            raise SystemExit("error: --device cuda:all requested but CUDA is not available")
        device = torch.device("cuda:0")
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1 and args.batch_size >= 32:
            use_data_parallel = True
            print(f"[urchin] multi-GPU DataParallel active across {n_gpu} GPUs (15 GB per T4, separate cards)")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit(f"error: --device {args.device} requested but CUDA is not available")
    print(f"[urchin] device: {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    if torch.cuda.is_available() and torch.cuda.device_count() > 1 and not use_data_parallel:
        print(f"[urchin] NOTE: {torch.cuda.device_count()} GPUs visible; single-GPU "
              f"training uses {device} only (15 GB per T4 on Kaggle), VRAM is NOT pooled.")

    # ---- model ------------------------------------------------------------
    class UrchinLIF(torch.nn.Module):
        """N-neuron Dale-law LIF recurrent layer with surrogate gradients.

        `n_neurons` is 128 (`URCN1`) or 256 (`URCN2`, Phase 17 Step 3B).

        `w_lat_raw` is reparameterized into a strictly Dale-signed matrix:
        columns 0..n_exc (excitatory sources) clamped >= 0, columns
        n_exc..n_neurons (inhibitory sources) clamped <= 0, diagonal
        forced to zero. This matches the Rust `enforce_dale_law`
        invariant exactly.
        """

        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Parameter(torch.empty(vocab_size, n_neurons))
            torch.nn.init.normal_(self.embed, std=0.25)
            self.w_lat_raw = torch.nn.Parameter(
                torch.full((n_neurons, n_neurons), -4.6)
                + torch.randn(n_neurons, n_neurons) * 0.1)
            self.w_dec = torch.nn.Parameter(
                torch.randn(vocab_size, n_neurons) * 0.1)
            self.b_dec = torch.nn.Parameter(torch.zeros(vocab_size))
            col_sign = torch.where(
                torch.arange(n_neurons) < n_exc,
                torch.ones(n_neurons), -torch.ones(n_neurons))
            self.register_buffer("col_sign", col_sign.unsqueeze(1))  # [n,1]
            self.register_buffer("off_diag", 1.0 - torch.eye(n_neurons))

        @property
        def w_lat(self):
            # [j, i]: weight from source j onto target i (column-major export).
            # softplus(w_lat_raw) > 0 is C^inf smooth (no dead-gradient clamp,
            # no kink at 0 like abs), so col_sign strictly enforces Dale's Law
            # at every forward/backward step and at export.
            return F.softplus(self.w_lat_raw) * self.col_sign * self.off_diag

        def forward(self, tokens):
            """tokens: [B, T] long. Returns mean cross-entropy loss.

            Processes the sequence token-by-token carrying LIF state (the
            deployment semantics of `step_token`), with full BPTT through
            the surrogate-gradient settling loop inside each token.
            """
            b_sz, seq_len = tokens.shape
            if seq_len < 2:
                raise ValueError("seq_len must be >= 2 for next-token prediction")
            drive_all = ALPHA_EXC * (F.softplus(self.embed[tokens]) - LN2)  # [B,T,n]
            v = torch.zeros(b_sz, n_neurons, device=tokens.device)
            vr = torch.zeros(b_sz, n_neurons, device=tokens.device)
            # Carry `spikes` across tokens to match Rust `SequencePredictionOrgan::step_token`.
            spikes = torch.zeros(b_sz, n_neurons, device=tokens.device)
            losses = []
            for t in range(seq_len - 1):
                drive = drive_all[:, t]
                for _ in range(SETTLE_STEPS):
                    lat = spikes @ self.w_lat
                    vr = vr * ALPHA_REF
                    v = ALPHA_REF * v + drive + lat
                    over = v - vr - V_TH
                    spikes = torch.sigmoid(SURROGATE_ALPHA * over)
                    # Soft spike reset (detached: reset is not a gradient path).
                    sp = spikes.detach()
                    v = v - V_TH * sp
                    vr = vr + W_RESET * sp
                # Decode from final membrane potentials (matches Rust decode).
                logits = v @ self.w_dec.t() + self.b_dec
                losses.append(F.cross_entropy(
                    logits.reshape(-1, vocab_size), tokens[:, t + 1]))
            return torch.stack(losses).mean()

    model = UrchinLIF().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[urchin] trainable parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs))

    use_amp = bool(args.amp and device.type == "cuda")
    # Phase 10 Step 1B: modern torch.amp API (PyTorch 2.x) — zero FutureWarnings.
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    else:
        scaler = None

    def _autocast_ctx(use_amp):
        """torch.amp.autocast wrapper (PyTorch 2.x API, legacy fallback)."""
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp)
        return torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16)

    if args.amp and device.type != "cuda":
        print("[urchin] NOTE: --amp ignored on CPU (FP32 active)")

    start_epoch = 1
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        if ckpt.get("tokenizer_mode", "char") == "char" and "vocab" in ckpt:
            tok.char_to_id = ckpt["vocab"]
            train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
            val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
        print(f"[urchin] resumed from {args.resume} (next epoch={start_epoch}, global_step={global_step})")

    if device.type == "cuda" and (train_ids.numel() + val_ids.numel()) * 8 <= 512 * 1024 * 1024:
        train_ids = train_ids.to(device)
        val_ids = val_ids.to(device)

    run_model = torch.nn.DataParallel(model) if use_data_parallel else model

    if args.checkpoint_dir:
        os.makedirs(args.checkpoint_dir, exist_ok=True)

    def run_epoch(ids, train_mode):
        nonlocal global_step
        if train_mode:
            run_model.train()
        else:
            run_model.eval()
        n_batches = max(1, len(ids) // (args.batch_size * args.seq_len))
        total_loss, total_tokens, t0 = 0.0, 0, time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for bi in range(n_batches):
            chunk = ids[bi * args.batch_size * args.seq_len:
                        (bi + 1) * args.batch_size * args.seq_len]
            if len(chunk) < args.batch_size * args.seq_len:
                break
            batch = chunk.view(args.batch_size, args.seq_len)
            if batch.device != device:
                batch = batch.to(device, non_blocking=True)
            if train_mode:
                if use_amp:
                    with _autocast_ctx(use_amp):
                        loss = run_model(batch)
                        if loss.ndim > 0:
                            loss = loss.mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss = run_model(batch)
                    if loss.ndim > 0:
                        loss = loss.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
            else:
                with torch.no_grad():
                    if use_amp:
                        with _autocast_ctx(use_amp):
                            loss = run_model(batch)
                            if loss.ndim > 0:
                                loss = loss.mean()
                    else:
                        loss = run_model(batch)
                        if loss.ndim > 0:
                            loss = loss.mean()
            total_loss += loss.item()
            total_tokens += batch.numel()
            if (bi + 1) % 10 == 0 or bi + 1 == n_batches:
                dt = max(1e-9, time.perf_counter() - t0)
                print(f"  [epoch {bi + 1}/{n_batches}] "
                      f"loss={total_loss / (bi + 1):.4f} "
                      f"tokens/s={total_tokens / dt:,.0f}")
        dt = max(1e-9, time.perf_counter() - t0)
        return total_loss / n_batches, total_tokens / dt

    # ---- training loop ----------------------------------------------------
    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_tps = run_epoch(train_ids, True)
        val_loss, _ = run_epoch(val_ids, False)
        scheduler.step()
        if device.type == "cuda":
            peak_vram_mb = max(peak_vram_mb,
                               torch.cuda.max_memory_allocated(device) / 2**20)
        try:
            import resource
            peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            peak_rss_mb = 0.0
        dt = time.perf_counter() - t0
        print(f"[epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} tokens/s={train_tps:,.0f} "
              f"time={dt:.1f}s lr={opt.param_groups[0]['lr']:.2e} "
              f"peak_vram={peak_vram_mb:.0f}MB peak_rss={peak_rss_mb:.0f}MB")
        if args.checkpoint_dir:
            ckpt_path = os.path.join(args.checkpoint_dir, "urchin_latest.pt")
            tmp_path = ckpt_path + ".tmp"
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "tokenizer_mode": args.tokenizer_mode,
                    "vocab": tok.char_to_id if args.tokenizer_mode == "char" else None,
                    "args": vars(args),
                },
                tmp_path,
            )
            os.replace(tmp_path, ckpt_path)

    # ---- Dale's Law check + export -----------------------------------------
    w = model.w_lat.detach()
    assert bool((w[:n_exc] >= 0.0).all()), "Dale violation (excitatory)"
    assert bool((w[n_exc:] <= 0.0).all()), "Dale violation (inhibitory)"
    assert bool((torch.diag(model.w_lat) == 0.0).all()), "diagonal must be zero"

    w_lat_flat = [float(x) for x in model.w_lat.detach().reshape(-1).tolist()]
    embed_flat = [float(x) for x in model.embed.detach().reshape(-1).tolist()]
    w_dec_flat = [float(x) for x in model.w_dec.detach().reshape(-1).tolist()]
    b_dec_flat = [float(x) for x in model.b_dec.detach().reshape(-1).tolist()]
    if n_neurons == URCHIN_NEURONS_V2:
        # Phase 17 Step 3B: 256-neuron export uses the URCN2 binary format.
        write_urcn2(args.out, vocab_size, n_neurons, SETTLE_STEPS, ALPHA_EXC, ALPHA_REF,
                    V_TH, W_RESET, w_lat_flat, embed_flat, w_dec_flat, b_dec_flat)
    else:
        write_urcn1(args.out, vocab_size, SETTLE_STEPS, ALPHA_EXC, ALPHA_REF,
                    V_TH, W_RESET, w_lat_flat, embed_flat, w_dec_flat, b_dec_flat)
    print(f"[urchin] exported {args.out} "
          f"(vocab={vocab_size}, neurons={n_neurons}, settle={SETTLE_STEPS})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text-file", help="plain UTF-8 training corpus")
    src.add_argument("--db", help="knowledge.db with `chunks` train/test splits")
    src.add_argument("--event-stream",
                     help="JSONL event-stream corpus (records with non-empty text/label/event)")
    ap.add_argument("--vocab-size", type=int, default=512,
                    help="tokenizer vocab cap (default 512, --tokenizer-mode char only)")
    ap.add_argument("--neurons", type=int, choices=[128, 256], default=128,
                    help="URCHIN neuron count: 128 exports URCN1, 256 exports URCN2 (default 128)")
    ap.add_argument("--tokenizer-mode", choices=["byte256", "char"], default="byte256",
                    help="tokenization mode (default byte256: universal lossless UTF-8 bytes, vocab 256)")
    ap.add_argument("--epochs", type=int, default=3, help="training epochs")
    ap.add_argument("--out", default="urchin.bin",
                    help="output URCN1/URCN2 weights path (default urchin.bin)")
    ap.add_argument("--seed", type=int, default=1337, help="random seed")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=32,
                    help="BPTT sequence length in tokens")
    ap.add_argument("--lr", type=float, default=3e-3, help="peak AdamW LR")
    ap.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda:0", "cuda:1", "cuda:all"],
        default="auto",
        help="training device (default auto: cuda:0 if available else cpu; cuda:all uses DataParallel across visible GPUs)",
    )
    ap.add_argument(
        "--checkpoint-dir",
        help="optional directory for atomic per-epoch checkpoints (urchin_latest.pt)",
    )
    ap.add_argument(
        "--resume",
        help="resume training from a previously saved .pt checkpoint",
    )
    ap.add_argument(
        "--amp",
        action="store_true",
        help="enable CUDA FP16 mixed precision (autocast + GradScaler); FP32 is default",
    )
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()