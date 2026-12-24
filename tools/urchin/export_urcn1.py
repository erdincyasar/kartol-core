#!/usr/bin/env python3
"""Phase 9 Step 3B / Phase 17 Step 3B — URCHIN `URCN1`/`URCN2` exporter + stdlib-only reference forward pass.

This module is deliberately importable in TWO contexts:

1. **CI / equivalence tests** — ``--make-test-fixture`` runs with the Python
   STANDARD LIBRARY ONLY (``struct``, ``math``, ``json``, ``argparse``), so
   ``cargo test --test phase9_urchin_equiv`` passes on any machine even
   without PyTorch installed.
2. **Training export** — ``tools/urchin/train_urchin.py`` (PyTorch) imports
   :func:`write_urcn1` / :func:`write_urcn2` here to persist trained weights
   in the exact binary layout consumed by the Rust
   ``SequencePredictionOrgan::load_urcn1`` / ``load_urcn2`` / ``load_urcn_auto``.

URCN1/URCN2 binary layout (all little-endian), matching
``src/cognition/sequence_organ.rs`` byte-for-byte::

    u8[8]    magic b"URCN1\\0\\0\\0" or b"URCN2\\0\\0\\0"
    u32      vocab_size
    u32      n_neurons (128 for URCN1; 128 or 256 for URCN2)
    u32      settle_steps
    f32      alpha_exc
    f32      alpha_ref
    f32      v_th
    f32      w_reset
    f32[]    w_lat   (n_neurons * n_neurons, COLUMN-major: w_lat[j*n + i] = j -> i)
    f32[]    embed   (vocab_size * n_neurons, row-major)
    f32[]    w_dec   (vocab_size * n_neurons, row-major)
    f32[]    b_dec   (vocab_size)

Phase 17 Step 3B: `URCN2` (magic ``b"URCN2\\0\\0\\0"``) mirrors the URCN1
layout exactly and adds the 256-neuron variant (205 excitatory / 51
inhibitory, Dale's Law enforced). Legacy URCN1 files keep loading unchanged.

The pure-Python :func:`reference_step_token` mirrors the Rust ``step_token``
arithmetic exactly by rounding every intermediate to IEEE-754 binary32 via
:func:`f32` (``struct.pack('<f', x)`` uses round-to-nearest-even, identical
to Rust's ``as f32`` cast).
"""

import argparse
import json
import math
import struct

URCHIN_NEURONS = 128
URCHIN_EXCITATORY = 102
URCHIN_NEURONS_V2 = 256
URCHIN_EXCITATORY_V2 = 205
URCHIN_SETTLE_STEPS = 8
URCN1_MAGIC = b"URCN1\0\0\0"
# Phase 17 Step 3B: 256-neuron variant with its own magic. The binary layout
# is identical to URCN1 except for the magic and the `n_neurons` header field.
URCN2_MAGIC = b"URCN2\0\0\0"
LN2 = f32(math.log(2.0)) if False else None  # placeholder, set below after f32 def


def f32(x):
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


LN2 = f32(math.log(2.0))


def _write_urcn(path, magic, n_neurons, vocab_size, settle_steps, alpha_exc, alpha_ref, v_th, w_reset,
                w_lat, embed, w_dec, b_dec):
    """Write a `URCN1`/`URCN2` binary file readable by Rust ``load_urcn_auto``.

    All weight arguments are flat sequences of numbers (Python floats or
    torch-derived lists); they are serialized as little-endian f32 in the
    exact order the Rust loader expects.
    """
    assert n_neurons in (URCHIN_NEURONS, URCHIN_NEURONS_V2), "n_neurons must be 128 or 256"
    n_lat = n_neurons * n_neurons
    assert len(w_lat) == n_lat, "w_lat must have n_neurons*n_neurons entries (column-major)"
    assert len(embed) == vocab_size * n_neurons, "embed size mismatch"
    assert len(w_dec) == vocab_size * n_neurons, "w_dec size mismatch"
    assert len(b_dec) == vocab_size, "b_dec size mismatch"

    header = struct.pack(
        "<8sIIIffff",
        magic,
        vocab_size,
        n_neurons,
        settle_steps,
        f32(alpha_exc),
        f32(alpha_ref),
        f32(v_th),
        f32(w_reset),
    )
    body = struct.pack(
        "<%df" % (n_lat + vocab_size * n_neurons * 2 + vocab_size),
        *[f32(x) for x in list(w_lat) + list(embed) + list(w_dec) + list(b_dec)],
    )
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(body)


def write_urcn1(path, vocab_size, settle_steps, alpha_exc, alpha_ref, v_th, w_reset,
                w_lat, embed, w_dec, b_dec):
    """Write a `URCN1` binary file readable by Rust ``load_urcn1``.

    Kept as a stable wrapper around :func:`_write_urcn` so existing
    training/export call sites keep working unchanged (128 neurons only).
    """
    _write_urcn(path, URCN1_MAGIC, URCHIN_NEURONS, vocab_size, settle_steps, alpha_exc,
                alpha_ref, v_th, w_reset, w_lat, embed, w_dec, b_dec)


def write_urcn2(path, vocab_size, n_neurons, settle_steps, alpha_exc, alpha_ref, v_th,
                w_reset, w_lat, embed, w_dec, b_dec):
    """Write a `URCN2` binary file (``n_neurons`` in {128, 256})."""
    _write_urcn(path, URCN2_MAGIC, n_neurons, vocab_size, settle_steps, alpha_exc,
                alpha_ref, v_th, w_reset, w_lat, embed, w_dec, b_dec)


def softplus_centered(x):
    """`ln(1 + e^x) - ln 2`, clamped for stability — mirrors Rust exactly."""
    if x > 20.0:
        return f32(x - LN2)
    if x < -20.0:
        return -LN2
    e = f32(math.exp(x))
    s = f32(1.0 + e)
    ln = f32(math.log(s))
    return f32(ln - LN2)


def reference_step_token(token_id, model, state):
    """Pure-Python mirror of Rust ``SequencePredictionOrgan::step_token``.

    ``model`` is a dict with keys ``vocab_size, embed, w_lat, w_dec, b_dec,
    alpha_exc, alpha_ref, v_th, w_reset, settle_steps`` (plus optional
    ``n_neurons``, defaulting to 128).  ``state`` is a dict
    with mutable ``v_exc, v_res, spikes`` lists (mutated in place).

    Returns ``(predicted_token, confidence, spike_count)``.
    """
    vocab_size = model["vocab_size"]
    n_neurons = model.get("n_neurons", URCHIN_NEURONS)
    embed = model["embed"]
    w_lat = model["w_lat"]
    w_dec = model["w_dec"]
    b_dec = model["b_dec"]
    alpha_exc = model["alpha_exc"]
    alpha_ref = model["alpha_ref"]
    v_th = model["v_th"]
    w_reset = model["w_reset"]
    settle_steps = model["settle_steps"]

    v_exc = state["v_exc"]
    v_res = state["v_res"]
    spikes = state["spikes"]

    tok = int(token_id)
    if tok >= vocab_size:
        # Rust returns SequencePrediction::default() without touching state.
        return (0, 0.0, 0)

    # Input drive (computed once per token).
    base = tok * n_neurons
    drive = [f32(alpha_exc * softplus_centered(embed[base + i]))
             for i in range(n_neurons)]

    # Multi-step lateral settling.
    for _ in range(settle_steps):
        lat = [0.0] * n_neurons
        for j in range(n_neurons):
            if spikes[j] != 0:
                col = j * n_neurons
                for i in range(n_neurons):
                    lat[i] = f32(lat[i] + w_lat[col + i])
        for i in range(n_neurons):
            vr = f32(v_res[i] * alpha_ref)
            ve = f32(f32(f32(alpha_ref * v_exc[i]) + drive[i]) + lat[i])
            if f32(ve - vr) >= v_th:
                spikes[i] = 1
                ve = f32(ve - v_th)
                vr = f32(vr + w_reset)
            else:
                spikes[i] = 0
            v_res[i] = vr
            v_exc[i] = ve

    # Decode pass 1: argmax logits (recomputed, stack-only in Rust).
    best = 0
    best_logit = float("-inf")
    for v in range(vocab_size):
        row = v * n_neurons
        logit = b_dec[v]
        for i in range(n_neurons):
            logit = f32(logit + f32(w_dec[row + i] * v_exc[i]))
        if logit > best_logit:
            best_logit = logit
            best = v

    # Decode pass 2: softmax confidence around the max.
    sum_exp = 0.0
    for v in range(vocab_size):
        row = v * n_neurons
        logit = b_dec[v]
        for i in range(n_neurons):
            logit = f32(logit + f32(w_dec[row + i] * v_exc[i]))
        sum_exp = f32(sum_exp + f32(math.exp(f32(logit - best_logit))))
    confidence = f32(1.0 / sum_exp) if sum_exp > 0.0 else 0.0

    spike_count = sum(spikes)
    return (best, confidence, spike_count)


def fresh_state(n_neurons=URCHIN_NEURONS):
    return {
        "v_exc": [0.0] * n_neurons,
        "v_res": [0.0] * n_neurons,
        "spikes": [0] * n_neurons,
    }


def build_deterministic_model(vocab_size, seed, n_neurons=URCHIN_NEURONS):
    """Replicates Rust ``new_small_deterministic_with_neurons`` bit-for-bit (LCG init)."""
    assert n_neurons in (URCHIN_NEURONS, URCHIN_NEURONS_V2), "n_neurons must be 128 or 256"
    n_exc = URCHIN_EXCITATORY if n_neurons == URCHIN_NEURONS else URCHIN_EXCITATORY_V2
    mask = (1 << 64) - 1
    rng = (seed * 6364136223846793005 + 1442695040888963407) & mask

    def nxt():
        nonlocal rng
        rng = (rng * 6364136223846793005 + 1442695040888963407) & mask
        # Symmetric value in [-0.5, 0.5); exact in f32 (power-of-two ops).
        return f32(float(rng >> 40) / float(1 << 24)) - 0.5

    embed = [nxt() for _ in range(vocab_size * n_neurons)]

    w_lat = [0.0] * (n_neurons * n_neurons)
    for j in range(n_neurons):
        for i in range(n_neurons):
            if i == j:
                continue  # no self-connectivity
            magnitude = f32(nxt() * 0.01)
            w_lat[j * n_neurons + i] = (
                max(magnitude, 0.0) if j < n_exc
                else min(magnitude, 0.0)
            )

    w_dec = [f32(nxt() * 0.1) for _ in range(vocab_size * n_neurons)]
    b_dec = [0.0] * vocab_size

    return {
        "vocab_size": vocab_size,
        "n_neurons": n_neurons,
        "embed": embed,
        "w_lat": w_lat,
        "w_dec": w_dec,
        "b_dec": b_dec,
        "alpha_exc": 0.5,
        "alpha_ref": 0.9,
        "v_th": 1.0,
        "w_reset": 0.1,
        "settle_steps": URCHIN_SETTLE_STEPS,
    }


def make_test_fixture(out_bin, out_ref, vocab_size=64, seed=0xF17EED, n_neurons=URCHIN_NEURONS):
    """Generate a deterministic URCN1/URCN2 binary + reference inference JSON."""
    model = build_deterministic_model(vocab_size, seed, n_neurons)
    if n_neurons == URCHIN_NEURONS_V2:
        write_urcn2(
            out_bin,
            vocab_size,
            n_neurons,
            model["settle_steps"],
            model["alpha_exc"],
            model["alpha_ref"],
            model["v_th"],
            model["w_reset"],
            model["w_lat"],
            model["embed"],
            model["w_dec"],
            model["b_dec"],
        )
    else:
        write_urcn1(
            out_bin,
            vocab_size,
            model["settle_steps"],
            model["alpha_exc"],
            model["alpha_ref"],
            model["v_th"],
            model["w_reset"],
            model["w_lat"],
            model["embed"],
            model["w_dec"],
            model["b_dec"],
        )

    tokens = [3, 17, 1, 63, 8, 8, 40, 2]
    state = fresh_state(n_neurons)
    predicted, confidences, spike_counts = [], [], []
    for t in tokens:
        pred, conf, sc = reference_step_token(t, model, state)
        predicted.append(pred)
        confidences.append(conf)
        spike_counts.append(sc)

    with open(out_ref, "w") as fh:
        json.dump(
            {
                "tokens": tokens,
                "predicted": predicted,
                "spike_counts": spike_counts,
                "confidences": confidences,
            },
            fh,
        )
    print("wrote %s and %s (vocab=%d, neurons=%d, seed=0x%X)"
          % (out_bin, out_ref, vocab_size, n_neurons, seed))


def main():
    ap = argparse.ArgumentParser(description="URCN1/URCN2 exporter + reference forward pass")
    ap.add_argument("--make-test-fixture", action="store_true",
                    help="generate a deterministic URCN1/URCN2 binary + reference JSON (stdlib only)")
    ap.add_argument("--out-bin", default="urchin_fixture.bin")
    ap.add_argument("--out-ref", default="urchin_fixture.json")
    ap.add_argument("--vocab-size", type=int, default=64)
    ap.add_argument("--neurons", type=int, choices=[URCHIN_NEURONS, URCHIN_NEURONS_V2],
                    default=URCHIN_NEURONS, help="neuron count: 128 -> URCN1, 256 -> URCN2")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xF17EED)
    args = ap.parse_args()
    if args.make_test_fixture:
        make_test_fixture(args.out_bin, args.out_ref, args.vocab_size, args.seed, args.neurons)


if __name__ == "__main__":
    main()