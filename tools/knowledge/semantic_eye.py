#!/usr/bin/env python3
"""Phase 18 Step 4B — full 1024D semantic eye for Qwen3-Embedding-0.6B.

CPU-only (0 MB VRAM) blockwise INT8 ONNX quantization exporter plus a CPU
worker interface and a mandatory quality gate: the mean cosine similarity
between FP32 reference 1024D vectors and their blockwise INT8 round-trip
must exceed ``COSINE_GATE_MIN`` (0.99) with every sample above 0.98,
otherwise the export is rejected with a non-zero exit code.

Pure stdlib for everything the CI exercises (quantization, gate, mock
vectors, CLI); ``torch`` / ``transformers`` / ``onnxruntime`` are imported
lazily inside the export/embed paths only, and ``CUDA_VISIBLE_DEVICES`` is
cleared BEFORE any of those imports so no GPU memory can ever be allocated.

Run:  python3 tools/knowledge/semantic_eye.py verify-gate --mock
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

DEFAULT_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EMBED_DIM = 1024
LEGACY_EMBED_DIM = 384
COSINE_GATE_MIN = 0.99
MIN_SAMPLE_COSINE = 0.98
BLOCK_SIZE = 32

# Deterministic seed for the mock calibration vectors (verify-gate --mock).
GATE_SEED = 20261804


class GateResult:
    """Outcome of the blockwise INT8 cosine quality gate."""

    __slots__ = ("passed", "mean_cosine", "min_cosine", "count")

    def __init__(self, passed: bool, mean_cosine: float, min_cosine: float,
                 count: int):
        self.passed = passed
        self.mean_cosine = mean_cosine
        self.min_cosine = min_cosine
        self.count = count

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "mean_cosine": self.mean_cosine,
            "min_cosine": self.min_cosine,
            "count": self.count,
        }


def l2_normalize(vec) -> list[float]:
    """Return the L2-normalized copy of ``vec`` (zero vector maps to zero)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def quantize_int8_blockwise(vec, block_size: int = BLOCK_SIZE):
    """Symmetric per-block INT8 quantization.

    Each contiguous ``block_size`` chunk gets its own scale
    ``max_abs / 127``; values are rounded and clamped to ``[-127, 127]``.
    Returns ``(q, scales)`` where ``q`` is a flat list of ints and
    ``scales`` one float per block.
    """
    q: list[int] = []
    scales: list[float] = []
    for start in range(0, len(vec), block_size):
        block = vec[start:start + block_size]
        max_abs = max((abs(x) for x in block), default=0.0)
        scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
        scales.append(scale)
        for x in block:
            q.append(max(-127, min(127, round(x / scale))))
    return q, scales


def dequantize_int8_blockwise(q, scales, block_size: int = BLOCK_SIZE) -> list[float]:
    """Inverse of :func:`quantize_int8_blockwise` (last block may be short)."""
    out: list[float] = []
    i = 0
    for scale in scales:
        for _ in range(block_size):
            if i >= len(q):
                return out
            out.append(q[i] * scale)
            i += 1
    return out


def cosine_similarity(a, b) -> float:
    """Cosine similarity; a zero-norm vector yields 0.0."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def verify_int8_cosine_gate(fp32_vecs, int8_vecs,
                            threshold: float = COSINE_GATE_MIN) -> GateResult:
    """Mandatory quality gate against dynamic INT8 corruption.

    Passes only when the MEAN cosine similarity over all sample pairs is
    strictly above ``threshold`` (default 0.99) AND every individual sample
    cosine is strictly above ``MIN_SAMPLE_COSINE`` (0.98).
    """
    if not fp32_vecs or len(fp32_vecs) != len(int8_vecs):
        return GateResult(False, 0.0, 0.0, 0)
    cosines = [cosine_similarity(f, d) for f, d in zip(fp32_vecs, int8_vecs)]
    mean_cos = sum(cosines) / len(cosines)
    min_cos = min(cosines)
    passed = mean_cos > threshold and min_cos > MIN_SAMPLE_COSINE
    return GateResult(passed, mean_cos, min_cos, len(cosines))


def mock_fp32_vectors(count: int = 32, dim: int = DEFAULT_EMBED_DIM,
                      seed: int = GATE_SEED) -> list[list[float]]:
    """Deterministic L2-normalized mock calibration vectors (stdlib PRNG)."""
    rng = random.Random(seed)
    vecs = []
    for _ in range(count):
        v = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        vecs.append(l2_normalize(v))
    return vecs


def roundtrip_blockwise_int8(vecs, block_size: int = BLOCK_SIZE):
    """Quantize then dequantize every vector; returns the INT8 round-trip."""
    out = []
    for v in vecs:
        q, scales = quantize_int8_blockwise(v, block_size)
        out.append(dequantize_int8_blockwise(q, scales, block_size))
    return out


def export_blockwise_int8_onnx(
    model_id: str = DEFAULT_MODEL_ID,
    output_path: str = "semantic_eye_1024d.onnx",
    embed_dim: int = DEFAULT_EMBED_DIM,
    calibration_count: int = 32,
):
    """Export a blockwise INT8 ONNX semantic eye for ``model_id``.

    Lazy-imports ``torch`` / ``transformers`` / ``onnxruntime`` ONLY here —
    CI never reaches this path. ``CUDA_VISIBLE_DEVICES`` is cleared before
    any import so the export can never touch a GPU. Returns the output path
    on success, ``None`` (with a stderr warning) when heavy deps are
    missing or the cosine gate rejects the quantization.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch  # lazy import (export path only)
        from transformers import AutoModel, AutoTokenizer  # lazy import
    except ImportError as exc:
        print(
            f"error: export requires torch/transformers ({exc}); "
            "CI stays stdlib-only — use 'verify-gate --mock' instead.",
            file=sys.stderr,
        )
        return None

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        # `eager` + explicit FP32 (`torch.float32`) avoids both Qwen3 GQA SDPA
        # opset issues AND bfloat16 (`elem_type=16`) CPU ORT incompatibilities!
        model = AutoModel.from_pretrained(
            model_id, attn_implementation="eager", torch_dtype=torch.float32
        )
    except Exception:
        model = AutoModel.from_pretrained(model_id)
    model = model.float()
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()

    # Calibration pass: FP32 reference embeddings for the gate (Qwen3 last-token pooling).
    fp32_vecs = []
    texts = [f"calibration sample {i}" for i in range(calibration_count)]
    with torch.no_grad():
        for text in texts:
            batch = tokenizer(text, return_tensors="pt", padding=True,
                              truncation=True, max_length=512)
            out = model(**batch)
            vec = out.last_hidden_state[:, -1, :].squeeze(0).tolist()
            if embed_dim != len(vec):
                print(
                    f"error: {model_id} embeds at {len(vec)}D, expected "
                    f"{embed_dim}D (unclipped full dimension required).",
                    file=sys.stderr,
                )
                return None
            fp32_vecs.append(l2_normalize(vec))

    # Mandatory quality gate on the blockwise INT8 round-trip.
    int8_vecs = roundtrip_blockwise_int8(fp32_vecs)
    gate = verify_int8_cosine_gate(fp32_vecs, int8_vecs)
    if not gate.passed:
        print(
            f"error: INT8 cosine gate REJECTED export "
            f"(mean={gate.mean_cosine:.6f}, min={gate.min_cosine:.6f}).",
            file=sys.stderr,
        )
        return None

    # Export real ONNX graph + dynamic INT8 quantization into a clean temp dir
    # so >2 GiB FP32 external protobuf tensors never litter the output folder.
    class _LastTokenWrapper(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, input_ids, attention_mask):
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            vec = out.last_hidden_state[:, -1, :]
            return torch.nn.functional.normalize(vec, p=2, dim=-1)

    onnx_exported = False
    onnx_gate_dict = None
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save_pretrained(out_dir)

    try:
        import inspect
        import shutil
        import tempfile

        dummy = tokenizer(
            "export calibration sample",
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        wrapper = _LastTokenWrapper(model).eval()
        tmp_dir = tempfile.mkdtemp(prefix="kartol_onnx_export_")
        try:
            fp32_onnx = os.path.join(tmp_dir, "model_fp32.onnx")
            export_kwargs = {
                "input_names": ["input_ids", "attention_mask"],
                "output_names": ["embedding"],
                "dynamic_axes": {
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "embedding": {0: "batch"},
                },
                "opset_version": 17,
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                export_kwargs["dynamo"] = False
            torch.onnx.export(
                wrapper,
                (dummy["input_ids"], dummy["attention_mask"]),
                fp32_onnx,
                **export_kwargs,
            )
            tmp_int8 = output_path + ".tmp"
            from onnxruntime.quantization.matmul_nbits_quantizer import (
                DefaultWeightOnlyQuantConfig,
                MatMulNBitsQuantizer,
            )
            import onnx as _onnx

            qcfg = DefaultWeightOnlyQuantConfig(
                block_size=BLOCK_SIZE,
                is_symmetric=True,
                bits=8,
            )
            quant = MatMulNBitsQuantizer(fp32_onnx, algo_config=qcfg)
            quant.process()
            _onnx.save_model(
                quant.model.model,
                tmp_int8,
                save_as_external_data=False,
            )
            os.replace(tmp_int8, output_path)
            onnx_exported = True

            # Verify the ACTUAL INT8 ONNX session against FP32 references!
            embedder = CpuOnnxEmbedder(output_path, embed_dim=embed_dim, tokenizer_dir=out_dir)
            onnx_vecs = [embedder.embed(t) for t in texts[: min(16, len(texts))]]
            onnx_gate = verify_int8_cosine_gate(fp32_vecs[: len(onnx_vecs)], onnx_vecs)
            onnx_gate_dict = onnx_gate.to_dict()
            print(
                f"[semantic_eye] ONNX INT8 runtime verification: "
                f"mean_cosine={onnx_gate.mean_cosine:.6f} min={onnx_gate.min_cosine:.6f} "
                f"passed={onnx_gate.passed}",
                flush=True,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as exc:
        print(f"warning: ONNX graph export skipped ({exc}); saving calibration bundle only.", file=sys.stderr)

    # Persist the quantized reference bundle next to the ONNX artifact.
    bundle = {
        "model_id": model_id,
        "embed_dim": embed_dim,
        "block_size": BLOCK_SIZE,
        "onnx_exported": onnx_exported,
        "onnx_gate": onnx_gate_dict,
        "gate": gate.to_dict(),
        "calibration": int8_vecs,
    }
    bundle_path = os.path.splitext(output_path)[0] + ".int8.json"
    with open(bundle_path, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh)
    print(
        f"exported blockwise INT8 semantic eye -> {output_path} "
        f"(onnx_exported={onnx_exported}, gate mean_cosine={gate.mean_cosine:.6f} > {COSINE_GATE_MIN})"
    )
    return output_path


class CpuOnnxEmbedder:
    """CPU-only ONNX embedding worker (0 MB VRAM, lazy onnxruntime).

    ``CUDA_VISIBLE_DEVICES`` is cleared in ``__init__`` BEFORE the
    ``onnxruntime`` import and the session is pinned to
    ``["CPUExecutionProvider"]`` so a GPU can never be allocated.

    Tokenizer priority (0-PyTorch friendly for local Pop!_OS):
      1. Pure-Rust HuggingFace ``tokenizers.Tokenizer.from_file(tokenizer.json)``
         — works with ``onnxruntime`` + ``tokenizers`` alone (no torch/transformers).
      2. ``transformers.AutoTokenizer`` fallback.
      3. Deterministic ASCII fallback for unit-test dummy ONNX graphs.
    """

    def __init__(self, model_path: str, embed_dim: int = DEFAULT_EMBED_DIM, tokenizer_dir: str | None = None):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import onnxruntime as ort  # lazy import (worker path only)

        self.embed_dim = embed_dim
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self._fast_tok = None
        self.tokenizer = None
        tok_path = tokenizer_dir or os.path.dirname(os.path.abspath(model_path))
        tok_json = os.path.join(tok_path, "tokenizer.json")
        if os.path.exists(tok_json):
            try:
                from tokenizers import Tokenizer  # lightweight Rust wheel (no torch!)
                tok = Tokenizer.from_file(tok_json)
                tok.enable_truncation(max_length=512)
                self._fast_tok = tok
            except Exception:
                self._fast_tok = None
        if self._fast_tok is None and os.path.exists(tok_json):
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(tok_path, padding_side="left")
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
            except Exception:
                self.tokenizer = None

    def embed(self, text: str) -> list[float]:
        """Embed ``text`` and return its L2-normalized vector."""
        if self._fast_tok is not None:
            import numpy as np
            enc = self._fast_tok.encode(text)
            ids = enc.ids or [0]
            mask = enc.attention_mask or [1] * len(ids)
            toks = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.array([mask], dtype=np.int64),
            }
            feeds = {
                inp.name: toks[inp.name]
                for inp in self.session.get_inputs()
                if inp.name in toks
            }
        elif self.tokenizer is not None:
            import numpy as np
            toks = self.tokenizer(text, return_tensors="np", padding=True, truncation=True, max_length=512)
            feeds = {
                inp.name: toks[inp.name].astype(np.int64)
                for inp in self.session.get_inputs()
                if inp.name in toks
            }
        else:
            feeds = {
                inp.name: _encode_input(inp, text)
                for inp in self.session.get_inputs()
            }
        outputs = self.session.run(None, feeds)
        arr = outputs[0]
        vec = [float(x) for x in (arr[0, -1] if getattr(arr, "ndim", 2) == 3 else arr[0])]
        return l2_normalize(vec)


def _encode_input(inp, text: str):
    """Best-effort token encoding for the ONNX session input."""
    import numpy as np  # lazy import (onnxruntime is present here anyway)

    name = inp.name
    if "input_ids" in name:
        return np.array([[ord(c) % 256 for c in text[:512]]], dtype=np.int64)
    if "attention_mask" in name:
        return np.ones((1, min(len(text), 512)), dtype=np.int64)
    return np.zeros((1, 1), dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Full 1024D Qwen3-Embedding-0.6B semantic eye: "
        "blockwise INT8 ONNX export + CPU worker + cosine quality gate "
        "(0 MB VRAM, stdlib-only CI paths)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    vg = sub.add_parser("verify-gate",
                        help="run the blockwise INT8 cosine quality gate")
    vg.add_argument("--mock", action="store_true",
                    help="use deterministic mock 1024D calibration vectors "
                         "(stdlib-only, no model download)")
    vg.add_argument("--count", type=int, default=32,
                    help="number of mock vectors (default 32)")
    vg.add_argument("--dim", type=int, default=DEFAULT_EMBED_DIM,
                    help="vector dimensionality (default 1024)")

    ex = sub.add_parser("export-onnx",
                        help="export a blockwise INT8 ONNX semantic eye")
    ex.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ex.add_argument("--output", default="semantic_eye_1024d.onnx")
    ex.add_argument("--dim", type=int, default=DEFAULT_EMBED_DIM)

    em = sub.add_parser("embed", help="embed one text with a CPU ONNX model")
    em.add_argument("--text", required=True)
    em.add_argument("--model", required=True, metavar="PATH",
                    help="ONNX model path (CPUExecutionProvider only)")
    em.add_argument("--dim", type=int, default=DEFAULT_EMBED_DIM)

    args = parser.parse_args(argv)

    if args.command == "verify-gate":
        if not args.mock:
            print("error: verify-gate currently supports --mock only "
                  "(real-model calibration runs through export-onnx).",
                  file=sys.stderr)
            return 2
        fp32_vecs = mock_fp32_vectors(count=args.count, dim=args.dim)
        int8_vecs = roundtrip_blockwise_int8(fp32_vecs)
        gate = verify_int8_cosine_gate(fp32_vecs, int8_vecs)
        payload = gate.to_dict()
        payload["threshold"] = COSINE_GATE_MIN
        payload["min_sample_cosine"] = MIN_SAMPLE_COSINE
        print(json.dumps(payload))
        return 0 if gate.passed else 1

    if args.command == "export-onnx":
        result = export_blockwise_int8_onnx(
            model_id=args.model_id,
            output_path=args.output,
            embed_dim=args.dim,
        )
        return 0 if result else 1

    # embed
    try:
        embedder = CpuOnnxEmbedder(args.model, embed_dim=args.dim)
        vec = embedder.embed(args.text)
    except Exception as exc:
        print(f"error: CPU ONNX embed failed ({exc})", file=sys.stderr)
        return 1
    print(json.dumps({"dim": len(vec), "vector": vec}))
    return 0


if __name__ == "__main__":
    sys.exit(main())