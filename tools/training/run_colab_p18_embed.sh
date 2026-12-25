#!/usr/bin/env bash
# KARTOL-CC Phase 18 — One-Click Colab Pro A100 80 GB Embedding Runner
# Trains Qwen3-Embedding-0.6B at full 1024D with true InfoNCE hard negatives,
# verifies blockwise INT8 cosine > 0.99, and syncs outputs to Google Drive.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/kartol_pro_v2_150m}"
DRIVE_OUT_DIR="${DRIVE_OUT_DIR:-/content/drive/MyDrive/kartol_phase18_out}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/p18_data}"
LOCAL_SPLIT_DIR="${LOCAL_SPLIT_DIR:-/content/p18_splits}"
LOCAL_EMBED_OUT="${LOCAL_EMBED_OUT:-/content/p18_out/embedding}"

echo "=== [KARTOL Phase 18 — Colab A100 Embedding] Hardware Info ==="
nvidia-smi || true
echo "CPU cores: $(nproc)"

echo "=== [1/4] Installing required Python packages ==="
pip install -q --upgrade \
    transformers accelerate onnx onnxruntime datasets sentence-transformers tiktoken

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN
    echo "HF_TOKEN preserved."
fi

echo "=== [2/4] Copying dataset from Google Drive to local SSD ==="
mkdir -p "$LOCAL_DATA_DIR" "$LOCAL_SPLIT_DIR" "$LOCAL_EMBED_OUT" \
    "$DRIVE_OUT_DIR/embedding" "$DRIVE_OUT_DIR/ckpt_embed"

cp -u "$DRIVE_DATA_DIR/train_events.jsonl" "$LOCAL_DATA_DIR/train_events.jsonl"
if [[ -f "$DRIVE_DATA_DIR/knowledge.db" ]]; then
    cp -u "$DRIVE_DATA_DIR/knowledge.db" "$LOCAL_DATA_DIR/knowledge.db"
fi

echo "=== [3/4] Generating shared leakage-free split (if missing) ==="
if [[ ! -f "$LOCAL_SPLIT_DIR/split_manifest.json" ]]; then
    SPLIT_ARGS=(--events "$LOCAL_DATA_DIR/train_events.jsonl" --out-dir "$LOCAL_SPLIT_DIR")
    if [[ -f "$LOCAL_DATA_DIR/knowledge.db" ]]; then
        SPLIT_ARGS+=(--db "$LOCAL_DATA_DIR/knowledge.db")
    fi
    python3 -u tools/training/split_dataset.py "${SPLIT_ARGS[@]}"
    cp -u "$LOCAL_SPLIT_DIR/split_manifest.json" "$DRIVE_OUT_DIR/split_manifest.json"
else
    echo "split_manifest.json already exists — skipping split."
fi

echo "=== [4/4] Training Qwen3-Embedding-0.6B (1024D) ==="
python3 -u tools/training/train_embedding_qwen3.py \
    --manifest "$LOCAL_SPLIT_DIR/split_manifest.json" \
    --out-dir "$LOCAL_EMBED_OUT" \
    --epochs 1 \
    --batch-size 64 \
    --max-len 512 \
    --checkpoint-dir "$DRIVE_OUT_DIR/ckpt_embed" \
    --resume

cp -ru "$LOCAL_EMBED_OUT/"* "$DRIVE_OUT_DIR/embedding/"
echo "=== Output Summary ($DRIVE_OUT_DIR/embedding) ==="
ls -lh "$DRIVE_OUT_DIR/embedding"
