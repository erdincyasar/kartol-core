#!/usr/bin/env bash
# KARTOL-CC Phase 18 — One-Click Colab Pro A100 80 GB Embedding Runner
# Trains Qwen3-Embedding-0.6B at full 1024D with true InfoNCE hard negatives,
# verifies blockwise INT8 cosine > 0.99, and syncs outputs to Google Drive.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/erdincyasar/kartol-core.git}"
AUTO_UNASSIGN="${AUTO_UNASSIGN:-1}"

# Guaranteed cleanup & Colab hardware shutdown on ANY exit (success, error, Ctrl-C)
# so 0 idle Compute Units are ever burned.
cleanup_and_shutdown() {
    local exit_code=$?
    echo "=== [KARTOL] Flushing Drive buffers & releasing GPU/Colab hardware (exit=$exit_code) ==="
    sync || true
    if [[ "$AUTO_UNASSIGN" == "1" ]]; then
        python3 - <<'PY' || true
try:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    from google.colab import runtime
    print("[kartol] Calling google.colab.runtime.unassign() — shutting down A100 runtime now.")
    runtime.unassign()
except Exception as exc:
    print(f"[kartol] runtime.unassign() skipped/notice: {exc}")
PY
    fi
}
trap cleanup_and_shutdown EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/../../.git" ]]; then
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
else
    REPO_ROOT="${REPO_ROOT:-/content/kartol-core}"
    if [[ ! -d "$REPO_ROOT/.git" ]]; then
        echo "=== [0/4] Cloning $REPO_URL -> $REPO_ROOT ==="
        git clone "$REPO_URL" "$REPO_ROOT"
    fi
fi
cd "$REPO_ROOT"

echo "=== [0/4] Pulling latest origin/main from $REPO_URL ==="
git remote set-url origin "$REPO_URL" || true
git fetch origin main
git reset --hard origin/main
git log -1 --oneline

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/kartol_pro_v2_150m}"
DRIVE_OUT_DIR="${DRIVE_OUT_DIR:-/content/drive/MyDrive/kartol_phase18_out}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/p18_data}"
LOCAL_SPLIT_DIR="${LOCAL_SPLIT_DIR:-/content/p18_splits}"
LOCAL_EMBED_OUT="${LOCAL_EMBED_OUT:-/content/p18_out/embedding}"

echo "=== [KARTOL Phase 18 — Colab A100 Embedding] Hardware Info ==="
nvidia-smi || true
echo "CPU cores: $(nproc)"

echo "=== [1/4] Installing required Python packages ==="
pip install -q transformers accelerate datasets sentence-transformers tiktoken
pip install -q onnx onnxruntime || echo "[warn] optional onnx/onnxruntime wheel unavailable on this Python version; continuing with PyTorch + stdlib INT8 pack."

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

if [[ ! -f "$DRIVE_DATA_DIR/train_events.jsonl" ]]; then
    echo "[warn] $DRIVE_DATA_DIR/train_events.jsonl not found; searching /content/drive/MyDrive..."
    FOUND_EVENTS="$(find /content/drive/MyDrive -maxdepth 3 -name 'train_events.jsonl' -print -quit 2>/dev/null || true)"
    if [[ -n "$FOUND_EVENTS" ]]; then
        DRIVE_DATA_DIR="$(dirname "$FOUND_EVENTS")"
        echo "[info] Auto-detected DRIVE_DATA_DIR=$DRIVE_DATA_DIR"
    else
        echo "[error] train_events.jsonl not found anywhere under /content/drive/MyDrive (depth<=3)!" >&2
        ls -la /content/drive/MyDrive >&2 || true
        exit 1
    fi
fi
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
