#!/usr/bin/env bash
# KARTOL-CC Phase 18 — Full Maximized Single-Shot A100 80 GB Colab Pro Pipeline
# Designed to finish ALL 3 maximized trainings + FULL knowledge.db 1024D encoding
# in ONE shot (~1.1–1.7 hours, ~15–24 Compute Units out of your 200 CU budget!):
#   Stage 0: Shared leakage-free split (split_dataset.py, cached to Drive)
#   Stage 1A: Qwen3-Embedding-0.6B full 1024D contrastive (bf16 + SDPA, batch=128,
#             4500 steps = 576K triplets, 5% warmup + cosine LR, Recall@1 eval)
#   Stage 1B: Full knowledge.db 1024D INT8 pack encoding (GPU-vectorized blockwise
#             INT8 + C-speed FNV-1a -> KEMB1024) + CPU INT8 ONNX semantic eye export
#   Stage 2: True multi-step 128M 2-layer GRU World Model Teacher (seq_len=16,
#            stride=4, single-pass fp16 cache + per-epoch shuffle) -> Rust Student (KWMST01)
#   Stage 3: 16M ResidualCritic ALIGNED to Stage 2's live Rust WorldModel 512D latent
#            manifold -> Rust RewardCriticHead + disjoint 16-bin calibration (KCRIT01 + KCALB01)
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/erdincyasar/kartol-core.git}"
AUTO_UNASSIGN="${AUTO_UNASSIGN:-1}"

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
if [[ -d "$SCRIPT_DIR/../.git" ]]; then
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
    REPO_ROOT="${REPO_ROOT:-/content/kartol-core}"
    if [[ ! -d "$REPO_ROOT/.git" ]]; then
        echo "=== [0/6] Cloning $REPO_URL -> $REPO_ROOT ==="
        git clone "$REPO_URL" "$REPO_ROOT"
    fi
fi
cd "$REPO_ROOT"

echo "=== [0/6] Pulling latest origin/main from $REPO_URL ==="
git remote set-url origin "$REPO_URL" || true
git fetch origin main
git reset --hard origin/main
git log -1 --oneline

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/kartol_pro_v2_150m}"
DRIVE_OUT_DIR="${DRIVE_OUT_DIR:-/content/drive/MyDrive/kartol_phase18_out}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/p18_data}"
LOCAL_SPLIT_DIR="${LOCAL_SPLIT_DIR:-/content/p18_splits}"
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-/content/p18_out}"

# Maximized A100 40/80 GB single-shot hyperparameters (~1.5–2.0h total, ~15–20 CU):
# batch=192 x 1450 steps = 278,400 triplets (~100% full pass over all 550K train rows,
# 384 InfoNCE candidates/query) at max_len=256 (~3x faster; RoPE indexes DB at full 512!).
EMBED_EPOCHS="${EMBED_EPOCHS:-2}"
EMBED_BATCH="${EMBED_BATCH:-192}"
EMBED_MAX_LEN="${EMBED_MAX_LEN:-256}"
EMBED_MAX_STEPS="${EMBED_MAX_STEPS:-1450}"
EMBED_INDEX_LIMIT="${EMBED_INDEX_LIMIT:-0}"   # 0 = ALL chunks in knowledge.db!
WM_EPOCHS="${WM_EPOCHS:-8}"
WM_BATCH="${WM_BATCH:-128}"
WM_SEQ_LEN="${WM_SEQ_LEN:-16}"
WM_MAX_BATCHES="${WM_MAX_BATCHES:-2500}"
CRITIC_EPOCHS="${CRITIC_EPOCHS:-8}"
CRITIC_BATCH="${CRITIC_BATCH:-256}"
CRITIC_MAX_BATCHES="${CRITIC_MAX_BATCHES:-2500}"

echo "=== [KARTOL Phase 18 — MAXIMIZED A100 80 GB] Hardware Check ==="
nvidia-smi || true
echo "CPU cores: $(nproc)"
df -h /content || true

echo "=== [1/6] Installing Python ML dependencies (+ orjson fast JSONL) ==="
pip install -q transformers accelerate datasets sentence-transformers tiktoken orjson
pip install -q onnx onnxruntime onnxscript || echo "[warn] optional onnx/onnxruntime wheel unavailable on this Python; continuing with PyTorch + KEMB1024."

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN
    echo "HF_TOKEN detected and preserved."
fi

echo "=== [2/6] Staging corpus from Drive -> local NVMe SSD ==="
mkdir -p "$LOCAL_DATA_DIR" "$LOCAL_SPLIT_DIR" "$LOCAL_OUT_DIR" \
    "$DRIVE_OUT_DIR/embedding" "$DRIVE_OUT_DIR/world_model" "$DRIVE_OUT_DIR/critic" \
    "$DRIVE_OUT_DIR/ckpt_embed" "$DRIVE_OUT_DIR/ckpt_wm" "$DRIVE_OUT_DIR/ckpt_critic"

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
ls -lh "$LOCAL_DATA_DIR"

echo "=== [3/6] Shared leakage-free train/val/test split ==="
if [[ ! -f "$LOCAL_SPLIT_DIR/split_manifest.json" ]]; then
    if [[ -f "$DRIVE_OUT_DIR/split_manifest.json" && -f "$DRIVE_OUT_DIR/train.jsonl" ]]; then
        echo "Restoring existing split from Drive..."
        cp -u "$DRIVE_OUT_DIR/split_manifest.json" "$LOCAL_SPLIT_DIR/"
        cp -u "$DRIVE_OUT_DIR/train.jsonl" "$LOCAL_SPLIT_DIR/"
        [[ -f "$DRIVE_OUT_DIR/val.jsonl" ]] && cp -u "$DRIVE_OUT_DIR/val.jsonl" "$LOCAL_SPLIT_DIR/"
        [[ -f "$DRIVE_OUT_DIR/test.jsonl" ]] && cp -u "$DRIVE_OUT_DIR/test.jsonl" "$LOCAL_SPLIT_DIR/"
    else
        SPLIT_ARGS=(--events "$LOCAL_DATA_DIR/train_events.jsonl" --out-dir "$LOCAL_SPLIT_DIR")
        if [[ -f "$LOCAL_DATA_DIR/knowledge.db" ]]; then
            SPLIT_ARGS+=(--db "$LOCAL_DATA_DIR/knowledge.db")
        fi
        python3 -u tools/training/split_dataset.py "${SPLIT_ARGS[@]}"
        cp -u "$LOCAL_SPLIT_DIR/split_manifest.json" "$DRIVE_OUT_DIR/split_manifest.json"
    fi
else
    echo "split_manifest.json already present — skipping split."
fi

echo "=== [4/6] Eğitim 1: Qwen3-Embedding-0.6B full 1024D (batch=$EMBED_BATCH, steps=$EMBED_MAX_STEPS) + Full DB Indexing ==="
EMBED_EXTRA_ARGS=()
if [[ -f "$LOCAL_DATA_DIR/knowledge.db" ]]; then
    EMBED_EXTRA_ARGS+=(--index-db "$LOCAL_DATA_DIR/knowledge.db" --index-limit "$EMBED_INDEX_LIMIT")
fi
python3 -u tools/training/train_embedding_qwen3.py \
    --manifest "$LOCAL_SPLIT_DIR/split_manifest.json" \
    --out-dir "$LOCAL_OUT_DIR/embedding" \
    --epochs "$EMBED_EPOCHS" \
    --batch-size "$EMBED_BATCH" \
    --max-len "$EMBED_MAX_LEN" \
    --max-steps "$EMBED_MAX_STEPS" \
    --save-every-steps 250 \
    --checkpoint-dir "$DRIVE_OUT_DIR/ckpt_embed" \
    --resume \
    "${EMBED_EXTRA_ARGS[@]}"
cp -ru "$LOCAL_OUT_DIR/embedding/"* "$DRIVE_OUT_DIR/embedding/"
sync || true

echo "=== [5/6] Eğitim 2: 128M 2-Layer GRU World Model Teacher (seq=$WM_SEQ_LEN) -> Rust Student (KWMST01) ==="
python3 -u tools/training/train_world_model_distill.py \
    --manifest "$LOCAL_SPLIT_DIR/split_manifest.json" \
    --out-dir "$LOCAL_OUT_DIR/world_model" \
    --teacher-size 128m \
    --epochs "$WM_EPOCHS" \
    --batch-size "$WM_BATCH" \
    --seq-len "$WM_SEQ_LEN" \
    --max-batches "$WM_MAX_BATCHES" \
    --checkpoint-dir "$DRIVE_OUT_DIR/ckpt_wm" \
    --resume
cp -ru "$LOCAL_OUT_DIR/world_model/"* "$DRIVE_OUT_DIR/world_model/"
sync || true

echo "=== [6/6] Eğitim 3: 16M ResidualCritic ALIGNED to WorldModel 512D Latents (KCRIT01 + KCALB01) ==="
CRITIC_EXTRA_ARGS=()
if [[ -f "$LOCAL_OUT_DIR/world_model/student_weights.bin" ]]; then
    CRITIC_EXTRA_ARGS+=(--student-weights "$LOCAL_OUT_DIR/world_model/student_weights.bin")
elif [[ -f "$DRIVE_OUT_DIR/world_model/student_weights.bin" ]]; then
    CRITIC_EXTRA_ARGS+=(--student-weights "$DRIVE_OUT_DIR/world_model/student_weights.bin")
fi
python3 -u tools/training/train_reward_critic.py \
    --manifest "$LOCAL_SPLIT_DIR/split_manifest.json" \
    --out-dir "$LOCAL_OUT_DIR/critic" \
    --epochs "$CRITIC_EPOCHS" \
    --batch-size "$CRITIC_BATCH" \
    --max-batches "$CRITIC_MAX_BATCHES" \
    --checkpoint-dir "$DRIVE_OUT_DIR/ckpt_critic" \
    --resume \
    "${CRITIC_EXTRA_ARGS[@]}"
cp -ru "$LOCAL_OUT_DIR/critic/"* "$DRIVE_OUT_DIR/critic/"
sync || true

echo "=== Phase 18 MAXIMIZED A100 Artifacts Synced to Drive ==="
ls -lh "$DRIVE_OUT_DIR/embedding" "$DRIVE_OUT_DIR/world_model" "$DRIVE_OUT_DIR/critic"
