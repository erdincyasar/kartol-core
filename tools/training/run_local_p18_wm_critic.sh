#!/usr/bin/env bash
# KARTOL-CC Phase 18 — Local Pop!_OS RTX 4060 8 GB Runner (0 Colab CU)
# Trains Eğitim 2 (128M World Model Teacher -> KWMST01 student_weights.bin)
# and Eğitim 3 (16M Reward Critic -> KCRIT01 + KCALB01) locally.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DATA_DIR="${1:-${DATA_DIR:-$HOME/.local/state/kartol/p18_data}}"
OUT_DIR="${2:-${OUT_DIR:-$HOME/.local/state/kartol/p18_out}}"
SPLIT_DIR="$OUT_DIR/splits"

echo "=== [KARTOL Phase 18 — Local RTX 4060 Runner] ==="
echo "DATA_DIR = $DATA_DIR"
echo "OUT_DIR  = $OUT_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "GPU: CPU fallback"

mkdir -p "$SPLIT_DIR" "$OUT_DIR/world_model" "$OUT_DIR/critic" \
    "$OUT_DIR/ckpt_wm" "$OUT_DIR/ckpt_critic"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ ! -f "$SPLIT_DIR/split_manifest.json" ]]; then
    if [[ ! -f "$DATA_DIR/train_events.jsonl" ]]; then
        echo "error: $DATA_DIR/train_events.jsonl not found" >&2
        exit 1
    fi
    SPLIT_ARGS=(--events "$DATA_DIR/train_events.jsonl" --out-dir "$SPLIT_DIR")
    if [[ -f "$DATA_DIR/knowledge.db" ]]; then
        SPLIT_ARGS+=(--db "$DATA_DIR/knowledge.db")
    fi
    echo "=== [1/3] Running split_dataset.py ==="
    python3 -u tools/training/split_dataset.py "${SPLIT_ARGS[@]}"
else
    echo "=== [1/3] split_manifest.json already present — skipping ==="
fi

echo "=== [2/3] Training 128M World Model Teacher -> student_weights.bin (KWMST01) ==="
python3 -u tools/training/train_world_model_distill.py \
    --manifest "$SPLIT_DIR/split_manifest.json" \
    --out-dir "$OUT_DIR/world_model" \
    --teacher-size 128m \
    --epochs 5 \
    --batch-size 128 \
    --checkpoint-dir "$OUT_DIR/ckpt_wm" \
    --resume

echo "=== [3/3] Training 16M Reward Critic & Calibration (KCRIT01 + KCALB01) ==="
python3 -u tools/training/train_reward_critic.py \
    --manifest "$SPLIT_DIR/split_manifest.json" \
    --out-dir "$OUT_DIR/critic" \
    --epochs 5 \
    --batch-size 256 \
    --checkpoint-dir "$OUT_DIR/ckpt_critic" \
    --resume

echo "=== Local Phase 18 Artifacts & Sizes ==="
ls -lh "$OUT_DIR/world_model/student_weights.bin" \
       "$OUT_DIR/critic/critic_weights.bin" \
       "$OUT_DIR/critic/calibration_bins.bin"
