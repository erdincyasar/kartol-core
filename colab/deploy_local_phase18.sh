#!/usr/bin/env bash
# KARTOL-CC Phase 18.1 — One-Click Local Deployment & Readiness Gate (Pop!_OS)
# Target hardware: Ryzen 7 7735HS (AVX2), 48 GB DDR5 RAM, RTX 4060 8 GB (Qwen4-35B)
# Kartol runs strictly at 0 MB VRAM on CPU + 48 GB DDR5!
#
# Usage:
#   bash colab/deploy_local_phase18.sh <DOWNLOADED_DRIVE_OUT_DIR> [TARGET_STATE_DIR] [HNSW_LIMIT]
# Example:
#   bash colab/deploy_local_phase18.sh ~/Downloads/kartol_phase18_out
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SRC_DIR="${1:-}"
STATE_DIR="${2:-$HOME/.local/state/kartol/phase18}"
HNSW_LIMIT="${3:-0}"   # 0 = index ALL vectors from embeddings_1024d_int8.bin

if [[ -z "$SRC_DIR" || ! -d "$SRC_DIR" ]]; then
    echo "Usage: bash colab/deploy_local_phase18.sh <DOWNLOADED_DRIVE_OUT_DIR> [STATE_DIR] [HNSW_LIMIT]" >&2
    exit 1
fi

echo "=== [1/5] Building release Rust binaries (kartol-daemon, kartol-room, kartol-hnsw) ==="
cargo build --release --bins

echo "=== [2/5] Installing Colab Phase 18 artifacts into $STATE_DIR ==="
mkdir -p "$STATE_DIR"
[[ -f "$SRC_DIR/world_model/student_weights.bin" ]] && cp -u "$SRC_DIR/world_model/student_weights.bin" "$STATE_DIR/"
[[ -f "$SRC_DIR/critic/critic_weights.bin" ]]       && cp -u "$SRC_DIR/critic/critic_weights.bin" "$STATE_DIR/"
[[ -f "$SRC_DIR/critic/calibration_bins.bin" ]]     && cp -u "$SRC_DIR/critic/calibration_bins.bin" "$STATE_DIR/"
[[ -f "$SRC_DIR/embedding/embeddings_1024d_int8.bin" ]] && cp -u "$SRC_DIR/embedding/embeddings_1024d_int8.bin" "$STATE_DIR/"
[[ -f "$SRC_DIR/embedding/semantic_eye_1024d.onnx" ]] && cp -u "$SRC_DIR/embedding/semantic_eye_1024d.onnx" "$STATE_DIR/"
[[ -f "$SRC_DIR/embedding/tokenizer.json" ]]        && cp -u "$SRC_DIR/embedding/tokenizer.json" "$STATE_DIR/"
[[ -f "$SRC_DIR/embedding/tokenizer_config.json" ]] && cp -u "$SRC_DIR/embedding/tokenizer_config.json" "$STATE_DIR/"
[[ -d "$SRC_DIR/embedding/qwen3_embed_1024d_hf" ]]  && cp -ru "$SRC_DIR/embedding/qwen3_embed_1024d_hf" "$STATE_DIR/"
# Ensure tokenizer.json sits directly beside semantic_eye_1024d.onnx for 0-PyTorch local tokenizers!
if [[ ! -f "$STATE_DIR/tokenizer.json" && -f "$STATE_DIR/qwen3_embed_1024d_hf/tokenizer.json" ]]; then
    cp -u "$STATE_DIR/qwen3_embed_1024d_hf/tokenizer.json" "$STATE_DIR/tokenizer.json"
fi
for rpt in \
    "$SRC_DIR/embedding/embedding_eval_report.json" \
    "$SRC_DIR/world_model/world_model_distill_report.json" \
    "$SRC_DIR/critic/critic_eval_report.json"; do
    [[ -f "$rpt" ]] && cp -u "$rpt" "$STATE_DIR/"
done

# Locate matching knowledge.db (warn loudly if local DB looks smaller than the indexed corpus!)
KNOWLEDGE_DB="$HOME/.local/state/kartol/knowledge.db"
if [[ -f "$SRC_DIR/knowledge.db" ]]; then
    cp -u "$SRC_DIR/knowledge.db" "$STATE_DIR/knowledge.db"
    KNOWLEDGE_DB="$STATE_DIR/knowledge.db"
elif [[ -f "$STATE_DIR/knowledge.db" ]]; then
    KNOWLEDGE_DB="$STATE_DIR/knowledge.db"
fi
if [[ -f "$KNOWLEDGE_DB" ]]; then
    DB_MB=$(du -m "$KNOWLEDGE_DB" | awk '{print $1}')
    if [[ "$DB_MB" -lt 200 && -f "$STATE_DIR/embeddings_1024d_int8.bin" ]]; then
        echo "[WARN] $KNOWLEDGE_DB is only ${DB_MB} MiB — remember to download the matching 2.4 GiB knowledge.db from Drive (kartol_pro_v2_150m/knowledge.db) into $STATE_DIR/knowledge.db so HNSW chunk IDs match 1-to-1!"
    fi
fi

echo "=== [3/5] Building pure-Rust 1024D INT8 HNSW index (M=32, efC=256, 0 MB VRAM) ==="
VERIFY_ARGS=()
if [[ -f "$STATE_DIR/embeddings_1024d_int8.bin" ]]; then
    BUILD_ARGS=(build --in "$STATE_DIR/embeddings_1024d_int8.bin" --out "$STATE_DIR/knowledge_1024d.khnsw")
    if [[ "$HNSW_LIMIT" != "0" ]]; then
        BUILD_ARGS+=(--limit "$HNSW_LIMIT")
    fi
    ./target/release/kartol-hnsw "${BUILD_ARGS[@]}"
    VERIFY_ARGS+=(--index "$STATE_DIR/knowledge_1024d.khnsw")
else
    echo "[warn] embeddings_1024d_int8.bin not found in $SRC_DIR/embedding — skipping HNSW build."
fi

[[ -f "$STATE_DIR/student_weights.bin" ]]  && VERIFY_ARGS+=(--student "$STATE_DIR/student_weights.bin")
[[ -f "$STATE_DIR/critic_weights.bin" ]]   && VERIFY_ARGS+=(--critic "$STATE_DIR/critic_weights.bin")
[[ -f "$STATE_DIR/calibration_bins.bin" ]] && VERIFY_ARGS+=(--calib "$STATE_DIR/calibration_bins.bin")

echo "=== [4/5] Running Pure-Rust Local Readiness Gate (FNV-1a + Finite Check) ==="
./target/release/kartol-hnsw verify "${VERIFY_ARGS[@]}"

echo "=== [5/5] Ready! Launch Kartol-CC Phase 18 (0 MB VRAM, 1M synapses, 512D WM, 64x512D GW) ==="
echo ""
echo "# 1) Start Qwen4-35B-A3B on RTX 4060 8 GB (llama-server on 127.0.0.1:8080) as usual."
echo "# 2) Launch Kartol-CC Phase 18 daemon (0 MB VRAM on CPU + 48 GB DDR5):"
echo "KARTOL_KNOWLEDGE_DB=\"$KNOWLEDGE_DB\" \\"
echo "KARTOL_HNSW_INDEX=\"$STATE_DIR/knowledge_1024d.khnsw\" \\"
if [[ -f "$STATE_DIR/semantic_eye_1024d.onnx" ]]; then
    echo "KARTOL_EMBED_ONNX=\"$STATE_DIR/semantic_eye_1024d.onnx\" \\"
fi
cat <<EOF
./target/release/kartol-daemon \\
  --watch . \\
  --report-ms 1000 \\
  --checkpoint "$STATE_DIR/kartol.chk6" \\
  --checkpoint-secs 60 \\
  --resume \\
  --room \\
  --llm-endpoint 127.0.0.1:8080 \\
  --llm-model qwen4-35b-a3b \\
  --student-weights "$STATE_DIR/student_weights.bin" \\
  --critic-weights "$STATE_DIR/critic_weights.bin" \\
  --calibration-bins "$STATE_DIR/calibration_bins.bin" \\
  --episodic-db "$STATE_DIR/episodic_events.db"

# 3) Join room in a second terminal:
./target/release/kartol-room
EOF
