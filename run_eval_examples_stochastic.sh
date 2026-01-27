#!/usr/bin/env bash
set -e

# =========================
# Fixed configuration
# =========================
CUDA_DEVICE=0
DATASET_NAME="vispr"
DATASET_PATH="data/vispr/images"
MODEL_NAME="qwen"
MODEL_PATH="Qwen/Qwen3-VL-4B-Instruct-VISPR"

# =========================
# Experiment settings
# =========================
SEEDS=(40 41 42 43 44)
DECODING_MODE="stochastic"   # temperature=0.7 is enforced in python

echo "[INFO] Running stochastic experiments"
echo "Seeds: ${SEEDS[*]}"
echo "CUDA: $CUDA_DEVICE"
echo

for SEED in "${SEEDS[@]}"; do
  echo "=== seed=$SEED ==="

  CUDA_VISIBLE_DEVICES=$CUDA_DEVICE \
  python -m scripts.run_privacy_analysis_experiment \
      --dataset_name "$DATASET_NAME" \
      --dataset_path "$DATASET_PATH" \
      --model_name "$MODEL_NAME" \
      --model_path "$MODEL_PATH" \
      --decoding_mode "$DECODING_MODE" \
      --seed "$SEED"

done

echo
echo "[DONE] Results saved under $OUTPUT_FOLDER/$DATASET_NAME/${MODEL_NAME}_seed*"