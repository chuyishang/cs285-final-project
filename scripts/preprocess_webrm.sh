#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./reward_model/web_rm_preprocessing.py"

INPUT_DIR="webrm/data"
OUTPUT_DIR="reward_model/webrm_rl"

NUM_PROC="${NUM_PROC:-4}"
VAL_SPLIT="${VAL_SPLIT:-0.05}"

# ----------------------------
# Dependency setup
# ----------------------------
echo "Verifying dependencies..."

pip install -q \
  "datasets>=2.18.0"

# ----------------------------
# Run
# ----------------------------
echo "INPUT_DIR=${INPUT_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "NUM_PROC=${NUM_PROC}"
echo "VAL_SPLIT=${VAL_SPLIT}"

python "${SCRIPT}" \
  --input_dir  "${INPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_proc   "${NUM_PROC}" \
  --val_split  "${VAL_SPLIT}"
