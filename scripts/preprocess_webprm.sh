#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./reward_model/web_prm_preprocessing.py"

INPUT_DIR="webprm/data"
OUTPUT_DIR="reward_model/webprm_grpo"

NUM_PROC="${NUM_PROC:-4}"

# ----------------------------
# Dependency setup
# ----------------------------
echo "Verifying dependencies..."

pip install -q \
  "datasets>=2.18.0" \
  "pillow>=10.0.0"

# ----------------------------
# Run
# ----------------------------
echo "INPUT_DIR=${INPUT_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "NUM_PROC=${NUM_PROC}"

python "${SCRIPT}" \
  --input_dir  "${INPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}"
