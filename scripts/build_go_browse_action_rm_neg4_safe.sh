#!/usr/bin/env bash
set -euo pipefail

SPLIT_DIR="${SPLIT_DIR:-/scratch/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42}"
OUTPUT_DIR="${OUTPUT_DIR:-/scratch/2026_04/shang/go-browse-wa-raw/action_rm_pairwise_neg4_safe_no_soft}"
AXTREE_FIELD="${AXTREE_FIELD:-obs}"
INCLUDE_NEXT_STATES="${INCLUDE_NEXT_STATES:-}"

ARGS=()
if [ -n "${INCLUDE_NEXT_STATES}" ]; then
  ARGS+=(--include_next_states)
fi

python3 scripts/build_go_browse_action_rm_dataset.py \
  --train_input "${SPLIT_DIR}/train_pairwise.jsonl" \
  --eval_input "${SPLIT_DIR}/val_pairwise.jsonl" \
  --output_dir "${OUTPUT_DIR}" \
  --axtree_field "${AXTREE_FIELD}" \
  "${ARGS[@]}"
