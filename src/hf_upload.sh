REPO=chuyishang/go-browse-neg2-pairwise-rel-time-safe-dedup
SRC=/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg2_pairwise_rel_time_safe_dedup
SPLIT=$SRC/splits/task_80_20_seed42

hf upload "$REPO" "$SPLIT/train_pairwise.jsonl" data/train.jsonl \
  --repo-type dataset --private \
  --commit-message "Upload train split"

hf upload "$REPO" "$SPLIT/val_pairwise.jsonl" data/validation.jsonl \
  --repo-type dataset --private \
  --commit-message "Upload validation split"

hf upload "$REPO" "$SRC/grouped_conversion_stats.json" metadata/grouped_conversion_stats.json \
  --repo-type dataset \
  --commit-message "Upload conversion stats"

hf upload "$REPO" "$SPLIT/split_stats.json" metadata/split_stats.json \
  --repo-type dataset \
  --commit-message "Upload split stats"

hf upload "$REPO" "$SPLIT/split_manifest.json" metadata/split_manifest.json \
  --repo-type dataset \
  --commit-message "Upload split manifest"
