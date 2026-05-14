# Agent Notes

## Dataset Terminology

- Use `sample` for one JSONL line: a single decision point with one gold candidate and multiple negative candidates.
- Use `trajectory` for one full `task_id`: the complete multi-step goal that can produce multiple samples.
- Avoid calling samples "rows" or trajectories "tasks" when discussing the grouped graph dataset.

## Experiment Logging

- For training experiments in this repo, report metrics to Weights & Biases when requested or when launching deadline experiment runs. The user explicitly authorized W&B logging on 2026-05-12 because the experiment logs are needed.

## Paper Notation

- In paper/method writing, use \(I\) for the task instruction or user goal. If algorithm sketches use \(g\), treat it as an alias for \(I\), not a separate variable.
- The model context at step \(t\) is \((I, h_t, s_t)\): instruction, interaction history, and current web state.
- The world model generates predicted next-state representations \(\hat z_{t+1}\), not ground-truth states \(\hat s_{t+1}\). The notation should preserve the distinction between true web states \(s_t, s_{t+1}\) and textual/latent predicted representations \(z_{t+1}, \hat z_{t+1}\).
- For reward-model/action-ranking writing, positives and negatives denote action quality only in the PRM/ranking stage. In world-model matching, queried and alternative transitions are contrastive next-state matches, not necessarily good or bad actions.

## Dataset Generation Scripts

- Code lives in `/home/shang/VLAWebAgents/scripts`; raw data and generated artifacts live under `/scratch/current/shang/go-browse-wa-raw`.
- `scripts/go_browse_paths.py`: shared path defaults for raw Go-Browse parquet input and generated output directories. It reads `GO_BROWSE_RAW_DIR`, defaulting to `/scratch/current/shang/go-browse-wa-raw`.
- `scripts/build_go_browse_preference_trees.py`: first generation step. Reads raw parquet rollouts from `$GO_BROWSE_RAW_DIR/data`, groups trajectories by domain and goal, builds state graphs from URL plus accessibility trees, extracts gold paths, classifies local negative actions, and writes per-domain preference-tree JSONL files plus screenshots and `dataset_summary.json`.
- `scripts/convert_to_grouped_graph.py`: second generation step. Reads preference-tree JSONLs and converts them into grouped decision-point samples with one gold next-state candidate and exactly four negative candidates when run with `--negatives_per_step 4`. With `--safe_noise_dedupe`, it applies the latest safe-noise canonicalization before negative dedupe. It also writes the pairwise-expanded `grouped_graph_pairwise_dataset.jsonl` used for 2-choice preference learning.
- `scripts/split_grouped_graph_dataset.py`: final generation step. Splits grouped and pairwise JSONL files by `task_id` so all samples from a trajectory stay together, writes train/val JSONL files, task-id lists, `split_manifest.json`, and `split_stats.json`. The latest safe-noise dataset reused task IDs from the relative-time dedup split.
- `scripts/view_preference_trees.py`: inspection/debugging server for generated preference trees. It is not required to build the final JSONL files, but is useful for checking gold paths, candidate next states, screenshots, and accessibility-tree snippets.

## Legacy Min3/Max8 Grouped Dataset

- Source dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_min3_max8/grouped_graph_dataset.jsonl`
- Split directory: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_min3_max8/splits/task_80_20_seed42`
- Train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_min3_max8/splits/task_80_20_seed42/train.jsonl`
- Val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_min3_max8/splits/task_80_20_seed42/val.jsonl`

## Exact-4 + Pairwise Grouped Dataset

- Grouped exact-4 dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/grouped_graph_dataset.jsonl`
- Pairwise-expanded dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/grouped_graph_pairwise_dataset.jsonl`
- Stats file: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/grouped_conversion_stats.json`
- Training format to use for 2-choice preference learning: the pairwise files only, especially `train_pairwise.jsonl` and `val_pairwise.jsonl` for split training/eval.
- Grouped exact-4 counts: 7,730 grouped samples from 2,839 trajectories; every grouped sample has 5 candidates: 1 gold candidate and 4 negative candidates. This grouped file is retained as an intermediate/source artifact, not the 2-choice pairwise training format.
- Pairwise counts: 30,920 pairwise samples; each pairwise sample stores choices only in `candidates: {"gold": ..., "negative": ...}`. The gold choice is implicitly the correct label; there are no redundant top-level `correct_label`, action, next-state, type/source, `gold`, `negative`, `positive`, or `correct_index` fields.
- Soft negatives use `action: null` and `soft_negative: true`; current exact-4 generation has 16,850 soft negatives and 0 duplicate-fill negatives.
- Accessibility trees were regenerated with full stored observations using `scripts/build_go_browse_preference_trees.py --obs_snippet_len 0` on 2026-04-30. Generated samples now carry both `obs` from raw `axtree_txt` and `obs_visible` from `axtree_visible_only_txt`; candidates similarly carry `next_obs` and `next_obs_visible`. State IDs remain based on URL plus visible accessibility tree, with raw tree used for stored model input so hidden/offscreen action targets are available.
- Dual-tree validation stats: pairwise `current_state.obs` raw p50 9,225 chars, p95 44,833, max 345,962, with 17,364 samples over 8,000 chars; pairwise `current_state.obs_visible` p50 7,008, p95 22,928, max 194,982, with 12,492 samples over 8,000 chars.
- Exact-4 split directory: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/splits/task_80_20_seed42`
- Exact-4 grouped train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/splits/task_80_20_seed42/train.jsonl`
- Exact-4 grouped val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/splits/task_80_20_seed42/val.jsonl`
- Exact-4 pairwise train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/splits/task_80_20_seed42/train_pairwise.jsonl`
- Exact-4 pairwise val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise/splits/task_80_20_seed42/val_pairwise.jsonl`
- Exact-4 split counts: train has 6,175 grouped samples and 24,700 pairwise samples from 2,271 trajectories; val has 1,555 grouped samples and 6,220 pairwise samples from 568 trajectories.

## Relative-Time Normalized + Deduped Exact-4 Pairwise Dataset

- Preference trees: `/scratch/current/shang/go-browse-wa-raw/preference_trees_rel_time_norm`
- Grouped dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/grouped_graph_dataset.jsonl`
- Pairwise-expanded dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/grouped_graph_pairwise_dataset.jsonl`
- Split directory: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/splits/task_80_20_seed42`
- Pairwise train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/splits/task_80_20_seed42/train_pairwise.jsonl`
- Pairwise val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/splits/task_80_20_seed42/val_pairwise.jsonl`
- This dataset normalizes relative timestamps like `27 minutes ago` before state hashing and dedupes negatives by exact `next_state` plus canonical next-state key during grouped conversion.
- Validation after regeneration: 7,730 grouped samples from 2,839 trajectories; every grouped sample has 5 candidates and 4 negatives; 30,920 pairwise samples; zero duplicate negative canonical states; zero negatives with the same canonical state as gold.
- Split counts: train has 6,190 grouped samples and 24,760 pairwise samples from 2,271 trajectories; val has 1,540 grouped samples and 6,160 pairwise samples from 568 trajectories.
- Split was regenerated with seed `42` rather than reusing old task ID lists, because relative-time normalization can change state IDs and therefore `task_id`s.

## Safe-Noise Deduped Exact-4 Pairwise Dataset

- Converter option: run `scripts/convert_to_grouped_graph.py` with `--safe_noise_dedupe` to enable additional dedupe normalization. Without this flag, the converter keeps the prior node-id plus relative-time dedupe behavior.
- Safe noise rules enabled by `--safe_noise_dedupe`: normalize GitLab tooltip ids like `__bv_tooltip_123__`, remove `busy=1` loading flags, and normalize volatile shopping URL tokens such as `/uenc/...`, `_=` timestamps, `force_new_section_timestamp`, and `feed_token`. Do not normalize `focused`, `expanded`, checked/selected state, form values, combobox values, or generic numeric counts.
- Preference trees: `/scratch/current/shang/go-browse-wa-raw/preference_trees_rel_time_norm`
- Grouped dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/grouped_graph_dataset.jsonl`
- Pairwise-expanded dataset: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/grouped_graph_pairwise_dataset.jsonl`
- Stats file: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/grouped_conversion_stats.json`
- Split directory: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42`
- Grouped train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train.jsonl`
- Grouped val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl`
- Pairwise train split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train_pairwise.jsonl`
- Pairwise val split: `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val_pairwise.jsonl`
- Counts: 7,730 grouped samples from 2,839 trajectories; 30,920 pairwise samples; every grouped sample has 5 candidates with 1 gold and 4 negatives; pairwise samples use only `candidates: {"gold": ..., "negative": ...}` for the choices.
- Negative counts: 16,190 soft negatives, 14,108 easy negatives, 356 hard negatives, 266 detour negatives, and 0 duplicate-fill negatives.
- Validation after generation: zero duplicate normalized negative keys within a sample, zero negatives with the same normalized key as gold, and zero negatives with the same normalized key as current state under the safe-noise dedupe key.
- Split counts: train has 6,190 grouped samples and 24,760 pairwise samples from 2,271 trajectories; val has 1,540 grouped samples and 6,160 pairwise samples from 568 trajectories.
- Split task IDs were reused from `/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_dedup/splits/task_80_20_seed42` because this variant does not change state IDs, gold paths, or trajectory IDs.
- This variant intentionally does not apply the soft-only near-duplicate guard, so numeric-count near duplicates such as GitLab `StaticText '5'` versus `StaticText '2'` can still remain as soft negatives.

## Split Semantics

- Splits are by `task_id`, so every sample from the same trajectory stays entirely in train or val.
- Current split is deterministic 80/20 with seed `42`, stratified by domain, trajectory length bucket, and average negatives bucket.
- Current split counts: train has 6,175 samples from 2,271 trajectories; val has 1,555 samples from 568 trajectories.
