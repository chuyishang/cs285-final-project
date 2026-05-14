# WebArbiter RL Pipeline Refactor Plan

## Overview

Switch from the WebShepherd/WebPRMCollection dataset + TRL/GRPO training pipeline to the
WebArbiter dataset + verl PPO pipeline. The canonical verl integration lives under
`reward_model/verl/` and drives all of the required schema and naming decisions below.

---

## 1. Dataset Preprocessing (`reward_model/web_prm_preprocessing.py`)

### 1a. Rename the file

```
reward_model/web_prm_preprocessing.py → reward_model/web_arbiter_preprocessing.py
```

Update every reference in scripts and imports accordingly.

### 1b. Change dataset source

| Before | After |
|--------|-------|
| `WebShepherd/WebPRMCollection` parquet files | WebArbiter dataset parquet files |
| Input flag `--input_dir` points to `webprm/data` | Input flag `--input_dir` points to `webarbiter/data` |

Adjust the `load_dataset("parquet", ...)` call and all documentation strings to refer to
WebArbiter.

### 1c. Change output schema to match `WebArbiterDataset`

`reward_model/verl/utils/dataset/rl_dataset.py` (`WebArbiterDataset._read_files_and_tokenize`)
reads exactly two columns from the output parquet:

| Column | Type | Description |
|--------|------|-------------|
| `context_messages` | `list[dict]` | Full chat conversation — `[{"role": ..., "content": ...}, ...]` |
| `winner` | `str` | `"response_1"` or `"response_2"` |

**Remove** the following columns that the old pipeline produced (they are not read by verl):
`image`, `correct_answer` (A/B), `ground_truth`, `task_id`, `step_id`, `pair_index`.

**Add** the two required columns:

- `context_messages` — the full prompt built by `build_prompt()`, stored as a plain Python
  list of message dicts (no image bytes; see §1e).
- `winner` — replaces the old `correct_answer` field; must be the string literal
  `"response_1"` or `"response_2"` (not `"A"` / `"B"`), because the reward function in
  `reward_model/verl/utils/reward_score/lm_as_judge.py` matches on these exact strings.

### 1d. Update answer labels throughout

The randomised assignment logic in `explode_row()` currently sets:

```python
option_a, option_b, correct_answer = chosen, rejected_item, "A"
# or
option_a, option_b, correct_answer = rejected_item, chosen, "B"
```

Change to:

```python
option_a, option_b, winner = chosen, rejected_item, "response_1"
# or
option_a, option_b, winner = rejected_item, chosen, "response_2"
```

Emit `winner` in the output dict instead of `correct_answer`.

### 1e. Remove image handling / update multimodal flag

`WebArbiterDataset.__getitem__` currently asserts `assert not is_multi_modal`.
Therefore the preprocessing must **not** include an `images` column in the output parquet.
Remove all PIL image loading, `image_lists`, and `ds.cast_column("images", Sequence(Image()))`
logic from the main pipeline.

If images are needed in a future multimodal extension, they should be handled as a separate
tracked work item after the `assert not is_multi_modal` guard is lifted upstream.

### 1f. Update system prompt and response format

The reward function (`lm_as_judge.py`) checks for XML tags in the model's last 80 characters:

```python
'<Answer>Response 1</Answer>'   # → winner = "response_1" → reward +1.0
'<Answer>Response 2</Answer>'   # → winner = "response_2" → reward +1.0
```

Update `SYSTEM_PROMPT` so that:
- The two candidates are labelled **Response 1** and **Response 2** (not A and B).
- The model is instructed to close with `<Answer>Response 1</Answer>` or
  `<Answer>Response 2</Answer>`.
- Any intermediate XML tag names can stay as-is if they do not conflict.

Update `build_user_text()` / `format_response()` to emit `[Response 1]` / `[Response 2]`
labels instead of `[Response A]` / `[Response B]`.

### 1g. Output format: save as parquet, not Arrow

`WebArbiterDataset` calls `load_dataset("parquet", data_files=self.files)`, so the
preprocessor must write **parquet** files, not an Arrow dataset directory.

Replace:
```python
ds.save_to_disk(args.output_dir)
```
With:
```python
ds.to_parquet(os.path.join(args.output_dir, "train.parquet"))
```

Add a `--val_split` flag (e.g. default `0.05`) so the script also writes a
`val.parquet` shard that `ppo_trainer.yaml`'s `val_files` can point to.

### 1h. Update argparse descriptions and defaults

| Argument | Old default / description | New default / description |
|----------|--------------------------|--------------------------|
| `--input_dir` | `webprm/data` | `webarbiter/data` |
| `--output_dir` | `reward_model/webprm_grpo` | `reward_model/webarbiter_rl` |
| `--split` | `train` (HF save_to_disk split) | Remove — no longer needed |
| `--val_split` | *(new)* | Fraction of data held out for validation (default `0.05`) |

Update all docstrings and the module-level docstring to refer to WebArbiter.

---

## 2. Preprocessing Shell Script

### 2a. Rename

```
scripts/preprocess_webprm.sh → scripts/preprocess_webarbiter.sh
```

### 2b. Update variable values

```bash
# Before
SCRIPT="./reward_model/web_prm_preprocessing.py"
INPUT_DIR="webprm/data"
OUTPUT_DIR="reward_model/webprm_grpo"

# After
SCRIPT="./reward_model/web_arbiter_preprocessing.py"
INPUT_DIR="webarbiter/data"
OUTPUT_DIR="reward_model/webarbiter_rl"
```

---

## 3. RL Training Script (`scripts/train_rm_r1_sft_nc_b256_8e-4_r128_e3_rlvr_qwen2.5_instruct_3b_9e-6.sh`)

The file is currently empty. Replace it with a verl PPO launch script that mirrors the
config in `reward_model/verl/trainer/configs/ppo_trainer.yaml` and invokes
`reward_model/verl/trainer/main_ppo.py`.

Required sections:

```bash
#!/usr/bin/env bash
set -euo pipefail

# ---- Paths ----
TRAIN_FILES="reward_model/webarbiter_rl/train.parquet"
VAL_FILES="reward_model/webarbiter_rl/val.parquet"
MODEL_PATH="Qwen/Qwen2.5-3B-Instruct"          # actor & critic backbone
REWARD_FN_PATH="reward_model/verl/utils/reward_score/lm_as_judge.py"

# ---- Experiment ----
PROJECT_NAME="webarbiter-rl"
EXP_NAME="qwen2.5-3b-instruct-grpo"
CKPT_DIR="checkpoints/${PROJECT_NAME}/${EXP_NAME}"

# ---- Cluster ----
NNODES=1
N_GPUS=8          # adjust to available hardware

python reward_model/verl/trainer/main_ppo.py \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.prompt_key=context_messages \
    data.max_prompt_length=7168 \
    data.max_response_length=1024 \
    data.train_batch_size=256 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=9e-6 \
    actor_rollout_ref.rollout.n=7 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    critic.model.path="${MODEL_PATH}" \
    custom_reward_function.path="${REWARD_FN_PATH}" \
    custom_reward_function.name=lm_as_judge_match \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.total_epochs=3 \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.save_freq=100 \
    trainer.test_freq=50
```

Key config overrides to note:
- `data.prompt_key=context_messages` — must match the column name written by the
  preprocessor.
- `custom_reward_function.path` / `.name` — points to `lm_as_judge_match` in
  `lm_as_judge.py`, which expects `winner` values of `"response_1"` / `"response_2"`.
- `actor_rollout_ref.actor.optim.lr=9e-6` — from the script's original filename convention.
- `data.train_batch_size=256` — from the filename (`b256`).
- `actor_rollout_ref.actor.ppo_mini_batch_size=128` — from the filename (`r128`).
- `trainer.total_epochs=3` — from the filename (`e3`).

---

## 4. Naming / Reference Cleanup

| File | Old string | New string |
|------|-----------|-----------|
| `reward_model/web_arbiter_preprocessing.py` | `WebShepherd/WebPRMCollection` | `WebArbiter` |
| `reward_model/web_arbiter_preprocessing.py` | `webprm` (all occurrences) | `webarbiter` |
| `reward_model/web_arbiter_preprocessing.py` | `webprm_grpo` | `webarbiter_rl` |
| `reward_model/web_arbiter_preprocessing.py` | `WebPRMCollection` | `WebArbiterCollection` |
| `scripts/preprocess_webarbiter.sh` | `webprm` | `webarbiter` |
| Any other file referencing `web_prm_preprocessing` | old module name | `web_arbiter_preprocessing` |

---

## 5. Summary of File Changes

| Action | File |
|--------|------|
| Rename + rewrite | `reward_model/web_prm_preprocessing.py` → `reward_model/web_arbiter_preprocessing.py` |
| Rename + update vars | `scripts/preprocess_webprm.sh` → `scripts/preprocess_webarbiter.sh` |
| Write from scratch | `scripts/train_rm_r1_sft_nc_b256_8e-4_r128_e3_rlvr_qwen2.5_instruct_3b_9e-6.sh` |
| No changes needed | `reward_model/verl/` (all files — these are the target interface) |
