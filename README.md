# VLAWebAgents

For a first-pass explanation of the Go-Browse data pipeline and training method,
see [docs/go_browse_method_overview.md](docs/go_browse_method_overview.md).

Current Go-Browse reward-model status: the action-only Qwen3-1.7B scalar reward
model has been trained and evaluated as an offline reranker. On the held-out
action-mode validation samples it reaches 74.91% top-1 accuracy, compared with
24.85% for random candidate choice, 31.89% for a hand-coded heuristic, and
69.13% for a GPT-5-mini judge baseline. See the "Current Offline Reward-Model
Results" section of `docs/go_browse_method_overview.md` for details.

QWEN3 TEXT-ONLY SFT:

- The main text-only Qwen3 SFT entry point is `train_qwen3_sft.py`.
- This script is for non-VL Qwen3 causal language models only. It does not load images, resize screenshots, patch image-resolution prompts, or use Qwen3-VL model/processor classes.
- The dataset should already be in a TRL-compatible text format, such as `messages` with chat turns or `prompt` plus `completion`.
- Conversational datasets default to assistant-only loss with `SFTConfig(assistant_only_loss=True)`, so prompt/system/user tokens are masked by TRL rather than by a custom collator. Pass `--no-assistant_only_loss` only when intentionally training on the full text.
- `--training_mode lora` freezes the base model and trains LoRA adapters on attention and MLP projections. `--training_mode full` trains the full causal LM.
- If `--save_strategy epoch` or `--save_strategy steps` is enabled for LoRA runs, checkpoints are also merged into standalone full-model folders under `${output_dir}/merged_checkpoints/`.
- Example launch:

```bash
accelerate launch train_qwen3_sft.py \
  --dataset_name /path/to/trl_text_dataset.jsonl \
  --dataset_split train \
  --model_name Qwen/Qwen3-4B \
  --training_mode lora \
  --precision bf16 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --num_train_epochs 1 \
  --save_strategy epoch \
  --output_dir checkpoints/qwen3_text_sft
```

NOTES FOR TRAINING:

- To obtain images for MultiUI you must first download all .tar_part files from the https://huggingface.co/datasets/neulab/MultiUI directory and place them in a folder matching the "IMAGE_DIR" variable in multiui_preprocessing.py
- After doing this you can run multiui_preprocessing and use the returned json file and images folder in the .yaml argument for src/train.py
- Similarly for GTA you must download the "image.part" files from https://huggingface.co/datasets/HelloKKMe/grounding_dataset/tree/main and place them in a folder matching the "IMAGE_DIR" variable in gta_preprocessing.py
- The outputted json file and image folder can be added to the .yaml argument in src/train.py exactly like the MultiUI data
- In order to run train.py through the given bash script you must download the specified Aguvis files and then create the .yaml in the format specified (TODO provide example format). Then add the paths to the MultiUI and GTA preprocessed json and images to the .yaml and accordingly place the files in the data folder you create with the Aguvis images.

NOTES FOR AGUVIS RL DATA:
- The current reformatted jsonl files contain aguvis actions that we have formatted such that the state (image), previous actions, and goal can be given to a model to generate a next action
- We also have access to the reasoning and true action for each of these examples which gives us "ground truth" that can be used to assist in creating a judge model
- For example we can provide the judge context in the form of the state, goal, reasoning, and ground truth action and ask it to score a response

GO-BROWSE PREFERENCE TREES:
- The Go-Browse scripts now default to `GO_BROWSE_RAW_DIR=/scratch/current/shang/go-browse-wa-raw`. You can override that env var if the raw parquet lives somewhere else.
- Raw parquet is expected under `$GO_BROWSE_RAW_DIR/data`.
- Preference-tree outputs are written to `$GO_BROWSE_RAW_DIR/preference_trees`.
- Flattened graph-format outputs are written to `$GO_BROWSE_RAW_DIR/graph_format/graph_dataset.jsonl`.
- Regenerate preference trees with `GO_BROWSE_RAW_DIR=/scratch/current/shang/go-browse-wa-raw python3 scripts/build_go_browse_preference_trees.py`.
- Convert them to the simple graph format with `GO_BROWSE_RAW_DIR=/scratch/current/shang/go-browse-wa-raw python3 scripts/convert_to_simple_graph.py --skip_upload`.
- Inspect generated preference trees on the cluster with `python3 scripts/view_preference_trees.py --input_dir /scratch/current/shang/go-browse-wa-raw/preference_trees --dataset_root /scratch/current/shang/go-browse-wa-raw --host 127.0.0.1 --port 8008`.
- If the viewer is running on `d3.ist.berkeley.edu`, forward the port from your laptop with `ssh -N -L 8008:127.0.0.1:8008 shang@d3.ist.berkeley.edu` and then open `http://127.0.0.1:8008`.
- In the viewer, `Step view` shows screenshots and actions. `Graph view` shows the gold history through the selected step plus only the `T+1` candidates: green for gold history/next, blue for the current step, and red for negative next states.
- Tasks open at the deepest local step by default. If `Min step negatives` is set, tasks open at the deepest step that satisfies that filter.
- Viewer filters are server-side: `Min gold states` filters by gold path length, `Min local steps` filters by available local contrastive steps, and `Min step negatives` filters for tasks with at least one step containing that many negative `T+1` candidates.
- `Task row limit` only controls how many task rows are shown in the sidebar; it does not truncate the loaded task metadata, screenshots, graph, or accessibility-tree snippets.
- `Sort` can rank by longest gold path, most local steps, most step negatives, or most trajectories. Current generated data caps negatives at `MAX_NEG_PER_STEP=2`, so `Min step negatives=3` will return zero unless the dataset is regenerated with a higher cap.
