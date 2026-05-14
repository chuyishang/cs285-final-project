# Dataset Schema: WebPRMCollection → GRPO VLM Training Format

**Derived from:** [WebShepherd/WebPRMCollection](https://huggingface.co/datasets/WebShepherd/WebPRMCollection)  
**Target trainer:** TRL `GRPOTrainer` (VLM mode)  
**Reference:** [TRL Dataset Formats](https://huggingface.co/docs/trl/main/en/dataset_formats) · [TRL GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) · [TRL VLM GRPO Recipe](https://huggingface.co/learn/cookbook/fine_tuning_vlm_grpo_trl)

---

## Transformation Logic

Each original WebPRMCollection row contains one `chosen` action and a list of 1–5 `rejected` actions. This dataset **explodes** each source row into `N` new rows, one per unique `(chosen, rejected)` pair. All contextual fields (task, step, observation, screenshot) are duplicated across all derived rows.

```
Source row (1 chosen, 3 rejected)  →  3 derived rows
  ├── (chosen, rejected[0])
  ├── (chosen, rejected[1])
  └── (chosen, rejected[2])
```

The instruction in each row asks the model to compare the two actions presented and select the better one. The ground truth answer (`ground_truth`) is always stored and passed through to the reward function as a dataset column, following the TRL GRPO convention that any dataset column besides `prompt` and `image` is forwarded to the reward function as a `**kwargs` argument.

---

## Column Reference

| Column | Type | Required by TRL | Description |
|---|---|---|---|
| `prompt` | `list[dict]` | **Yes** | Conversational prompt in chat format (system + user messages with image) |
| `image` | `PIL.Image` | **Yes (VLM)** | Screenshot of the browser state — the visual observation |
| `ground_truth` | `str` | No (passed to reward fn) | The correct action string, used by the reward function to score model completions |
| `task_id` | `str` | No | Source task identifier, for traceability back to WebPRMCollection |
| `step_id` | `str` | No | Source step identifier, for traceability |
| `pair_index` | `int` | No | Index of the rejected action in the source row's `rejected` list (0-based) |

> **TRL VLM convention:** The `image` column holds a single `PIL.Image`. For multi-image samples, use `images` (list). TRL's GRPO trainer automatically handles image-to-tensor conversion via the model's processor. Do **not** pre-tokenize. Set `max_prompt_length=None` to avoid truncating image tokens.

---

## `prompt` Field Structure

The `prompt` field must be a **list of message dicts** in conversational format, following TRL's VLM conversational schema. The `content` field of each message is a list of typed content blocks (`"image"` and `"text"`), not a plain string.

### Message structure

```python
prompt = [
    {
        "role": "system",
        "content": "<system_prompt_string>"   # plain string is fine for system role
    },
    {
        "role": "user",
        "content": [
            {"type": "image"},                # references the `image` column; no URL needed
            {"type": "text", "text": "<instruction_string>"}
        ]
    }
]
```

### System prompt

The system prompt establishes the agent's role and expected output format:

```
You are an expert web navigation agent. You will be shown a screenshot of a 
web browser and the current state of a web task. Your job is to evaluate two 
candidate actions and decide which one is better for completing the task.

Always respond in the following format:
<think>
[Your step-by-step reasoning about which action is more appropriate]
</think>
<answer>
[The exact action string you choose — either Action A or Action B verbatim]
</answer>
```

### User instruction (text block)

The text block inside the user message encodes all task context and presents the two candidate actions for comparison. It is constructed from the source WebPRMCollection fields as follows:

```
Task: {intent}

Current URL: {current_url}

Task progress:
{checklist}

Completed steps so far: {checklist_target_list}

You are shown a screenshot of the current browser state above.

Compare the following two candidate actions and choose the one that best 
advances the task toward completion.

Action A: {chosen["action"]}
Action A reasoning: {chosen["thought"]}

Action B: {rejected[pair_index]["action"]}
Action B reasoning: {rejected[pair_index]["thought"]}

Which action should the agent take? Reply with the exact action string of 
your chosen action inside <answer> tags.
```

> **Note:** The `action_history` and `thought_history` fields from WebPRMCollection may optionally be included in the instruction text for additional context, but should be truncated or summarized if they risk exceeding `max_prompt_length`.

---

## `ground_truth` Field

The `ground_truth` column stores the correct action string — always the `chosen` action from the source row. This column is automatically forwarded as a `**kwargs` argument to any reward function registered with `GRPOTrainer`, enabling the reward function to compare the model's completion against it.

```python
ground_truth = chosen["action"]   # e.g. "click('4383')"
```

---

## Full Row Example

```python
{
    "prompt": [
        {
            "role": "system",
            "content": (
                "You are an expert web navigation agent. You will be shown a screenshot "
                "of a web browser and the current state of a web task. Your job is to "
                "evaluate two candidate actions and decide which one is better for "
                "completing the task.\n\n"
                "Always respond in the following format:\n"
                "<think>\n[Your reasoning]\n</think>\n"
                "<answer>\n[The exact action string you choose]\n</answer>"
            )
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "Task: I am considering making a leave to join the Chicago Bulls game "
                        "next weekend. Find me who the Bulls are playing against, and search "
                        "me for a head-to-head record against that team. You are required to "
                        "start your task on 'gametime'.\n\n"
                        "Current URL: https://gametime.co/chicago-bulls-tickets/performers/nbachi\n\n"
                        "Task progress:\n"
                        "Checklist 1: Navigate to Chicago Bulls Schedule - Goal: Access the "
                        "Chicago Bulls page to view their upcoming game schedule.\n"
                        "Checklist 2: Filter for Next Weekend's Game - ...\n\n"
                        "Completed steps: ['Yes', 'Yes', 'No', 'No', 'No']\n\n"
                        "You are shown a screenshot of the current browser state above.\n\n"
                        "Compare the following two candidate actions and choose the one that "
                        "best advances the task toward completion.\n\n"
                        "Action A: click('4383')\n"
                        "Action A reasoning: The current webpage displays the Chicago Bulls' "
                        "game schedule. To find the next weekend's game, the user needs to "
                        "filter events by date...\n\n"
                        "Action B: click('4396')\n"
                        "Action B reasoning: The user is interested in attending the game. "
                        "By clicking on the Event details, we can find more information...\n\n"
                        "Which action should the agent take? Reply with the exact action "
                        "string of your chosen action inside <answer> tags."
                    )
                }
            ]
        }
    ],
    "image": "<PIL.Image of the browser screenshot>",
    "ground_truth": "click('4383')",
    "task_id": "2",
    "step_id": "4",
    "pair_index": 0
}
```

---

## Reward Function Design

Because `ground_truth` is stored as a dataset column, TRL automatically passes it to the reward function. A simple exact-match reward function might look like:

```python
import re

def action_accuracy_reward(completions, ground_truth, **kwargs):
    """
    Rewards +1.0 if the model's <answer> matches the ground truth action,
    and 0.0 otherwise.
    """
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        # Extract content inside <answer> tags
        match = re.search(r"<answer>\s*(.*?)\s*</answer>", completion, re.DOTALL)
        predicted = match.group(1).strip() if match else ""
        rewards.append(1.0 if predicted == gt else 0.0)
    return rewards
```

A format reward can be added as a second function to encourage well-structured `<think>/<answer>` outputs:

```python
def format_reward(completions, **kwargs):
    """Rewards completions that follow the <think>...</think><answer>...</answer> format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    return [1.0 if re.search(pattern, c, re.DOTALL) else 0.0 for c in completions]
```

Pass both to the trainer:

```python
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    reward_funcs=[action_accuracy_reward, format_reward],
    args=GRPOConfig(
        output_dir="webprm-grpo-vlm",
        max_prompt_length=None,        # required for VLMs to avoid truncating image tokens
        remove_unused_columns=False,   # required to pass ground_truth to reward fn
        num_generations=8,             # G in GRPO; model generates G completions per prompt
        ...
    ),
    train_dataset=dataset,
)
```

> **Important:** Always set `remove_unused_columns=False` so that `ground_truth`, `task_id`, and other metadata columns are not dropped before the reward function is called.

---

## Row Count

Given the source dataset statistics (851 unique tasks, up to 5 rejected actions per row):

| Source rows | Avg rejected per row | Approx. derived rows |
|---|---|---|
| N | ~2–3 | ~2N – 3N |

Each source step-level row expands into as many rows as it has rejected actions.

---

## Dataset Structure Summary

```
Derived Row
├── prompt          ← list[dict]: system + user messages (with image block)
├── image           ← PIL.Image: browser screenshot (the visual context)
├── ground_truth    ← str: chosen action (forwarded to reward fn by TRL)
├── task_id         ← str: traceability to source task
├── step_id         ← str: traceability to source step
└── pair_index      ← int: which rejected action this row was derived from
```