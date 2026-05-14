"""
rl_trainer_action.py — GRPO trainer for web browser action selection via world-model reasoning.

Dataset schema:
  sample_id, task_id, domain, step_index, instruction,
  past_actions, current_state (with axtree/url fields),
  candidate_actions: {"A": ..., "B": ...},
  label / answer: "A" or "B",
  negative_type, negative_source, negative_reason

Training pipeline:
  1. Model receives current page state, past actions, instruction, and two candidate
     actions (A and B).
  2. Model predicts the next page state for each candidate action within XML tags,
     reasons about which action best advances the task goal, then outputs A or B.
  3. Rewards are based on format adherence and correctness of the final answer.

Response format:
  <predicted_state_a>Prediction of next state after action A</predicted_state_a>
  <predicted_state_b>Prediction of next state after action B</predicted_state_b>
  <reasoning>Reasoning about which action is correct</reasoning>
  <answer>A or B</answer>

Rewards:
  - format_reward:  proportion of required tags that are present and non-empty
  - answer_reward:  1.0 if <answer> matches the gold label, else 0.0
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import re
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import pyarrow.parquet as pq
import pyarrow as pa
from datasets import Dataset, load_dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from peft import LoraConfig, PeftModel, get_peft_model
from trl import GRPOConfig, GRPOTrainer


# -------------------------
# Reproducibility
# -------------------------
def setup_deterministic_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------------
# Prompts
# -------------------------
WORLD_MODEL_SYSTEM_PROMPT = (
    "You are a web browser action evaluator. "
    "Given the current page state (as an accessibility tree), past actions, task instruction, "
    "and two candidate actions (A and B), predict what the next page state would look like "
    "after each action, reason about which action best advances the task, and select the "
    "correct action.\n\n"
    "Respond in this exact format:\n"
    "<predicted_state_a>Your prediction of the next page state after action A</predicted_state_a>\n"
    "<predicted_state_b>Your prediction of the next page state after action B</predicted_state_b>\n"
    "<reasoning>Your reasoning about which action is correct based on the predicted states, "
    "past actions, and task instruction</reasoning>\n"
    "<answer>A or B</answer>"
)

SHORT_ANSWER_SYSTEM_PROMPT = (
    "You are a web browser action evaluator. "
    "Given the current page state, past actions, task instruction, and two candidate actions "
    "(A and B), choose the candidate action that best advances the task. Keep reasoning concise.\n\n"
    "Respond in this exact format:\n"
    "<reasoning>One short sentence explaining the choice</reasoning>\n"
    "<answer>A or B</answer>"
)

ACTION_RM_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent actions. Given the user task, past "
    "actions, current browser state, and candidate action, assign a higher score "
    "to the action that best advances the task."
)

SYSTEM_PROMPTS = {
    "world_model": WORLD_MODEL_SYSTEM_PROMPT,
    "short_answer": SHORT_ANSWER_SYSTEM_PROMPT,
}

REQUIRED_TAGS_BY_RESPONSE_MODE = {
    "world_model": ("predicted_state_a", "predicted_state_b", "reasoning", "answer"),
    "short_answer": ("reasoning", "answer"),
}

_REQUIRED_TAGS = REQUIRED_TAGS_BY_RESPONSE_MODE["world_model"]
_FORMAT_REWARD_WEIGHT = 1.0
_ANSWER_REWARD_WEIGHT = 1.0


def disable_qwen_native_thinking_by_default(tokenizer: Any) -> None:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        return
    if "enable_thinking is defined" not in template:
        return
    if "codex_default_disable_thinking" in template:
        return
    tokenizer.chat_template = (
        "{# codex_default_disable_thinking #}"
        "{%- if enable_thinking is not defined %}"
        "{%- set enable_thinking = false %}"
        "{%- endif %}"
        + template
    )


# -------------------------
# Prompt helpers
# -------------------------
def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def build_user_message(
    instruction: str | None,
    past_actions: list,
    current_obs: str | None,
    current_url: str | None,
    action_a: str,
    action_b: str,
    max_obs_chars: int,
    response_mode: str,
) -> str:
    parts: list[str] = []

    if instruction:
        parts.append(f"Task instruction: {instruction}")

    if past_actions:
        if past_actions and isinstance(past_actions[0], dict):
            action_strs = [
                a.get("action") or a.get("action_to_next") or str(a)
                for a in past_actions
            ]
        else:
            action_strs = [str(a) for a in past_actions]
        lines = [f"  {i + 1}. {a}" for i, a in enumerate(action_strs)]
        parts.append("Past actions:\n" + "\n".join(lines))

    if current_url:
        parts.append(f"Current URL: {current_url}")

    if current_obs:
        parts.append(
            f"Current page state (accessibility tree):\n"
            f"{_truncate(current_obs, max_obs_chars)}"
        )

    parts.append(f"Candidate action A: {action_a}")
    parts.append(f"Candidate action B: {action_b}")
    if response_mode == "world_model":
        parts.append(
            "Predict the next page state after each action, reason about which action "
            "best advances the task, then output your answer (A or B)."
        )
    elif response_mode == "short_answer":
        parts.append(
            "Choose the better candidate action. Use at most one short sentence of "
            "reasoning, then output your answer (A or B)."
        )
    else:
        raise ValueError(f"Unknown response_mode: {response_mode}")

    return "\n\n".join(parts)


# -------------------------
# Example extraction
# -------------------------
def extract_example(raw: dict) -> dict | None:
    try:
        current_state = raw["current_state"]
        candidate_actions = raw["candidate_actions"]
    except (KeyError, TypeError):
        return None

    label = (raw.get("label") or raw.get("answer") or "").strip().upper()
    if label not in ("A", "B"):
        return None

    action_a = str(candidate_actions.get("A") or "").strip()
    action_b = str(candidate_actions.get("B") or "").strip()
    if not action_a or not action_b:
        return None

    # Prefer axtree, fall back to visible or raw variants
    current_obs = (
        current_state.get("axtree")
        or current_state.get("axtree_visible")
        or current_state.get("axtree_raw")
        or None
    )

    return {
        "sample_id": str(raw.get("sample_id", "")),
        "task_id": str(raw.get("task_id", "")),
        "domain": raw.get("domain") or None,
        "step_index": raw.get("step_index"),
        "instruction": raw.get("instruction") or None,
        "past_actions": raw.get("past_actions") or [],
        "current_obs": current_obs,
        "current_url": current_state.get("url") or None,
        "action_a": action_a,
        "action_b": action_b,
        "label": label,
        "negative_type": raw.get("negative_type") or "unknown",
    }


# -------------------------
# Dataset → GRPO format
# -------------------------
_GRPO_SENTINEL = {
    "prompt": None,
    "correct_answer": None,
    "sample_id": None,
    "negative_type": None,
    "instruction": None,
    "past_actions": None,
    "current_obs": None,
    "action_a": None,
    "action_b": None,
}


def build_grpo_row(raw: dict, max_obs_chars: int, response_mode: str) -> dict | None:
    ex = extract_example(raw)
    if ex is None:
        return None

    user_text = build_user_message(
        instruction=ex["instruction"],
        past_actions=ex["past_actions"],
        current_obs=ex["current_obs"],
        current_url=ex["current_url"],
        action_a=ex["action_a"],
        action_b=ex["action_b"],
        max_obs_chars=max_obs_chars,
        response_mode=response_mode,
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPTS[response_mode]},
            {"role": "user", "content": user_text},
        ],
        "correct_answer": ex["label"],
        "sample_id": ex["sample_id"],
        "negative_type": ex["negative_type"],
        "instruction": ex["instruction"] or "",
        "past_actions": ex["past_actions"],
        "current_obs": ex["current_obs"] or "",
        "action_a": ex["action_a"],
        "action_b": ex["action_b"],
    }


# -------------------------
# Response parsing
# -------------------------
def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            if isinstance(content, list):
                parts.extend(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            else:
                parts.append(str(content))
        return "\n".join(parts)
    return str(completion)


def _parse_response(response: str) -> dict[str, str]:
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    if not text:
        text = response.strip()
    parsed: dict[str, str] = {}
    for tag in _REQUIRED_TAGS:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
        parsed[tag] = m.group(1).strip() if m else ""
    return parsed


# -------------------------
# Reward functions
# -------------------------
def format_reward(completions: list[Any], **_: Any) -> list[float]:
    """Weighted proportion of required tags that are present and non-empty."""
    rewards: list[float] = []
    for completion in completions:
        parsed = _parse_response(_extract_text(completion))
        score = sum(bool(v) for v in parsed.values()) / len(_REQUIRED_TAGS)
        rewards.append(_FORMAT_REWARD_WEIGHT * score)
    return rewards


def answer_reward(
    completions: list[Any],
    correct_answer: list[str],
    **_: Any,
) -> list[float]:
    """1.0 if the model's <answer> matches the gold label, else 0.0."""
    rewards: list[float] = []
    for completion, expected in zip(completions, correct_answer):
        parsed = _parse_response(_extract_text(completion))
        raw_answer = parsed.get("answer", "").strip()
        m = re.search(r"\b([AB])\b", raw_answer, re.IGNORECASE)
        predicted = m.group(1).upper() if m else None
        rewards.append(_ANSWER_REWARD_WEIGHT if predicted == expected.upper() else 0.0)
    return rewards


def _format_rm_past_actions(actions: Any, history_turns: int) -> str:
    if not actions:
        return "(none)"
    if isinstance(actions, np.ndarray):
        actions = actions.tolist()
    if not isinstance(actions, list):
        return str(actions)
    action_strs: list[str] = []
    for action in actions:
        if isinstance(action, dict):
            text = action.get("action") or action.get("action_to_next") or str(action)
        else:
            text = str(action)
        if text and (not action_strs or text != action_strs[-1]):
            action_strs.append(text)
    if history_turns >= 0:
        action_strs = action_strs[-history_turns:]
    if not action_strs:
        return "(none)"
    return "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(action_strs))


def _build_action_rm_text(
    *,
    instruction: str,
    past_actions: Any,
    current_obs: str,
    action: str,
    history_turns: int,
    max_obs_chars: int,
) -> str:
    return "\n\n".join(
        [
            f"User task:\n{instruction}",
            f"Past actions:\n{_format_rm_past_actions(past_actions, history_turns)}",
            f"Current accessibility tree:\n{_truncate(current_obs, max_obs_chars)}",
            f"Candidate action:\n{action}",
            "Score this candidate action for task progress.",
        ]
    )


def _rm_cache_key(
    instruction: str,
    past_actions: Any,
    current_obs: str,
    action_a: str,
    action_b: str,
) -> str:
    payload = json.dumps(
        {
            "instruction": instruction,
            "past_actions": past_actions,
            "current_obs": current_obs,
            "action_a": action_a,
            "action_b": action_b,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ActionRewardModelScorer:
    def __init__(
        self,
        *,
        checkpoint: str,
        model_name: str,
        tokenizer_name: str | None,
        attn_impl: str,
        precision: str,
        device: str,
        max_length: int,
        max_obs_chars: int,
        history_turns: int,
        batch_size: int,
        use_chat_template: bool,
    ) -> None:
        self.max_length = max_length
        self.max_obs_chars = max_obs_chars
        self.history_turns = history_turns
        self.batch_size = batch_size
        self.use_chat_template = use_chat_template
        self.cache: dict[str, tuple[float, float]] = {}

        tokenizer_source = tokenizer_name or checkpoint
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        except OSError:
            if tokenizer_name is not None:
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        adapter_config = os.path.join(checkpoint, "adapter_config.json")
        if os.path.exists(adapter_config):
            base_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=1,
                problem_type="regression",
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
            )
            base_model.config.pad_token_id = self.tokenizer.pad_token_id
            self.model = PeftModel.from_pretrained(base_model, checkpoint)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint,
                num_labels=1,
                problem_type="regression",
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
            )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def _format_for_model(self, text: str) -> str:
        if not self.use_chat_template:
            return text
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": ACTION_RM_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )

    @torch.no_grad()
    def _score_texts(self, texts: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = [self._format_for_model(text) for text in texts[start:start + self.batch_size]]
            tokenized = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokenized = {key: value.to(self.device) for key, value in tokenized.items()}
            logits = self.model(**tokenized).logits
            if logits.ndim == 2 and logits.shape[-1] == 1:
                batch_scores = logits[:, 0]
            else:
                batch_scores = logits.view(logits.shape[0], -1)[:, 0]
            scores.extend(float(score) for score in batch_scores.float().cpu().tolist())
        return scores

    def score_pairs(
        self,
        *,
        instructions: list[str],
        past_actions: list[Any],
        current_obs: list[str],
        action_a: list[str],
        action_b: list[str],
    ) -> list[tuple[float, float]]:
        results: list[tuple[float, float] | None] = [None] * len(instructions)
        missing: list[tuple[int, str, str, str, Any, str, str]] = []

        for idx, values in enumerate(zip(instructions, past_actions, current_obs, action_a, action_b, strict=True)):
            instruction, actions, obs, action_a_text, action_b_text = values
            key = _rm_cache_key(instruction, actions, obs, action_a_text, action_b_text)
            cached = self.cache.get(key)
            if cached is not None:
                results[idx] = cached
                continue
            missing.append((idx, key, instruction, actions, obs, action_a_text, action_b_text))

        if missing:
            texts: list[str] = []
            for _, _, instruction, actions, obs, action_a_text, action_b_text in missing:
                texts.append(
                    _build_action_rm_text(
                        instruction=instruction,
                        past_actions=actions,
                        current_obs=obs,
                        action=action_a_text,
                        history_turns=self.history_turns,
                        max_obs_chars=self.max_obs_chars,
                    )
                )
                texts.append(
                    _build_action_rm_text(
                        instruction=instruction,
                        past_actions=actions,
                        current_obs=obs,
                        action=action_b_text,
                        history_turns=self.history_turns,
                        max_obs_chars=self.max_obs_chars,
                    )
                )
            flat_scores = self._score_texts(texts)
            for offset, (idx, key, *_rest) in enumerate(missing):
                pair = (flat_scores[2 * offset], flat_scores[2 * offset + 1])
                self.cache[key] = pair
                results[idx] = pair

        return [pair if pair is not None else (0.0, 0.0) for pair in results]


_ACTION_RM_SCORER: ActionRewardModelScorer | None = None
_ACTION_RM_REWARD_TYPE = "margin"
_ACTION_RM_REWARD_WEIGHT = 1.0
_ACTION_RM_REWARD_CLIP = 0.0


def action_rm_reward(
    completions: list[Any],
    instruction: list[str],
    past_actions: list[Any],
    current_obs: list[str],
    action_a: list[str],
    action_b: list[str],
    **_: Any,
) -> list[float]:
    if _ACTION_RM_SCORER is None:
        return [0.0] * len(completions)

    score_pairs = _ACTION_RM_SCORER.score_pairs(
        instructions=instruction,
        past_actions=past_actions,
        current_obs=current_obs,
        action_a=action_a,
        action_b=action_b,
    )

    rewards: list[float] = []
    for completion, (score_a, score_b) in zip(completions, score_pairs, strict=True):
        parsed = _parse_response(_extract_text(completion))
        raw_answer = parsed.get("answer", "").strip()
        match = re.search(r"\b([AB])\b", raw_answer, re.IGNORECASE)
        if not match:
            rewards.append(0.0)
            continue

        answer = match.group(1).upper()
        if answer == "A":
            selected_score = score_a
            rejected_score = score_b
        else:
            selected_score = score_b
            rejected_score = score_a

        if _ACTION_RM_REWARD_TYPE == "selected":
            reward = selected_score
        elif _ACTION_RM_REWARD_TYPE == "consistency":
            rm_answer = "A" if score_a >= score_b else "B"
            reward = 1.0 if answer == rm_answer else 0.0
        elif _ACTION_RM_REWARD_TYPE == "selected_plus_consistency":
            rm_answer = "A" if score_a >= score_b else "B"
            reward = selected_score + (1.0 if answer == rm_answer else 0.0)
        else:
            reward = selected_score - rejected_score

        reward *= _ACTION_RM_REWARD_WEIGHT
        if _ACTION_RM_REWARD_CLIP > 0:
            reward = max(-_ACTION_RM_REWARD_CLIP, min(_ACTION_RM_REWARD_CLIP, reward))
        rewards.append(float(reward))
    return rewards


# -------------------------
# Model helpers
# -------------------------
def configure_training_mode(
    training_mode: str,
    model: torch.nn.Module,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    init_lora_checkpoint: str | None,
) -> torch.nn.Module:
    if training_mode == "full":
        return model

    if training_mode == "lora":
        if init_lora_checkpoint:
            for p in model.parameters():
                p.requires_grad = False
            return PeftModel.from_pretrained(model, init_lora_checkpoint, is_trainable=True)

        for p in model.parameters():
            p.requires_grad = False

        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        return get_peft_model(model, peft_cfg)

    raise ValueError(f"Unknown training_mode: {training_mode}")


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GRPO trainer for web action selection via world-model reasoning."
    )

    # Data
    p.add_argument("--dataset_name", type=str, required=True,
                   help="Path to a .jsonl file, dir of .jsonl/.parquet files, or HF dataset name.")
    p.add_argument("--dataset_split", type=str, default="train")
    p.add_argument("--dataset_subset", type=str, default=None)

    # Prompt construction
    p.add_argument("--max_obs_chars", type=int, default=0,
                   help="Max characters per accessibility tree string (0 = no limit).")
    p.add_argument(
        "--response_mode",
        type=str,
        choices=sorted(SYSTEM_PROMPTS),
        default="world_model",
        help=(
            "world_model predicts both next states before answering; short_answer "
            "uses only a concise reasoning tag and an answer tag."
        ),
    )
    p.add_argument("--format_reward_weight", type=float, default=1.0)
    p.add_argument("--answer_reward_weight", type=float, default=1.0)

    # Model
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--attn_impl", type=str,
                   choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")

    # Training mode
    p.add_argument("--training_mode", type=str, choices=["full", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--init_lora_checkpoint",
        type=str,
        default=None,
        help="Optional PEFT LoRA checkpoint to initialize policy training from, e.g. a world-model SFT adapter.",
    )

    # Optional frozen action-only reward model.
    p.add_argument(
        "--action_rm_checkpoint",
        type=str,
        default=None,
        help="Optional frozen action-only reward-model checkpoint. If set, adds action_rm_reward to GRPO.",
    )
    p.add_argument("--action_rm_model_name", type=str, default="Qwen/Qwen3-1.7B")
    p.add_argument("--action_rm_tokenizer_name", type=str, default=None)
    p.add_argument("--action_rm_attn_impl", type=str, choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    p.add_argument("--action_rm_precision", type=str, choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--action_rm_device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--action_rm_max_length", type=int, default=8192)
    p.add_argument("--action_rm_max_obs_chars", type=int, default=8000)
    p.add_argument("--action_rm_history_turns", type=int, default=-1)
    p.add_argument("--action_rm_batch_size", type=int, default=4)
    p.add_argument("--action_rm_use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--action_rm_reward_type",
        type=str,
        choices=["margin", "selected", "consistency", "selected_plus_consistency"],
        default="margin",
    )
    p.add_argument("--action_rm_reward_weight", type=float, default=1.0)
    p.add_argument(
        "--action_rm_reward_clip",
        type=float,
        default=0.0,
        help="If > 0, clamp the weighted action-RM reward to [-clip, clip].",
    )

    # Precision / memory
    p.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--grad_checkpointing", action="store_true")

    # GRPO-specific
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.01)

    # Schedule / optimisation
    p.add_argument("--num_train_epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--optim", type=str, default="adamw_8bit")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Logging
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--report_to", type=str, default="none")
    p.add_argument(
        "--sanity_log_examples",
        type=int,
        default=3,
        help="Number of converted samples to print before training. Use 0 for private W&B runs.",
    )

    # Checkpointing / saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_strategy", type=str,
                   choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--save_only_model", action="store_true")
    p.add_argument("--save_safetensors", action="store_true")
    p.add_argument("--skip_final_save", action="store_true")
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # vLLM rollout server
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--vllm_server_host", type=str, default="0.0.0.0")
    p.add_argument("--vllm_server_port", type=int, default=8000)
    p.add_argument("--vllm_server_timeout", type=float, default=240.0)

    # Reproducibility
    p.add_argument("--seed", type=int, default=42)

    # Smoke test
    p.add_argument(
        "--smoke_test", action="store_true",
        help=(
            "Quick sanity check: truncate dataset to 16 rows, run 2 steps, "
            "skip model save."
        ),
    )

    return p.parse_args()


def main() -> None:
    global _ACTION_RM_REWARD_CLIP, _ACTION_RM_REWARD_TYPE, _ACTION_RM_REWARD_WEIGHT, _ACTION_RM_SCORER
    global _ANSWER_REWARD_WEIGHT, _FORMAT_REWARD_WEIGHT, _REQUIRED_TAGS

    args = parse_args()
    _REQUIRED_TAGS = REQUIRED_TAGS_BY_RESPONSE_MODE[args.response_mode]
    _FORMAT_REWARD_WEIGHT = args.format_reward_weight
    _ANSWER_REWARD_WEIGHT = args.answer_reward_weight
    setup_deterministic_seed(args.seed)

    if args.smoke_test:
        print("=" * 60)
        print("SMOKE TEST MODE — 16 examples, 2 steps, no model save")
        print("=" * 60)

    # ---- dataset ----
    def _read_jsonl(paths: list[str]) -> Dataset:
        rows = []
        for path in paths:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return Dataset.from_list(rows)

    if os.path.isfile(args.dataset_name) and args.dataset_name.endswith(".jsonl"):
        raw_dataset = _read_jsonl([args.dataset_name])
    elif os.path.isdir(args.dataset_name):
        jsonl_files = sorted(
            os.path.join(args.dataset_name, f)
            for f in os.listdir(args.dataset_name)
            if f.endswith(".jsonl")
        )
        if jsonl_files:
            raw_dataset = _read_jsonl(jsonl_files)
        else:
            parquet_files = sorted(
                os.path.join(args.dataset_name, f)
                for f in os.listdir(args.dataset_name)
                if f.endswith(".parquet")
            )
            if parquet_files:
                tables = [pq.read_table(f) for f in parquet_files]
                unified_schema = pa.unify_schemas([t.schema for t in tables])
                raw_dataset = Dataset(pa.concat_tables([t.cast(unified_schema) for t in tables]))
            else:
                ds = load_from_disk(args.dataset_name)
                raw_dataset = ds[args.dataset_split] if hasattr(ds, "keys") else ds
    else:
        raw_dataset = load_dataset(
            args.dataset_name, args.dataset_subset, split=args.dataset_split
        )

    # ---- convert rows → GRPO format ----
    max_obs_chars = args.max_obs_chars
    response_mode = args.response_mode

    def _convert(raw):
        row = build_grpo_row(raw, max_obs_chars, response_mode)
        return row if row is not None else _GRPO_SENTINEL

    train_dataset = raw_dataset.map(
        _convert,
        remove_columns=raw_dataset.column_names,
        num_proc=os.cpu_count(),
    )
    train_dataset = train_dataset.filter(lambda x: x["prompt"] is not None)

    # ---- sanity-check first few examples ----
    _log_n = min(max(args.sanity_log_examples, 0), len(train_dataset))
    if _log_n:
        print(f"\n{'=' * 70}")
        print(f"DATASET SANITY CHECK — first {_log_n} examples")
        print(f"{'=' * 70}")
        for _i in range(_log_n):
            _ex = train_dataset[_i]
            _msgs = _ex["prompt"]
            print(f"\n--- Example {_i} | label={_ex['correct_answer']} | neg_type={_ex['negative_type']} | sample_id={_ex['sample_id']} ---")
            for _msg in _msgs:
                _role = _msg["role"].upper()
                _body = _msg["content"]
                print(f"\n[{_role}]\n{_body}")
            print()
        print(f"{'=' * 70}\n")

    if args.smoke_test:
        train_dataset = train_dataset.select(range(min(16, len(train_dataset))))
        args.max_steps = 2
        args.num_generations = 2
        args.max_completion_length = min(args.max_completion_length, 96)
        args.report_to = "none"
        print(f"[smoke test] dataset truncated to {len(train_dataset)} examples, max_steps=2")

    print(f"Training on {len(train_dataset)} examples.")

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    disable_qwen_native_thinking_by_default(tokenizer)
    tokenizer.padding_side = "left"
    tokenizer.model_max_length = args.max_prompt_length

    # ---- precision ----
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
        bf16 = True
    else:
        torch_dtype = torch.float32
        bf16 = False

    # ---- model ----
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )

    if hasattr(model, "config"):
        model.config.use_cache = False

    model = configure_training_mode(
        training_mode=args.training_mode,
        model=model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_checkpoint=args.init_lora_checkpoint,
    )

    # ---- reward functions ----
    reward_funcs = [format_reward, answer_reward]
    if args.action_rm_checkpoint:
        print(f"Loading frozen action reward model from {args.action_rm_checkpoint}")
        _ACTION_RM_SCORER = ActionRewardModelScorer(
            checkpoint=args.action_rm_checkpoint,
            model_name=args.action_rm_model_name,
            tokenizer_name=args.action_rm_tokenizer_name,
            attn_impl=args.action_rm_attn_impl,
            precision=args.action_rm_precision,
            device=args.action_rm_device,
            max_length=args.action_rm_max_length,
            max_obs_chars=args.action_rm_max_obs_chars,
            history_turns=args.action_rm_history_turns,
            batch_size=args.action_rm_batch_size,
            use_chat_template=args.action_rm_use_chat_template,
        )
        _ACTION_RM_REWARD_TYPE = args.action_rm_reward_type
        _ACTION_RM_REWARD_WEIGHT = args.action_rm_reward_weight
        _ACTION_RM_REWARD_CLIP = args.action_rm_reward_clip
        reward_funcs.append(action_rm_reward)
        print(
            "Enabled action_rm_reward "
            f"type={_ACTION_RM_REWARD_TYPE} weight={_ACTION_RM_REWARD_WEIGHT} clip={_ACTION_RM_REWARD_CLIP}"
        )

    # ---- GRPO config ----
    grpo_kwargs = {
        "output_dir": args.output_dir,
        "remove_unused_columns": False,

        "use_vllm": args.use_vllm,
        "vllm_mode": "server",
        "vllm_server_host": args.vllm_server_host,
        "vllm_server_port": args.vllm_server_port,
        "vllm_server_timeout": args.vllm_server_timeout,

        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "temperature": args.temperature,
        "beta": args.beta,

        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps if args.max_steps is not None else -1,

        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,

        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "lr_scheduler_type": args.lr_scheduler_type,
        "optim": args.optim,
        "max_grad_norm": args.max_grad_norm,

        "bf16": bf16,
        "fp16": False,

        "gradient_checkpointing": args.grad_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},

        "logging_steps": args.logging_steps,
        "log_on_each_node": False,
        "report_to": None if args.report_to == "none" else args.report_to,

        "save_strategy": args.save_strategy,
        "save_only_model": args.save_only_model,

        "seed": args.seed,
        "data_seed": args.seed,
    }
    supported_grpo_args = set(inspect.signature(GRPOConfig.__init__).parameters)
    unsupported_grpo_args = sorted(k for k in grpo_kwargs if k not in supported_grpo_args)
    if unsupported_grpo_args:
        print(f"Dropping unsupported GRPOConfig args for installed TRL: {unsupported_grpo_args}")
        grpo_kwargs = {k: v for k, v in grpo_kwargs.items() if k in supported_grpo_args}
    grpo_args = GRPOConfig(**grpo_kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint

    trainer.train(**train_kwargs)

    # ---- final save ----
    if not args.smoke_test and not args.skip_final_save:
        trainer.accelerator.wait_for_everyone()

        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(args.output_dir)

            if args.training_mode == "lora":
                if not hasattr(trainer.model, "merge_and_unload"):
                    raise RuntimeError("training_mode=lora but model has no merge_and_unload().")
                merged_model = trainer.model.merge_and_unload()
                merged_model.save_pretrained(
                    args.output_dir,
                    safe_serialization=args.save_safetensors,
                )
            else:
                trainer.save_model(args.output_dir)

        trainer.accelerator.wait_for_everyone()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

    print("Done.")


if __name__ == "__main__":
    main()
