#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Online Web RL (REINFORCE) with:
- Task sampler (TaskGenerator + EntityPool + ARCHETYPES)
- Actor: UI-TARS-1.5-7B (Qwen2.5-VL) + LoRA trainable ✅
- Reward model: Qwen3-VL-8B-Instruct (frozen)  (可用 --reward_id 换成别的)
- Playwright env
- Robust action parsing: balanced parentheses

Single:
  python online_web_rl_uitars_actor.py --num_episodes 20
Headless:
  python online_web_rl_uitars_actor.py --num_episodes 20 --headless
DDP:
  torchrun --standalone --nproc_per_node=8 online_web_rl_uitars_actor.py --num_episodes 200 --headless

⚠️显存提示：
- 本脚本默认 actor=UI-TARS(7B) + reward=Qwen3-VL(8B) 同 GPU，单卡可能 OOM
  可用 --reward_id ByteDance-Seed/UI-TARS-1.5-7B 让奖励模型也用 UI-TARS（更省/更快，但评估可能更松）
"""

from __future__ import annotations

import os
import re
import json
import time
import ast
import pathlib
import random
import argparse
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from PIL import Image
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)
from peft import LoraConfig, get_peft_model

from ui_tars.action_parser import parse_action_to_structure_output

# Your repo modules
from archetypes import ARCHETYPES, Archetype, DomainCategory
from entity_pool import EntityPool

os.environ.setdefault("PW_TEST_SCREENSHOT_NO_FONTS_READY", "1")


# -----------------------------
# DDP helpers
# -----------------------------
@dataclass(frozen=True)
class DistInfo:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int


def setup_distributed() -> DistInfo:
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws <= 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        return DistInfo(enabled=False, rank=0, local_rank=0, world_size=1)

    dist.init_process_group(backend="nccl", init_method="env://")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return DistInfo(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size)


def cleanup_distributed(di: DistInfo) -> None:
    if di.enabled and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def add_rank_suffix(path: str, rank: int) -> str:
    p = pathlib.Path(path)
    if p.suffix:
        return str(p.with_suffix(f".rank{rank:03d}{p.suffix}"))
    return f"{path}.rank{rank:03d}"


def add_rank_dir(path: str, rank: int) -> str:
    return f"{path}_rank{rank:03d}"


# -----------------------------
# Config
# -----------------------------
@dataclass(frozen=True)
class BrowserConfig:
    width: int = 1280
    height: int = 720
    headless: bool = False
    nav_timeout_ms: int = 60_000
    default_timeout_ms: int = 10_000
    screenshot_timeout_ms: int = 12_000
    step_settle_sec: float = 0.6
    locale: str = "en-US"
    timezone_id: str = "America/New_York"
    device_scale_factor: int = 1


@dataclass(frozen=True)
class RLConfig:
    # ✅ Actor 默认 UI-TARS
    actor_id: str = "ByteDance-Seed/UI-TARS-1.5-7B"
    # Reward 默认 Qwen3-VL（也可改成 UI-TARS 省显存）
    reward_id: str = "Qwen/Qwen3-VL-8B-Instruct"

    max_steps: int = 40
    history_max_chars: int = 20000

    out_jsonl: str = "data_online_rl/rollouts.jsonl"
    screens_dir: str = "data_online_rl/screens"
    seed: int = 0

    max_actions_per_turn: int = 2

    # Generation (actor)
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    # ✅ 比你原来的 128 更不容易截断
    max_new_tokens: int = 512

    # RL
    lr: float = 1e-5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    baseline_ema: float = 0.9

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Reward
    reward_last_k_screens: int = 5


@dataclass(frozen=True)
class TaskGenConfig:
    tries: int = 12
    candidates_per_try: int = 6
    max_new_tokens: int = 420
    temperature: float = 0.95
    top_p: float = 0.95
    top_k: int = 0


@dataclass
class DomainPolicy:
    blocklist: set[str] = field(default_factory=lambda: {"facebook.com", "instagram.com", "linkedin.com"})
    mind2web_domains: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "TRAVEL": ["booking.com", "kayak.com", "wikivoyage.org"],
            "SHOPPING": ["amazon.com", "bestbuy.com", "etsy.com"],
            "SERVICE": ["usps.com", "eventbrite.com", "opentable.com"],
            "ENTERTAINMENT": ["imdb.com", "rottentomatoes.com", "goodreads.com"],
            "INFORMATION": ["wikipedia.org", "github.com", "pypi.org", "huggingface.co", "stackoverflow.com"],
        }
    )

    @property
    def allowed_domains(self) -> set[str]:
        return {d for v in self.mind2web_domains.values() for d in v}

    @property
    def categories(self) -> set[str]:
        return set(self.mind2web_domains.keys())


# -----------------------------
# Prompts
# -----------------------------
# ✅ 建议你用“ONE action”会更稳（UI-TARS 本身也更擅长单步决策）
SYSTEM_PROMPT_ACTOR = r"""You are a GUI agent. You are given a task and your action history, with a screenshot.
You need to output the next action to complete the task.

Rules:
- Do NOT login or create accounts.
- Do NOT do checkout / payment or enter personal data.
- Prefer rejecting non-essential cookies when asked.
- Be concise.
- IMPORTANT: Output ONE action only.
- If you want to submit, DO NOT output hotkey(enter) as a second action.
  Instead use: type(content='your query\n') as the single action.

Output Format:
Thought: <one short paragraph>
Action: <one action>

Action Space:
click(start_box='(x,y)')
left_double(start_box='(x,y)')
right_single(start_box='(x,y)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
scroll(direction='up'|'down'|'left'|'right')
hotkey(key='Enter'|'Tab'|'Escape'|'ArrowDown'|'Control+L'|...)
type(content='...')   # If want to submit, end content with \n
wait(duration='seconds')
finished(content='final answer or failure reason')
"""

SYSTEM_PROMPT_REWARD = r"""You are a strict evaluator for a web-browsing agent.
You will be given:
- The task instruction
- The final answer (if any)
- The last 5 screenshots of the trajectory

You must output a JSON object with:
{
  "score": 1|2|3|4|5,
  "reason": "short reason"
}

Return ONLY JSON.
"""


# -----------------------------
# Data
# -----------------------------
@dataclass
class StepLog:
    t: int
    url: str
    screenshot_path: str
    prompt_text: str
    model_output_raw: str
    gen_token_ids: List[int]
    parsed_actions: List[Dict[str, Any]]
    executed_all: List[Dict[str, Any]]
    error: Optional[str] = None


@dataclass
class Trajectory:
    instruction: str
    start_url: str
    domain_category: str
    final_text: str
    reward: float
    steps: List[StepLog]
    meta: Dict[str, Any] = field(default_factory=dict)


# -----------------------------
# Utils
# -----------------------------
def ensure_dir(path: str) -> None:
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)


def clamp_history(s: str, limit: int) -> str:
    return s if len(s) <= limit else s[-limit:]


def normalize_url(domain_or_url: str) -> str:
    x = (domain_or_url or "").strip()
    if x.startswith(("http://", "https://")):
        return x
    d = x.lower()
    if not d.startswith("www.") and d.count(".") == 1:
        d = "www." + d
    return "https://" + d


def domain_to_start_url(domain: str) -> str:
    d = (domain or "").strip()
    if not d:
        return ""
    if d.startswith(("http://", "https://")):
        return d if d.endswith("/") else d + "/"
    dd = d.lower()
    if not dd.startswith("www.") and dd.count(".") == 1:
        dd = "www." + dd
    return "https://" + dd + "/"


def safe_domain(url: str, policy: DomainPolicy) -> bool:
    try:
        host = urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return False
    if any(b in host for b in policy.blocklist):
        return False
    return any(host.endswith(d) for d in policy.allowed_domains)


def extract_finished_content(model_out: str) -> str:
    if not model_out:
        return ""
    m = re.search(
        r"finished\s*\(\s*content\s*=\s*(['\"])(.*?)\1\s*\)\s*$",
        model_out.strip(),
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        return (m.group(2) or "").strip()
    lines = [ln.strip() for ln in model_out.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def save_screenshot(ep: int, step: int, data: bytes, out_dir: str) -> str:
    p = pathlib.Path(out_dir) / f"episode_{ep:06d}" / f"step_{step:03d}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def safe_screenshot(page, timeout_ms: int) -> bytes:
    try:
        return page.screenshot(timeout=timeout_ms, scale="css", animations="disabled")
    except Exception:
        page.wait_for_timeout(300)
        return page.screenshot(timeout=timeout_ms * 2, scale="css", animations="disabled")


def filter_sampling_kwargs(do_sample: bool, temperature: float, top_p: float, top_k: int) -> Dict[str, Any]:
    """
    避免 transformers 警告：do_sample=False 时 temperature/top_p/top_k 会被忽略且 warn。
    """
    if not do_sample:
        return {}
    kw: Dict[str, Any] = {}
    if temperature is not None:
        kw["temperature"] = max(1e-6, float(temperature))
    if top_p is not None:
        kw["top_p"] = float(top_p)
    if top_k and int(top_k) > 0:
        kw["top_k"] = int(top_k)
    return kw


# -----------------------------
# JSONL writer
# -----------------------------
class JsonlWriter:
    def __init__(self, path: str):
        self.path = path
        ensure_dir(os.path.dirname(path) or ".")

    def write(self, obj: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# -----------------------------
# Task generator (robust)
# -----------------------------
class SeedSpec(TypedDict):
    domain_category: str
    allowed_domains: list[str]
    site_hint: str
    start_url_hint: str
    archetype_id: str
    required_interactions: list[str]
    section_hints: list[str]
    targets: list[dict]
    answer_format: str
    constraints: dict
    required_entity: dict
    secondary_entity: dict


class TaskGenerator:
    BANNED_PATTERNS = [
        r"\blog\s*in\b", r"\bsign\s*in\b", r"\bcreate\s+account\b", r"\bregister\b",
        r"\bcheckout\b", r"\bpayment\b", r"\bcredit\s*card\b",
        r"\bssn\b", r"\bpassport\s*number\b", r"\bphone\s*number\b", r"\bemail\s*address\b",
        r"\bverification\s*code\b", r"\botp\b", r"\b2fa\b",
    ]

    def __init__(self, policy_for_textgen, domain_policy: DomainPolicy, cfg: TaskGenConfig, entity_pool: EntityPool):
        self.policy = policy_for_textgen
        self.domain_policy = domain_policy
        self.cfg = cfg
        self.entity_pool = entity_pool

    @staticmethod
    def _extract_json_object(s: str) -> Optional[dict]:
        if not s:
            return None
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        return json.loads(s[start:end + 1])

    @staticmethod
    def _valid_instruction(instr: str) -> bool:
        if not instr or len(instr) > 320:
            return False
        low = instr.lower()
        return not any(re.search(p, low) for p in TaskGenerator.BANNED_PATTERNS)

    def generate(self, recent_instructions: List[str], recent_meta: Optional[List[dict]] = None) -> Dict[str, Any]:
        """
        强健版本：如果严格筛选失败，不直接 raise 打崩训练，
        而是退化到“宽松可用”的 candidate。
        """
        recent_meta = recent_meta or []

        cats = sorted(self.domain_policy.categories)
        cat = random.choice(cats)
        site_domain = random.choice(self.domain_policy.mind2web_domains[cat])
        start_url_hint = domain_to_start_url(site_domain)

        ent = self.entity_pool.sample_for_category(cat)
        required_entity = {"type": ent.type, "value": ent.value}

        seed_spec: SeedSpec = {
            "domain_category": cat,
            "allowed_domains": list(self.domain_policy.mind2web_domains[cat]),
            "site_hint": site_domain,
            "start_url_hint": start_url_hint,
            "archetype_id": "auto",
            "required_interactions": [],
            "section_hints": [],
            "targets": [{"field": "fact", "where": "any"}],
            "answer_format": "Return a single-line answer with requested fields, separated by ' | '.",
            "constraints": {"max_steps": 20, "no_login": True, "no_payment": True, "no_personal_data": True},
            "required_entity": required_entity,
            "secondary_entity": {"type": "", "value": ""},
        }

        user_prompt = json.dumps(
            {
                "seed_spec": seed_spec,
                "recent_instructions": recent_instructions[-15:],
                "banned_patterns": self.BANNED_PATTERNS,
            },
            ensure_ascii=False,
        )

        last_raw: Optional[str] = None
        best: Optional[Dict[str, Any]] = None

        for _ in range(self.cfg.tries):
            for _ in range(self.cfg.candidates_per_try):
                raw = self.policy.generate_text_for_taskgen(user_prompt, self.cfg)
                last_raw = raw

                try:
                    cand = self._extract_json_object(raw)
                except Exception:
                    continue
                if not isinstance(cand, dict):
                    continue

                cand_cat = str(cand.get("domain_category", "")).upper().strip()
                start_url = normalize_url(str(cand.get("start_url", "")).strip())
                instr = str(cand.get("instruction", "")).strip()

                # 基本安全检查
                if cand_cat not in self.domain_policy.categories:
                    continue
                if not start_url or not safe_domain(start_url, self.domain_policy):
                    continue
                if not self._valid_instruction(instr):
                    continue

                best = {
                    "domain_category": cand_cat,
                    "start_url": start_url if start_url.endswith("/") else start_url + "/",
                    "instruction": instr,
                    "success_criteria": str(cand.get("success_criteria", "")).strip(),
                    "tags": cand.get("tags") if isinstance(cand.get("tags"), list) else [],
                    "_meta": {"seed_spec": seed_spec, "site_hint": site_domain},
                }
                return best

        # fallback: 返回一个最小可用任务而不是崩掉
        return {
            "domain_category": cat,
            "start_url": start_url_hint,
            "instruction": f"Go to {start_url_hint} and find one useful fact about {site_domain}. Return it as one line.",
            "success_criteria": "Return one factual line from the website.",
            "tags": ["fallback"],
            "_meta": {"seed_spec": seed_spec, "site_hint": site_domain, "last_raw": (last_raw or "")[:500]},
        }


# -----------------------------
# Action parsing: balanced parentheses
# -----------------------------
_ACTION_NAMES = ("click", "left_double", "right_single", "drag", "scroll", "hotkey", "type", "wait", "finished")
_ACTION_START_RE = re.compile(r"(?i)\b(" + "|".join(re.escape(a) for a in _ACTION_NAMES) + r")\s*\(")


def _find_action_region(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"(?i)\bAction\s*:\s*", text)
    return text[m.end():] if m else text


def extract_actions_balanced(model_output: str, max_actions: int = 8) -> List[str]:
    if not model_output:
        return []
    text = model_output.replace("[EOS]", "").strip()
    region = _find_action_region(text).strip()
    if not region:
        return []

    actions: List[str] = []
    pos, n = 0, len(region)

    while pos < n and len(actions) < max_actions:
        m = _ACTION_START_RE.search(region, pos)
        if not m:
            break

        start = m.start()
        i = start
        depth = 0
        in_single = False
        in_double = False
        escaped = False
        end_idx: Optional[int] = None

        while i < n:
            ch = region[i]
            if escaped:
                escaped = False
                i += 1
                continue
            if ch == "\\":
                escaped = True
                i += 1
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                i += 1
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                i += 1
                continue

            if not in_single and not in_double:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end_idx = i
                        i += 1
                        break
            i += 1

        if end_idx is None:
            break

        actions.append(region[start:end_idx + 1].strip())
        pos = end_idx + 1

    return actions


def parse_actions_fixed(model_output: str, img_w: int, img_h: int) -> List[Dict[str, Any]]:
    extracted = extract_actions_balanced(model_output, max_actions=8)
    if not extracted:
        try:
            return parse_action_to_structure_output(
                model_output,
                factor=1000,
                origin_resized_height=img_h,
                origin_resized_width=img_w,
                model_type="qwen25vl",
            )
        except Exception:
            return []

    parsed_all: List[Dict[str, Any]] = []
    for act in extracted:
        mini = f"Thought:\nAction: {act}"
        try:
            parsed = parse_action_to_structure_output(
                mini,
                factor=1000,
                origin_resized_height=img_h,
                origin_resized_width=img_w,
                model_type="qwen25vl",
            )
            if parsed:
                parsed_all.extend(parsed)
        except Exception:
            continue
    return parsed_all


def merge_type_plus_enter(parsed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(parsed) < 2:
        return parsed
    a0, a1 = parsed[0], parsed[1]
    if (a0.get("action_type") or "").lower() != "type":
        return parsed
    if (a1.get("action_type") or "").lower() != "hotkey":
        return parsed
    ai1 = a1.get("action_inputs", {}) or {}
    key = str(ai1.get("key") or ai1.get("hotkey") or "").strip().lower()
    if key not in ("enter", "return"):
        return parsed
    ai0 = a0.get("action_inputs", {}) or {}
    content = str(ai0.get("content") or "")
    if not content.endswith("\\n") and not content.endswith("\n"):
        ai0["content"] = content + "\\n"
    a0["action_inputs"] = ai0
    return [a0] + parsed[2:]


# -----------------------------
# Execution (Playwright)
# -----------------------------
_KEY_ALIASES = {
    "enter": "Enter", "return": "Enter", "tab": "Tab", "escape": "Escape", "esc": "Escape",
    "backspace": "Backspace", "delete": "Delete", "space": "Space",
    "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft", "arrowright": "ArrowRight",
    "pageup": "PageUp", "pagedown": "PageDown", "home": "Home", "end": "End",
}
_MOD_ALIASES = {"ctrl": "Control", "control": "Control", "shift": "Shift", "alt": "Alt", "meta": "Meta", "cmd": "Meta", "command": "Meta"}


def normalize_hotkey_to_playwright(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    parts = [p.strip() for p in re.split(r"\s*\+\s*", k) if p.strip()]
    norm: List[str] = []
    for p in parts:
        pl = p.lower()
        if pl in _MOD_ALIASES:
            norm.append(_MOD_ALIASES[pl])
        elif pl in _KEY_ALIASES:
            norm.append(_KEY_ALIASES[pl])
        elif len(p) == 1 and p.isalpha():
            norm.append(p.upper())
        elif re.fullmatch(r"f\d{1,2}", pl):
            norm.append(pl.upper())
        else:
            norm.append(p)
    return "+".join(norm)


def _ensure_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _parse_box(v: Any) -> Optional[List[float]]:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    if isinstance(v, str):
        vv = ast.literal_eval(v)
        if isinstance(vv, (list, tuple)):
            return [float(x) for x in vv]
    return None


def _center_from_box(box: List[float], w: int, h: int) -> Tuple[int, int]:
    if len(box) >= 4:
        x = int(((box[0] + box[2]) / 2.0) * w)
        y = int(((box[1] + box[3]) / 2.0) * h)
        return x, y
    return int(box[0] * w), int(box[1] * h)


def _decode_escaped(s: str) -> str:
    try:
        return bytes(s, "utf-8").decode("unicode_escape")
    except Exception:
        return s


class ActionExecutor:
    def _move_click(self, page, x: int, y: int, button: str = "left", double: bool = False) -> None:
        page.mouse.move(x, y, steps=1)
        if double:
            page.mouse.dblclick(x, y, button=button)
        else:
            page.mouse.click(x, y, button=button)

    def execute(self, page, parsed_action: Dict[str, Any], img_w: int, img_h: int) -> Optional[Dict[str, Any]]:
        action_type = (parsed_action.get("action_type") or parsed_action.get("action") or "").lower().strip()
        action_inputs = _ensure_dict(parsed_action.get("action_inputs", {}))
        if not action_type:
            return None

        if action_type in ("click", "left_single"):
            box = _parse_box(action_inputs.get("start_box"))
            if box:
                x, y = _center_from_box(box, img_w, img_h)
                self._move_click(page, x, y)
                return {"type": "click", "x": x, "y": y}

        if action_type in ("left_double", "double_click"):
            box = _parse_box(action_inputs.get("start_box"))
            if box:
                x, y = _center_from_box(box, img_w, img_h)
                self._move_click(page, x, y, double=True)
                return {"type": "double_click", "x": x, "y": y}

        if action_type in ("right_single", "right_click"):
            box = _parse_box(action_inputs.get("start_box"))
            if box:
                x, y = _center_from_box(box, img_w, img_h)
                self._move_click(page, x, y, button="right")
                return {"type": "right_click", "x": x, "y": y}

        if action_type == "drag":
            sb = _parse_box(action_inputs.get("start_box"))
            eb = _parse_box(action_inputs.get("end_box"))
            if sb and eb:
                x1, y1 = _center_from_box(sb, img_w, img_h)
                x2, y2 = _center_from_box(eb, img_w, img_h)
                page.mouse.move(x1, y1, steps=1)
                page.mouse.down()
                page.mouse.move(x2, y2, steps=1)
                page.mouse.up()
                return {"type": "drag", "from": [x1, y1], "to": [x2, y2]}

        if action_type == "scroll":
            direction = (action_inputs.get("direction") or "").lower().strip()
            dx, dy = 0, 0
            if direction == "down":
                dy = 700
            elif direction == "up":
                dy = -700
            elif direction == "right":
                dx = 700
            elif direction == "left":
                dx = -700
            else:
                dy = 500
            page.mouse.wheel(dx, dy)
            return {"type": "scroll", "dx": dx, "dy": dy, "direction": direction}

        if action_type == "hotkey":
            raw = action_inputs.get("key") or action_inputs.get("hotkey") or ""
            key = normalize_hotkey_to_playwright(str(raw))
            if key:
                page.keyboard.press(key)
                return {"type": "hotkey", "key": key}

        if action_type == "type":
            content = _decode_escaped(str(action_inputs.get("content") or ""))
            if content.endswith("\\n"):
                content = content[:-2] + "\n"
            if content.endswith("\n"):
                page.keyboard.type(content[:-1])
                page.keyboard.press("Enter")
                return {"type": "type+enter", "content": content}
            page.keyboard.type(content)
            return {"type": "type", "content": content}

        if action_type == "wait":
            sec = float(action_inputs.get("duration") or 1.0)
            time.sleep(max(0.0, min(sec, 10.0)))
            return {"type": "wait", "seconds": sec}

        if action_type == "finished":
            return {"type": "finished", "content": action_inputs.get("content", "")}

        return {"type": "unhandled", "action_type": action_type, "inputs": action_inputs}


# -----------------------------
# Actor (UI-TARS) + LoRA
# -----------------------------
class ActorPolicy:
    """
    ✅ UI-TARS actor (Qwen2.5-VL) with LoRA trainable
    """
    def __init__(self, model_id: str, device: torch.device, rl_cfg: RLConfig):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)

        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        ).to(device)

        lora = LoraConfig(
            r=rl_cfg.lora_r,
            lora_alpha=rl_cfg.lora_alpha,
            lora_dropout=rl_cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(base, lora)
        self.model.train()

        eos = getattr(self.model.config, "eos_token_id", None)
        if eos is not None:
            self.model.generation_config.pad_token_id = eos

    @torch.no_grad()
    def sample_action(
        self,
        instruction: str,
        url: str,
        history: str,
        screenshot_path: str,
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
    ) -> Tuple[str, str, List[int]]:
        abs_path = os.path.abspath(screenshot_path)
        img = Image.open(abs_path).convert("RGB")

        # ✅ UI-TARS 风格 image 字段（你第二份就是这样）
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_ACTOR},
            {"role": "user", "content": [
                {"type": "text", "text": f"OBJECTIVE: {instruction}\nURL: {url}\n\nACTION_HISTORY:\n{history}"},
                {"type": "image", "image": f"file://{abs_path}"},
            ]},
        ]

        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(
            text=[prompt_text],
            images=[img],
            padding=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # RL 探索：默认采样。要更稳可以把 do_sample 改 False
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True)
        gen_kwargs.update(filter_sampling_kwargs(True, temperature, top_p, top_k))

        # gen_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_model = self.model.module if isinstance(self.model, DDP) else self.model
        gen_ids = gen_model.generate(**inputs, **gen_kwargs)
        in_ids = inputs["input_ids"]
        trimmed = gen_ids[:, in_ids.shape[1]:]

        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        model_out = (out_text[0] if out_text else "").strip()
        token_ids = trimmed[0].detach().cpu().tolist()
        return prompt_text, model_out, token_ids

    def compute_logprob_of_tokens(
        self,
        prompt_text: str,
        screenshot_path: str,
        gen_token_ids: List[int],
    ) -> torch.Tensor:
        """
        Teacher-forcing logprob for EXACT generated token ids
        """
        if not gen_token_ids:
            return torch.zeros((), device=self.device)

        img = Image.open(os.path.abspath(screenshot_path)).convert("RGB")

        prompt_inputs = self.processor(
            text=[prompt_text],
            images=[img],
            padding=True,
            return_tensors="pt",
        )
        prompt_inputs.pop("token_type_ids", None)
        prompt_inputs = {k: v.to(self.device) for k, v in prompt_inputs.items()}

        prompt_ids = prompt_inputs["input_ids"]  # [1, P]
        prompt_attn = prompt_inputs.get("attention_mask", torch.ones_like(prompt_ids))

        gen_ids = torch.tensor([gen_token_ids], device=self.device, dtype=torch.long)
        gen_attn = torch.ones_like(gen_ids, device=self.device)

        input_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        attention_mask = torch.cat([prompt_attn, gen_attn], dim=1)

        fw = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=prompt_inputs.get("pixel_values", None),
            image_grid_thw=prompt_inputs.get("image_grid_thw", None),
            use_cache=False,
        )
        logits = fw.logits  # [1, L, V]
        logp = F.log_softmax(logits[:, :-1, :], dim=-1)

        P = prompt_ids.shape[1]
        G = gen_ids.shape[1]
        if P <= 0:
            return torch.zeros((), device=self.device)

        pred_slice = logp[:, P - 1: P - 1 + G, :]                       # [1, G, V]
        tgt = input_ids[:, P:P + G]                                     # [1, G]
        gathered = pred_slice.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [1, G]
        return gathered.sum()


# -----------------------------
# Reward model (frozen)
# -----------------------------
class RewardModel:
    def __init__(self, model_id: str, device: torch.device):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)

        # reward 默认 Qwen3-VL
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        eos = getattr(self.model.config, "eos_token_id", None)
        if eos is not None:
            self.model.generation_config.pad_token_id = eos

    @torch.no_grad()
    def score(self, instruction: str, final_text: str, screenshot_paths: List[str]) -> Tuple[float, str]:
        imgs: List[Image.Image] = []
        content: List[dict] = []

        for pth in screenshot_paths:
            ap = os.path.abspath(pth)
            imgs.append(Image.open(ap).convert("RGB"))
            # ✅ 同样用 image 字段（更一致）
            content.append({"type": "image", "image": f"file://{ap}"})

        content.append({
            "type": "text",
            "text": f"INSTRUCTION:\n{instruction}\n\nFINAL_ANSWER:\n{final_text}\n\nReturn JSON only."
        })

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_REWARD},
            {"role": "user", "content": content},
        ]

        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt_text], images=imgs, padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # reward: greedy
        gen_ids = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        raw = (out[0] if out else "").strip()

        score = 1.0
        reason = "parse_fail"
        try:
            j = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            s = int(j.get("score", 1))
            score = float(max(1, min(5, s)))
            reason = str(j.get("reason", ""))[:200]
        except Exception:
            m = re.search(r"\b([1-5])\b", raw)
            if m:
                score = float(m.group(1))
                reason = "regex_fallback"
        return score, reason


class TaskGenPolicyFromReward:
    def __init__(self, reward_model: RewardModel):
        self.rm = reward_model

    @torch.no_grad()
    def generate_text_for_taskgen(self, user_prompt: str, cfg: TaskGenConfig) -> str:
        messages = [
            {"role": "system", "content": (
                "You are a web-task designer for a GUI agent.\n"
                "Return ONLY valid JSON, no markdown.\n"
                "Schema:\n"
                "{"
                "\"domain_category\":\"TRAVEL|SHOPPING|SERVICE|ENTERTAINMENT|INFORMATION\","
                "\"start_url\":\"https://...\","
                "\"instruction\":\"...\","
                "\"success_criteria\":\"...\","
                "\"tags\":[\"...\"]"
                "}\n"
            )},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        prompt_text = self.rm.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.rm.processor(text=[prompt_text], padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(self.rm.device) for k, v in inputs.items()}

        gen_kwargs = dict(max_new_tokens=cfg.max_new_tokens, do_sample=True)
        gen_kwargs.update(filter_sampling_kwargs(True, cfg.temperature, cfg.top_p, cfg.top_k))

        gen_ids = self.rm.model.generate(**inputs, **gen_kwargs)
        trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
        out = self.rm.processor.batch_decode(trimmed, skip_special_tokens=True)
        return (out[0] if out else "").strip()


# -----------------------------
# Episode runner + RL
# -----------------------------
class OnlineWebRL:
    def __init__(
        self,
        di: DistInfo,
        rl_cfg: RLConfig,
        browser_cfg: BrowserConfig,
        domain_policy: DomainPolicy,
        actor: ActorPolicy,
        reward_model: RewardModel,
        taskgen: TaskGenerator,
        writer: JsonlWriter,
    ):
        self.di = di
        self.rl_cfg = rl_cfg
        self.browser_cfg = browser_cfg
        self.domain_policy = domain_policy
        self.actor = actor
        self.rm = reward_model
        self.taskgen = taskgen
        self.writer = writer
        self.executor = ActionExecutor()

        if di.enabled:
            self.actor.model = DDP(
                self.actor.model,
                device_ids=[di.local_rank],
                output_device=di.local_rank,
                find_unused_parameters=True,
            )

        self.optim = torch.optim.AdamW(
            self.actor.model.parameters(),
            lr=rl_cfg.lr,
            weight_decay=rl_cfg.weight_decay,
        )

        self.baseline = 3.0

        ensure_dir(rl_cfg.screens_dir)
        ensure_dir(os.path.dirname(rl_cfg.out_jsonl) or ".")

    def _new_context(self, browser):
        context = browser.new_context(
            viewport={"width": self.browser_cfg.width, "height": self.browser_cfg.height},
            locale=self.browser_cfg.locale,
            timezone_id=self.browser_cfg.timezone_id,
            device_scale_factor=self.browser_cfg.device_scale_factor,
            java_script_enabled=True,
            has_touch=False,
        )
        context.set_default_timeout(self.browser_cfg.default_timeout_ms)
        context.set_default_navigation_timeout(self.browser_cfg.nav_timeout_ms)
        return context

    def _settle_after_action(self, page, ex: Dict[str, Any]) -> None:
        """
        ✅ 更稳：domcontentloaded + best-effort networkidle
        """
        if not ex:
            return
        t = ex.get("type", "")
        if t not in ("click", "double_click", "type+enter", "hotkey", "drag"):
            return

        try:
            page.wait_for_load_state("domcontentloaded", timeout=5_000)
        except Exception:
            pass
        try:
            page.wait_for_load_state("networkidle", timeout=3_500)
        except Exception:
            pass

        page.wait_for_timeout(120)

    def _execute_micro_batch(self, page, parsed: List[Dict[str, Any]], img_w: int, img_h: int) -> List[Dict[str, Any]]:
        executed_all: List[Dict[str, Any]] = []
        if not parsed:
            return executed_all

        start_url = page.url
        N = max(1, int(self.rl_cfg.max_actions_per_turn))

        for act in parsed[:N]:
            ex = self.executor.execute(page, act, img_w, img_h)
            if ex:
                executed_all.append(ex)
            if ex and ex.get("type") == "finished":
                break
            self._settle_after_action(page, ex or {})
            if page.url != start_url:
                break
        return executed_all

    def rollout_one(self, ep_idx: int, meta: Dict[str, Any]) -> Trajectory:
        instruction = meta["instruction"]
        start_url = meta["start_url"]
        domain_category = meta["domain_category"]

        steps: List[StepLog] = []
        final_text = ""
        reward = 1.0

        if not safe_domain(start_url, self.domain_policy):
            return Trajectory(instruction, start_url, domain_category, "Unsafe start_url", 1.0, steps, meta=meta)

        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(
                    headless=self.browser_cfg.headless,
                    args=[
                        f"--window-size={self.browser_cfg.width},{self.browser_cfg.height}",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                    ],
                )
            except Exception as e:
                return Trajectory(instruction, start_url, domain_category, f"Chromium launch error: {e}", 1.0, steps, meta=meta)

            context = self._new_context(browser)
            page = context.new_page()

            try:
                page.goto(start_url, wait_until="domcontentloaded", timeout=self.browser_cfg.nav_timeout_ms)
            except Exception as e:
                context.close()
                browser.close()
                return Trajectory(instruction, start_url, domain_category, f"Load Error: {e}", 1.0, steps, meta=meta)

            history = ""

            for t in range(self.rl_cfg.max_steps):
                screenshot_path = ""
                prompt_text = ""
                model_out = ""
                gen_token_ids: List[int] = []
                parsed: List[Dict[str, Any]] = []
                executed_all: List[Dict[str, Any]] = []
                err: Optional[str] = None

                try:
                    ss_bytes = safe_screenshot(page, self.browser_cfg.screenshot_timeout_ms)
                    screenshot_path = save_screenshot(ep_idx, t, ss_bytes, self.rl_cfg.screens_dir)
                    img_w, img_h = Image.open(screenshot_path).size

                    prompt_text, model_out, gen_token_ids = self.actor.sample_action(
                        instruction=instruction,
                        url=page.url,
                        history=clamp_history(history, self.rl_cfg.history_max_chars),
                        screenshot_path=screenshot_path,
                        temperature=self.rl_cfg.temperature,
                        top_p=self.rl_cfg.top_p,
                        top_k=self.rl_cfg.top_k,
                        max_new_tokens=self.rl_cfg.max_new_tokens,
                    )

                    parsed = parse_actions_fixed(model_out, img_w, img_h)
                    parsed = merge_type_plus_enter(parsed)

                    if not parsed:
                        final_text = extract_finished_content(model_out) or "No action parsed"
                        steps.append(StepLog(
                            t=t, url=page.url, screenshot_path=screenshot_path,
                            prompt_text=prompt_text, model_output_raw=model_out,
                            gen_token_ids=gen_token_ids,
                            parsed_actions=[], executed_all=[],
                            error=final_text
                        ))
                        break

                    executed_all = self._execute_micro_batch(page, parsed, img_w, img_h)
                    for ex in executed_all:
                        if ex and ex.get("type") == "finished":
                            final_text = ex.get("content", "") or extract_finished_content(model_out)
                            break

                except Exception as e:
                    err = f"Step error: {e}"

                steps.append(StepLog(
                    t=t, url=page.url, screenshot_path=screenshot_path,
                    prompt_text=prompt_text, model_output_raw=model_out,
                    gen_token_ids=gen_token_ids,
                    parsed_actions=parsed, executed_all=executed_all,
                    error=err
                ))

                history += (
                    f"\n[Step {t}] URL={page.url}\n"
                    f"MODEL_OUTPUT:\n{model_out}\n"
                    f"PARSED:\n{parsed}\n"
                    f"EXECUTED:\n{executed_all}\n"
                )
                history = clamp_history(history, self.rl_cfg.history_max_chars)

                if err:
                    final_text = err
                    break
                if final_text:
                    break

                try:
                    page.wait_for_load_state("domcontentloaded", timeout=2_500)
                except PlaywrightTimeoutError:
                    pass
                time.sleep(self.browser_cfg.step_settle_sec)

            context.close()
            browser.close()

        last_paths = [s.screenshot_path for s in steps if s.screenshot_path][-self.rl_cfg.reward_last_k_screens:]
        if last_paths:
            reward, reason = self.rm.score(instruction, final_text, last_paths)
            meta = dict(meta)
            meta["_reward_reason"] = reason

        return Trajectory(instruction, start_url, domain_category, final_text, reward, steps, meta=meta)

    def reinforce_update(self, traj: Trajectory) -> Tuple[float, float]:
        """
        ✅ 关键修复：逐 step backward 避免保留整条 trajectory 的计算图 -> OOM
        """
        R = float(traj.reward)
        adv = R - float(self.baseline)

        valid_steps = 0
        total_loss_val = 0.0

        # 统计有多少 step 会参与（用于 normalize，避免轨迹越长梯度越大）
        for s in traj.steps:
            if s.screenshot_path and s.prompt_text and s.gen_token_ids:
                valid_steps += 1

        if valid_steps == 0:
            self.baseline = self.rl_cfg.baseline_ema * self.baseline + (1.0 - self.rl_cfg.baseline_ema) * R
            return 0.0, adv

        scale = 1.0 / float(valid_steps)

        for s in traj.steps:
            if not s.screenshot_path or not s.prompt_text:
                continue
            if not s.gen_token_ids:
                continue

            lp = self.actor.compute_logprob_of_tokens(
                prompt_text=s.prompt_text,
                screenshot_path=s.screenshot_path,
                gen_token_ids=s.gen_token_ids,
            )

            # loss_step = -(adv) * lp * scale
            loss_step = -(adv) * lp * scale / float(self.rl_cfg.grad_accum_steps)

            if torch.isfinite(loss_step):
                loss_step.backward()
                total_loss_val += float(loss_step.detach().cpu().item())

            # ✅ 关键：每步后尽量释放缓存（可选）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.baseline = self.rl_cfg.baseline_ema * self.baseline + (1.0 - self.rl_cfg.baseline_ema) * R
        return total_loss_val, adv


    def train(self, num_episodes: int) -> None:
        recent_instructions: List[str] = []
        recent_meta: List[dict] = []

        self.optim.zero_grad(set_to_none=True)
        step_in_accum = 0

        for ep in range(self.di.rank, num_episodes, self.di.world_size):
            try:
                meta = self.taskgen.generate(recent_instructions=recent_instructions, recent_meta=recent_meta)
            except Exception as e:
                meta = {
                    "domain_category": "INFORMATION",
                    "start_url": "https://www.wikipedia.org/",
                    "instruction": "Open Wikipedia and find one fact. Return it as one line.",
                    "success_criteria": "Return one factual line.",
                    "tags": ["taskgen_exception"],
                    "_meta": {"err": str(e)[:200]},
                }

            recent_instructions.append(meta["instruction"])

            traj = self.rollout_one(ep, meta)
            loss_val, adv = self.reinforce_update(traj)
            step_in_accum += 1

            if step_in_accum >= self.rl_cfg.grad_accum_steps:
                if self.rl_cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.actor.model.parameters(), self.rl_cfg.grad_clip)
                self.optim.step()
                self.optim.zero_grad(set_to_none=True)
                step_in_accum = 0

            record = {
                "episode": ep,
                "rank": self.di.rank,
                "instruction": traj.instruction,
                "start_url": traj.start_url,
                "domain_category": traj.domain_category,
                "final_text": traj.final_text,
                "reward": traj.reward,
                "baseline": self.baseline,
                "adv": adv,
                "loss": loss_val,
                "meta": traj.meta,
                "steps": [asdict(s) for s in traj.steps],
            }
            self.writer.write(record)
            print(f"[R{self.di.rank:03d}] ep={ep} reward={traj.reward:.1f} adv={adv:.2f} loss={loss_val:.4f}", flush=True)


# -----------------------------
# Main
# -----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_jsonl", type=str, default="data_online_rl/rollouts.jsonl")
    ap.add_argument("--screens_dir", type=str, default="data_online_rl/screens")
    ap.add_argument("--headless", action="store_true", help="Run browser headless")
    ap.add_argument("--actor_id", type=str, default="ByteDance-Seed/UI-TARS-1.5-7B")
    ap.add_argument("--reward_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    di = setup_distributed()

    out_jsonl = add_rank_suffix(args.out_jsonl, di.rank) if di.enabled else args.out_jsonl
    screens_dir = add_rank_dir(args.screens_dir, di.rank) if di.enabled else args.screens_dir

    rl_cfg = RLConfig(
        actor_id=args.actor_id,
        reward_id=args.reward_id,
        out_jsonl=out_jsonl,
        screens_dir=screens_dir,
        seed=args.seed,
    )

    # ✅ 修复你原脚本的 headless bug：现在 headless 由参数决定
    browser_cfg = BrowserConfig(headless=bool(args.headless))
    domain_policy = DomainPolicy()

    ensure_dir(rl_cfg.screens_dir)
    ensure_dir(os.path.dirname(rl_cfg.out_jsonl) or ".")

    base_seed = rl_cfg.seed + di.rank * 10_000
    random.seed(base_seed)
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    device = torch.device(f"cuda:{di.local_rank}" if torch.cuda.is_available() else "cpu")

    reward_model = RewardModel(rl_cfg.reward_id, device=device)
    taskgen_policy = TaskGenPolicyFromReward(reward_model)

    taskgen_cfg = TaskGenConfig()
    entity_pool = EntityPool(seed=base_seed)
    taskgen = TaskGenerator(taskgen_policy, domain_policy, taskgen_cfg, entity_pool=entity_pool)

    actor = ActorPolicy(rl_cfg.actor_id, device=device, rl_cfg=rl_cfg)
    writer = JsonlWriter(rl_cfg.out_jsonl)

    trainer = OnlineWebRL(
        di=di,
        rl_cfg=rl_cfg,
        browser_cfg=browser_cfg,
        domain_policy=domain_policy,
        actor=actor,
        reward_model=reward_model,
        taskgen=taskgen,
        writer=writer,
    )

    trainer.train(num_episodes=args.num_episodes)
    cleanup_distributed(di)


if __name__ == "__main__":
    main()
