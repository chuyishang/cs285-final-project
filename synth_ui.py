#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
from difflib import SequenceMatcher

import torch
import torch.distributed as dist
from PIL import Image
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from ui_tars.action_parser import parse_action_to_structure_output

from archetypes import ARCHETYPES, Archetype, DomainCategory
from entity_pool import EntityPool

os.environ.setdefault("PW_TEST_SCREENSHOT_NO_FONTS_READY", "1")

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

@dataclass(frozen=True)
class BrowserConfig:
    width: int = 1280
    height: int = 720
    headless: bool = False
    nav_timeout_ms: int = 60_000
    default_timeout_ms: int = 10_000
    screenshot_timeout_ms: int = 10_000
    step_settle_sec: float = 0.6
    locale: str = "en-US"
    timezone_id: str = "America/New_York"
    device_scale_factor: int = 1

@dataclass(frozen=True)
class RunConfig:
    model_id: str = "ByteDance-Seed/UI-TARS-1.5-7B"
    max_steps: int = 100
    history_max_chars: int = 25000
    out_jsonl: str = "data/uitars_trajectories.jsonl"
    screens_dir: str = "data/uitars_screens"
    seed: int = 0
    max_actions_per_turn: int = 3
    wait_domcontentloaded_ms: int = 5_000
    wait_networkidle_ms: int = 3_500

@dataclass(frozen=True)
class TaskGenConfig:
    tries: int = 12
    candidates_per_try: int = 6
    max_new_tokens: int = 420
    temperature: float = 0.95
    top_p: float = 0.95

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

SYSTEM_PROMPT = r"""You are a GUI agent. You are given a task and your action history, with screenshots.
You need to perform the next action to complete the task.

Rules:
- Do NOT login or create accounts.
- Do NOT do checkout / payment or enter personal data.
- Prefer rejecting non-essential cookies when asked.
- Be concise.
- IMPORTANT: Output ONE action only (though the executor can handle multiple, you should not).
- If you want to submit, DO NOT output hotkey(enter) as a second action.
  Instead use: type(content='your query\n') as the single action.

Output Format:
Thought: <one short paragraph>
Action: <one action>

Action Space (Desktop):
click(start_box='(x,y)')
left_double(start_box='(x,y)')
right_single(start_box='(x,y)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
scroll(direction='up'|'down'|'left'|'right')
hotkey(key='Enter'|'Tab'|'Escape'|'ArrowDown'|'Control+L'|...)
type(content='...')   # If you want to submit, end content with \n
wait(duration='seconds')
finished(content='final answer or failure reason')
"""

TASKGEN_SYSTEM_PROMPT = """You are a web-task designer for a GUI agent that navigates websites using mouse and keyboard.

You will be given a SEED_SPEC (structured constraints) inside the user JSON.
You must produce ONE task that:
- strictly follows the schema
- strictly satisfies every constraint in SEED_SPEC
- is solvable in <= 20 steps on the website
- Specific and verifiable (the result can be read from the page)
- Does NOT require login / account creation
- Does NOT require checkout / payment or entering personal data
- IMPORTANT: The instruction MUST contain the exact substring seed_spec.required_entity.value
- If seed_spec.secondary_entity.value is non-empty, the instruction MUST also contain that exact substring

Return ONLY valid JSON (no markdown, no code fences), schema:
{
  "domain_category": "TRAVEL|SHOPPING|SERVICE|ENTERTAINMENT|INFORMATION",
  "start_url": "https://...",
  "instruction": "...",
  "success_criteria": "What the final answer should contain",
  "tags": ["short","tags"]
}
"""

@dataclass
class StepLog:
    t: int
    url: str
    screenshot_path: str
    model_output_raw: str
    parsed_actions: List[Dict[str, Any]]
    executed_all: List[Dict[str, Any]]
    error: Optional[str] = None

@dataclass
class Trajectory:
    instruction: str
    start_url: str
    domain_category: str
    final_text: str
    steps: List[StepLog]
    meta: Dict[str, Any] = field(default_factory=dict)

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
    p = pathlib.Path(out_dir) / f"episode_{ep:04d}" / f"step_{step:03d}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)

def _host_matches_domain_family(start_url: str, site_domain: str) -> bool:
    try:
        host = urlparse(start_url).netloc.lower().replace("www.", "")
    except Exception:
        return False
    sd = (site_domain or "").lower().replace("www.", "")
    return bool(sd) and host.endswith(sd)

class JsonlWriter:
    def __init__(self, path: str):
        self.path = path
        ensure_dir(os.path.dirname(path) or ".")

    def write(self, obj: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

class UiTarsPolicy:
    def __init__(self, model_id: str, local_rank: int = 0):
        device_map = {"": local_rank} if torch.cuda.is_available() else None

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map=device_map if device_map is not None else "auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

        eos = getattr(self.model.config, "eos_token_id", None)
        if eos is not None:
            self.model.generation_config.pad_token_id = eos

    @torch.inference_mode()
    def act(self, objective: str, url: str, history: str, screenshot_path: str) -> str:
        abs_path = os.path.abspath(screenshot_path)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"OBJECTIVE: {objective}\nURL: {url}\n\nACTION_HISTORY:\n{history}"},
                    {"type": "image", "image": f"file://{abs_path}"},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        img = Image.open(abs_path).convert("RGB")
        inputs = self.processor(
            text=[prompt],
            images=[img],
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=2560,
            do_sample=False,
        )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return (out_text[0] if out_text else "").strip()

    @torch.inference_mode()
    def generate_text(self, system_prompt: str, user_prompt: str, cfg: TaskGenConfig) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], padding=True, return_tensors="pt").to(self.model.device)

        generated = self.model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)
        return (out_text[0] if out_text else "").strip()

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

    def __init__(self, policy: UiTarsPolicy, domain_policy: DomainPolicy, cfg: TaskGenConfig, entity_pool: EntityPool):
        self.policy = policy
        self.domain_policy = domain_policy
        self.cfg = cfg
        self.entity_pool = entity_pool

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        a = " ".join((a or "").lower().split())
        b = " ".join((b or "").lower().split())
        return SequenceMatcher(a=a, b=b).ratio()

    def _too_similar(self, instr: str, recent: List[str], threshold: float = 0.86) -> bool:
        return any(self._similarity(instr, r) >= threshold for r in recent[-50:])

    def _valid_instruction(self, instr: str) -> bool:
        if not instr or len(instr) > 280:
            return False
        low = instr.lower()
        return not any(re.search(p, low) for p in self.BANNED_PATTERNS)

    @staticmethod
    def _contains_literal(instr: str, literal: str) -> bool:
        if not instr or not literal:
            return False
        instr_n = re.sub(r"\s+", " ", instr.strip())
        lit_n = re.sub(r"\s+", " ", literal.strip())
        return lit_n in instr_n

    @staticmethod
    def _extract_json_object(s: str) -> Optional[dict]:
        if not s:
            return None
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        chunk = s[start:end + 1]
        return json.loads(chunk)

    def _score(self, instr: str, recent: List[str]) -> float:
        sc = 0.0
        sc += 2.0 if not self._too_similar(instr, recent) else -5.0
        verify_terms = ["report", "find", "title", "rating", "price", "version", "compare", "summary", "list", "policy"]
        sc += 0.25 * sum(1 for t in verify_terms if t in instr.lower())
        L = len(instr)
        if 60 <= L <= 200:
            sc += 1.0
        elif L < 40:
            sc -= 0.5
        return sc

    def _pick_category_balanced(self, recent_meta: List[dict]) -> DomainCategory:
        cats = sorted(self.domain_policy.categories)
        counts = {c: 0 for c in cats}
        for m in recent_meta[-500:]:
            c = (m.get("domain_category") or "").upper().strip()
            if c in counts:
                counts[c] += 1
        min_cnt = min(counts.values())
        cands = [c for c, v in counts.items() if v == min_cnt]
        return random.choice(cands)

    def _pick_site_domain_balanced(self, cat: DomainCategory, recent_meta: List[dict]) -> str:
        domains = list(self.domain_policy.mind2web_domains[cat])
        counts = {d: 0 for d in domains}
        for m in recent_meta[-500:]:
            if (m.get("domain_category") or "").upper().strip() != cat:
                continue
            sd = (m.get("site_hint") or "").lower().replace("www.", "")
            for d in domains:
                if sd.endswith(d.replace("www.", "")):
                    counts[d] += 1
        min_cnt = min(counts.values()) if counts else 0
        cands = [d for d, v in counts.items() if v == min_cnt] or domains
        return random.choice(cands)

    def _pick_archetype_balanced(self, cat: DomainCategory, recent_meta: List[dict]) -> Archetype:
        pool = ARCHETYPES[cat]
        counts = {a.id: 0 for a in pool}
        for m in recent_meta[-1000:]:
            if (m.get("domain_category") or "").upper().strip() != cat:
                continue
            aid = m.get("archetype_id")
            if aid in counts:
                counts[aid] += 1
        min_cnt = min(counts.values()) if counts else 0
        cands = [a for a in pool if counts.get(a.id, 0) == min_cnt] or pool
        return random.choice(cands)

    def _seed_spec(
        self,
        cat: DomainCategory,
        site_domain: str,
        arch: Archetype,
        required_entity: dict,
        secondary_entity: dict,
    ) -> SeedSpec:
        targets = [{"field": t.field, "where": t.where} for t in arch.default_targets] or [
            {"field": "fact", "where": "any"}
        ]
        return {
            "domain_category": cat,
            "allowed_domains": list(self.domain_policy.mind2web_domains[cat]),
            "site_hint": site_domain,
            "start_url_hint": domain_to_start_url(site_domain),
            "archetype_id": arch.id,
            "required_interactions": list(arch.required_interactions),
            "section_hints": list(arch.section_hints),
            "targets": targets,
            "answer_format": "Return a single-line answer with the requested fields, separated by ' | '.",
            "constraints": {"max_steps": 20, "no_login": True, "no_payment": True, "no_personal_data": True},
            "required_entity": required_entity,
            "secondary_entity": secondary_entity,
        }

    def generate(self, recent_instructions: List[str], recent_meta: Optional[List[dict]] = None) -> Dict[str, Any]:
        recent_meta = recent_meta or []

        cat = self._pick_category_balanced(recent_meta)
        site_domain = self._pick_site_domain_balanced(cat, recent_meta)
        arch = self._pick_archetype_balanced(cat, recent_meta)

        ent = self.entity_pool.sample_for_category(cat)
        required_entity = {"type": ent.type, "value": ent.value}

        secondary_entity = {"type": "", "value": ""}
        if cat == "SERVICE":
            t2, v2 = self.entity_pool.sample_service_secondary()
            secondary_entity = {"type": t2, "value": v2}

        seed_spec = self._seed_spec(cat, site_domain, arch, required_entity, secondary_entity)

        user_prompt = json.dumps(
            {
                "seed_spec": seed_spec,
                "recent_instructions": recent_instructions[-15:],
                "banned_patterns": self.BANNED_PATTERNS,
            },
            ensure_ascii=False,
        )

        best: Optional[Dict[str, Any]] = None
        best_score = -1e9
        last_raw: Optional[str] = None

        for _ in range(self.cfg.tries):
            for _ in range(self.cfg.candidates_per_try):
                raw = self.policy.generate_text(TASKGEN_SYSTEM_PROMPT, user_prompt, self.cfg)
                last_raw = raw

                try:
                    cand = self._extract_json_object(raw)
                except Exception:
                    continue
                if not isinstance(cand, dict):
                    continue

                cand_cat = str(cand.get("domain_category", "")).upper().strip()
                if cand_cat != cat:
                    continue

                start_url = normalize_url(str(cand.get("start_url", "")).strip())
                if not start_url or not safe_domain(start_url, self.domain_policy):
                    continue
                if not _host_matches_domain_family(start_url, site_domain):
                    continue

                instr = str(cand.get("instruction", "")).strip()
                if not self._valid_instruction(instr):
                    continue

                if not self._contains_literal(instr, required_entity["value"]):
                    continue
                if secondary_entity["value"] and not self._contains_literal(instr, secondary_entity["value"]):
                    continue

                score = self._score(instr, recent_instructions)
                if score > best_score:
                    best_score = score
                    best = {
                        "domain_category": cand_cat,
                        "start_url": start_url,
                        "instruction": instr,
                        "success_criteria": str(cand.get("success_criteria", "")).strip(),
                        "tags": cand.get("tags") if isinstance(cand.get("tags"), list) else [],
                        "_meta": {
                            "archetype_id": arch.id,
                            "site_hint": site_domain,
                            "seed_spec": seed_spec,
                            "required_entity": required_entity,
                            "secondary_entity": secondary_entity,
                        },
                    }

            if best is not None:
                return best

        raise RuntimeError(
            "TaskGenerator failed after "
            f"{self.cfg.tries} tries x {self.cfg.candidates_per_try} candidates. "
            f"Last model output (truncated): {(last_raw or '')[:800]}"
        )

_ACTION_NAMES = (
    "click", "left_double", "right_single", "drag", "scroll", "hotkey", "type", "wait", "finished"
)

_ACTION_START_RE = re.compile(
    r"(?i)\b(" + "|".join(re.escape(a) for a in _ACTION_NAMES) + r")\s*\("
)

def _find_action_region(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"(?i)\bAction\s*:\s*", text)
    if m:
        return text[m.end():]
    return text

def extract_actions_balanced(model_output: str, max_actions: int = 8) -> List[str]:
    if not model_output:
        return []

    text = model_output.replace("[EOS]", "").strip()
    region = _find_action_region(text).strip()
    if not region:
        return []

    actions: List[str] = []
    pos = 0
    n = len(region)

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

        act = region[start:end_idx + 1].strip()
        actions.append(act)
        pos = end_idx + 1

    return actions

def parse_actions_fixed(model_output: str, img_w: int, img_h: int) -> List[Dict[str, Any]]:
    if not model_output:
        return []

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

    key = ""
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
                time.sleep(0.12)
                return {"type": "click", "x": x, "y": y}

        if action_type in ("left_double", "double_click"):
            box = _parse_box(action_inputs.get("start_box"))
            if box:
                x, y = _center_from_box(box, img_w, img_h)
                self._move_click(page, x, y, double=True)
                time.sleep(0.12)
                return {"type": "double_click", "x": x, "y": y}

        if action_type in ("right_single", "right_click"):
            box = _parse_box(action_inputs.get("start_box"))
            if box:
                x, y = _center_from_box(box, img_w, img_h)
                self._move_click(page, x, y, button="right")
                time.sleep(0.12)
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
                time.sleep(0.18)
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

class EpisodeRunner:
    def __init__(
        self,
        run_cfg: RunConfig,
        browser_cfg: BrowserConfig,
        domain_policy: DomainPolicy,
        policy: UiTarsPolicy,
        taskgen: TaskGenerator,
        writer: JsonlWriter,
    ):
        self.run_cfg = run_cfg
        self.browser_cfg = browser_cfg
        self.domain_policy = domain_policy
        self.policy = policy
        self.taskgen = taskgen
        self.writer = writer
        self.executor = ActionExecutor()
        ensure_dir(run_cfg.screens_dir)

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
        if not ex:
            return
        t = ex.get("type", "")
        if t not in ("click", "double_click", "type+enter", "hotkey", "drag"):
            return

        try:
            page.wait_for_load_state("domcontentloaded", timeout=self.run_cfg.wait_domcontentloaded_ms)
        except Exception:
            pass

        try:
            page.wait_for_load_state("networkidle", timeout=self.run_cfg.wait_networkidle_ms)
        except Exception:
            pass

        page.wait_for_timeout(120)

    def _execute_micro_batch(
        self,
        page,
        parsed: List[Dict[str, Any]],
        img_w: int,
        img_h: int,
    ) -> List[Dict[str, Any]]:
        executed_all: List[Dict[str, Any]] = []
        if not parsed:
            return executed_all

        start_url = page.url
        N = max(1, int(self.run_cfg.max_actions_per_turn))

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

    def run_one(self, ep_idx: int, meta: Dict[str, Any]) -> Trajectory:
        instruction = meta["instruction"]
        start_url = meta["start_url"]
        domain_category = meta["domain_category"]

        if not safe_domain(start_url, self.domain_policy):
            raise RuntimeError(f"Unsafe start_url: {start_url}")

        steps: List[StepLog] = []
        final_text = ""

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=self.browser_cfg.headless,
                args=[
                    f"--window-size={self.browser_cfg.width},{self.browser_cfg.height}",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            context = self._new_context(browser)
            page = context.new_page()

            try:
                page.goto(start_url, wait_until="domcontentloaded", timeout=self.browser_cfg.nav_timeout_ms)
            except Exception as e:
                final_text = f"Load Error: {e}"
                context.close()
                browser.close()
                return Trajectory(instruction, start_url, domain_category, final_text, steps, meta=meta.get("_meta", {}))

            history = ""

            for t in range(self.run_cfg.max_steps):
                screenshot_path = ""
                model_out = ""
                parsed: List[Dict[str, Any]] = []
                executed_all: List[Dict[str, Any]] = []
                err: Optional[str] = None

                try:
                    ss_bytes = page.screenshot(
                        timeout=self.browser_cfg.screenshot_timeout_ms,
                        scale="css",
                        animations="disabled",
                    )
                    screenshot_path = save_screenshot(ep_idx, t, ss_bytes, self.run_cfg.screens_dir)
                    img_w, img_h = Image.open(screenshot_path).size

                    model_out = self.policy.act(
                        objective=instruction,
                        url=page.url,
                        history=clamp_history(history, self.run_cfg.history_max_chars),
                        screenshot_path=screenshot_path,
                    )

                    parsed = parse_actions_fixed(model_out, img_w, img_h)
                    parsed = merge_type_plus_enter(parsed)

                    if not parsed:
                        final_text = extract_finished_content(model_out) or "No action parsed"
                        steps.append(
                            StepLog(
                                t=t,
                                url=page.url,
                                screenshot_path=screenshot_path,
                                model_output_raw=model_out,
                                parsed_actions=[],
                                executed_all=[],
                                error=final_text,
                            )
                        )
                        break

                    executed_all = self._execute_micro_batch(page, parsed, img_w, img_h)

                    for ex in executed_all:
                        if ex and ex.get("type") == "finished":
                            final_text = ex.get("content", "") or extract_finished_content(model_out)
                            break

                except Exception as e:
                    err = f"Step error: {e}"

                steps.append(
                    StepLog(
                        t=t,
                        url=page.url,
                        screenshot_path=screenshot_path,
                        model_output_raw=model_out,
                        parsed_actions=parsed,
                        executed_all=executed_all,
                        error=err,
                    )
                )

                history += (
                    f"\n[Step {t}] URL={page.url}\n"
                    f"MODEL_OUTPUT:\n{model_out}\n"
                    f"PARSED:\n{parsed}\n"
                    f"EXECUTED:\n{executed_all}\n"
                )
                history = clamp_history(history, self.run_cfg.history_max_chars)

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

        if not final_text:
            final_text = "Max steps reached"

        return Trajectory(instruction, start_url, domain_category, final_text, steps, meta=meta.get("_meta", {}))

    def run_many(self, num_episodes: int, rank: int, world_size: int) -> None:
        recent_instructions: List[str] = []
        recent_meta: List[dict] = []

        for ep in range(rank, num_episodes, world_size):
            meta = self.taskgen.generate(recent_instructions=recent_instructions, recent_meta=recent_meta)

            recent_instructions.append(meta["instruction"])
            if "_meta" in meta:
                recent_meta.append({
                    "domain_category": meta.get("domain_category"),
                    "site_hint": meta["_meta"].get("site_hint"),
                    "archetype_id": meta["_meta"].get("archetype_id"),
                    "required_entity": meta["_meta"].get("required_entity", {}),
                    "secondary_entity": meta["_meta"].get("secondary_entity", {}),
                })

            traj = self.run_one(ep, meta)

            record = {
                "episode": ep,
                "instruction": traj.instruction,
                "start_url": traj.start_url,
                "domain_category": traj.domain_category,
                "final_text": traj.final_text,
                "meta": traj.meta,
                "steps": [asdict(s) for s in traj.steps],
            }
            self.writer.write(record)
            print(f"[R{rank:03d}] Episode {ep} saved. final_text={traj.final_text!r}", flush=True)

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_episodes", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_jsonl", type=str, default="data_task_111_V2/uitars_trajectories.jsonl")
    ap.add_argument("--screens_dir", type=str, default="data_task_111_v2/uitars_screens")
    ap.add_argument("--headless", action="store_true", help="Run browser headless")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    di = setup_distributed()

    out_jsonl = add_rank_suffix(args.out_jsonl, di.rank) if di.enabled else args.out_jsonl
    screens_dir = add_rank_dir(args.screens_dir, di.rank) if di.enabled else args.screens_dir

    run_cfg = RunConfig(out_jsonl=out_jsonl, screens_dir=screens_dir, seed=args.seed)
    browser_cfg = BrowserConfig(headless=bool(args.headless))
    domain_policy = DomainPolicy()

    ensure_dir(run_cfg.screens_dir)
    ensure_dir(os.path.dirname(run_cfg.out_jsonl) or ".")

    base_seed = run_cfg.seed + di.rank * 10_000
    random.seed(base_seed)
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    policy = UiTarsPolicy(run_cfg.model_id, local_rank=di.local_rank)

    taskgen_cfg = TaskGenConfig()
    entity_pool = EntityPool(seed=base_seed)
    taskgen = TaskGenerator(policy, domain_policy, taskgen_cfg, entity_pool=entity_pool)

    writer = JsonlWriter(run_cfg.out_jsonl)

    runner = EpisodeRunner(
        run_cfg=run_cfg,
        browser_cfg=browser_cfg,
        domain_policy=domain_policy,
        policy=policy,
        taskgen=taskgen,
        writer=writer,
    )

    runner.run_many(num_episodes=args.num_episodes, rank=di.rank, world_size=di.world_size)
    cleanup_distributed(di)

if __name__ == "__main__":
    main()
