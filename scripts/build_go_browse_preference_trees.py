"""
build_go_browse_preference_trees.py

Builds a step-level typed contrastive preference dataset from go-browse rollouts.

KEY CONTRIBUTION vs existing datasets (including go-browse itself):
  Existing datasets only have trajectory-level labels (success / fail).
  This dataset produces typed, step-level contrastive pairs derived from the
  same rollouts — no extra annotation required.

  At every node on the gold path we ask:
    "What was the correct action here, and what were all the wrong ones —
     and HOW wrong were they?"

NEGATIVE TYPE TAXONOMY (derived purely from graph structure, no LLM needed):
  ┌──────────────────┬──────────────────────────────────────────────────────┐
  │ self_loop        │ Action leaves agent in the same state (stuck/noop)   │
  │ easy_negative    │ Leads to a state never seen in ANY successful traj   │
  │ hard_negative    │ Leads to a real/visited state but wrong branch        │
  │                  │ (appears in other successful trajs, not next on gold) │
  │ detour_negative  │ Eventually reaches goal region but path is longer     │
  │                  │ than gold (roundabout route)                          │
  └──────────────────┴──────────────────────────────────────────────────────┘

OUTPUT FORMAT per task (one JSON line in <domain>_preference_trees.jsonl):
  {
    "goal": "...",
    "domain": "shopping",
    "gold_path": ["S_abc", "S_def", "S_ghi"],       # positive trajectory
    "negative_paths": [[...], [...]],                 # full failed trajectories
                                                      # (backward compat)
    "nodes": { state_id: { url, obs_snippet, obs_visible_snippet,
                            screenshot_path } },
    "edges": [ { from, to, action, all_actions,
                 is_gold_edge, num_trajectories } ],

    # ── NEW: step-level contrastive pairs ───────────────────────────────────
    "local_steps": [
      {
        "step_index":        0,
        "state_id":          "S_abc",
        "url":               "...",
        "screenshot_path":   "screenshots/S_abc.png",
        "gold_action":       "click('43')",
        "gold_next_state":   "S_def",

        "negative_actions": [
          {
            "action":          "click('45')",
            "next_state":      "S_xyz",
            "next_state_url":  "...",
            "next_screenshot": "screenshots/S_xyz.png",
            "negative_type":   "easy_negative",
            "reason":          "next state never reached goal in any trajectory",
            "detour_length":   null
          },
          ...
        ],

        "num_negatives":   3,
        "neg_type_counts": {
          "self_loop": 1, "easy_negative": 1,
          "hard_negative": 0, "detour_negative": 1
        }
      }
    ],

    "dataset_stats": {
      "num_local_steps":  2,
      "total_neg_actions": 5,
      "neg_type_totals":  { ... },
      "has_all_neg_types": false
    }
  }
"""

import os
import sys
import json
import glob
import hashlib
import argparse
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple
import pyarrow.parquet as pq

from go_browse_paths import (
    DEFAULT_GO_BROWSE_DATA_DIR,
    DEFAULT_PREFERENCE_TREES_DIR,
)


# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR          = DEFAULT_GO_BROWSE_DATA_DIR
OUTPUT_DIR        = DEFAULT_PREFERENCE_TREES_DIR
DOMAIN_FILTER     = None       # e.g. "shopping" — None = all domains
MAX_TASKS         = None       # cap tasks per domain for dev runs
MIN_TRAJ_PER_TASK = 2          # tasks with < N trajs have no branching, skip them
_OBS_SNIPPET_LEN_RAW = int(os.environ.get("GO_BROWSE_OBS_SNIPPET_LEN", "0"))
OBS_SNIPPET_LEN: Optional[int] = _OBS_SNIPPET_LEN_RAW if _OBS_SNIPPET_LEN_RAW > 0 else None
                               # chars of axtree to STORE in node metadata.
                               # None/0 means store full raw and visible accessibility trees.
                               # state ID is hashed from URL + visible axtree, raw fallback.
MAX_NEG_PER_STEP  = 2          # 0 or negative via CLI means uncapped
DETOUR_THRESHOLD  = 1          # min extra steps vs gold to count as detour

# Actions that genuinely cannot change page state.
# Only these are classified as true self-loops when hash is unchanged.
# click/fill/select_option with unchanged hash = hash collision, not self-loop.
TRUE_NOOP_PREFIXES = ("noop(", "scroll(", "wait(")

# Terminal actions that END a trajectory.
# These signal that the agent has finished and is reporting its answer.
# They do not cause a browser state change, so any step recorded AFTER one
# of these in the raw data is noise from the agent idling post-completion.
# The trajectory should be truncated at (and including) the step where
# one of these actions was taken — that step is the true terminal state.
TERMINAL_ACTION_PREFIXES = ("send_msg_to_user(", "report(", "answer(")


def normalize_max_neg_per_step(value: Optional[int]) -> Optional[int]:
    """Treat 0/negative values as uncapped."""
    if value is None:
        return None
    return value if value > 0 else None


def is_terminal_action(action: str) -> bool:
    """True if this action ends the trajectory (agent is reporting its answer)."""
    return action.strip().lower().startswith(TERMINAL_ACTION_PREFIXES)


# ── Helpers ────────────────────────────────────────────────────────────────────

import re as _re

def extract_current_url(axtree: str, fallback_url: str) -> str:
    """
    Extract the real current page URL from the axtree RootWebArea line.

    go-browse stores the starting root URL in node_data.node_url, not the
    current page URL. The actual URL the agent is on is always in the first
    line of axtree_visible_only_txt:
        RootWebArea 'Page title', focused, url='https://actual-url'

    This is critical for domains like OpenStreetMap where the URL fragment
    (#map=8/42.896/-75.108) encodes state that is invisible in the axtree
    text but visible in the screenshot.
    """
    first_line = axtree.split(chr(10))[0] if axtree else ""
    m = _re.search(r"url='([^']+)'", first_line)
    return m.group(1) if m else fallback_url


# Patterns in the axtree that reflect session state, not page structure.
# These are stripped before hashing so agents starting from "the same page"
# but with different cart counts / wish list counts / loading spinners hash
# to the same state ID and can share negatives across trajectories.
_SESSION_NOISE_PATTERNS = [
    # DOM accessibility node IDs like [222], [1862] — assigned per browser
    # session and differ between agents on identical pages.
    (_re.compile(r'\[\d+\]'), '[N]'),
    # Wish list item count:  "My Wish List 3 items" → "My Wish List"
    (_re.compile(r"My Wish List \d+ items?"), "My Wish List"),
    # Inline StaticText counts like '1 item' inside links
    (_re.compile(r"StaticText '\d+ items?'"), "StaticText 'N items'"),
    # Cart item count:  "My Cart (2)" or "2 items in cart" → normalized
    (_re.compile(r"\d+ items? in cart"), "N items in cart"),
    (_re.compile(r"My Cart \(\d+\)"), "My Cart"),
    # Loading spinners: busy=1 attribute and Loading... image alt text
    (_re.compile(r"busy=1"), "busy=0"),
    (_re.compile(r"image 'Loading\.\.\.'[^\t]*"), ""),
    # Relative timestamps change between otherwise identical page visits.
    (_re.compile(r"\b\d+\s+(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s+ago\b"), "N time ago"),
    # OSM map fragment numbers change on every zoom/pan — already handled
    # by using the actual URL, but normalize coordinate precision too
    (_re.compile(r"(#map=\d+/[\d.]+/)[\d.]+"), r"\g<1>0"),
]


def normalize_axtree(axtree: str) -> str:
    """
    Strip session-variable noise from axtree before hashing.

    Two visits to the same page that differ only in wish list count, cart
    count, or loading state should hash to the same state ID so their
    trajectories can share negatives.
    """
    text = axtree
    for pattern, replacement in _SESSION_NOISE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def make_state_id(actual_url: str, full_axtree: str) -> str:
    """
    Deterministic content-addressed state ID.
    Uses the ACTUAL current URL (from axtree RootWebArea) + session-normalized
    axtree content.

    Normalization strips counts, spinners, and other session noise so agents
    visiting the same page in different session states hash to the same ID
    and can share negatives across trajectories.
    """
    normalized = normalize_axtree(full_axtree)
    return "S_" + hashlib.md5((actual_url + normalized).encode()).hexdigest()[:10]


def is_true_noop(action: str) -> bool:
    """
    True only for actions incapable of changing page state.
    click/fill/select_option CAN change state even if the hash looks
    identical after — that means the observable axtree didn't change,
    which is a real UI state (e.g. selected dropdown still on same page),
    not a script error.
    """
    return action.strip().lower().startswith(TRUE_NOOP_PREFIXES)


def bfs_shortest_path_length(
    start:     str,
    targets:   Set[str],
    adjacency: Dict[str, Set[str]],
) -> Optional[int]:
    """
    BFS over the rollout graph from `start`.
    Returns shortest hop count to any state in `targets`, or None if
    unreachable. Used to compute detour length.
    """
    if start in targets:
        return 0
    visited = {start}
    queue   = deque([(start, 0)])
    while queue:
        node, dist = queue.popleft()
        for nbr in adjacency.get(node, set()):
            if nbr in targets:
                return dist + 1
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, dist + 1))
    return None


# ── Negative type classifier ───────────────────────────────────────────────────

def classify_negative(
    from_state:        str,
    action:            str,
    to_state:          str,
    gold_next_state:   str,
    successful_states: Set[str],
    goal_terminal:     str,
    gold_remaining:    int,
    adjacency:         Dict[str, Set[str]],
) -> Tuple[str, str, Optional[int]]:
    """
    Classify a single negative action at a gold-path state.
    Returns (negative_type, reason, detour_length).

    Priority order:
      1. self_loop       — agent went nowhere
      2. easy_negative   — destination never appeared in any successful traj
      3. hard_negative   — destination is a real page but wrong branch
      4. detour_negative — leads toward goal but costs more steps than gold
      5. easy_negative   — fallback: destination unreachable from here
    """
    # 1. Self-loop — but ONLY if the action is a genuine noop type.
    #    If to_state == from_state after a click/fill/select_option, that means
    #    the action ran but the observable axtree didn't change — the agent
    #    is genuinely stuck or the UI updated in a non-visible way.
    #    We distinguish:
    #      - true noop (noop/scroll/wait): always a self-loop
    #      - interactive action (click/fill/select): mark as "stuck" self-loop
    #        but include the action type in the reason so it is inspectable
    if to_state == from_state:
        if is_true_noop(action):
            reason = "explicit noop/scroll/wait — agent did nothing"
        else:
            reason = (
                f"{action.split(chr(40))[0]}() ran but page state unchanged — "
                f"possible UI that did not respond or action had no visible effect"
            )
        return ("self_loop", reason, None)

    # 2. Easy negative — dead end, never on any winning path
    if to_state not in successful_states:
        return (
            "easy_negative",
            "next state never reached goal in any successful trajectory",
            None,
        )

    # 3. Hard negative — real page, but wrong decision at this branch point.
    #    This is the richest signal: agent is on familiar territory but chose
    #    the wrong link/button at the critical fork.
    if to_state != gold_next_state:
        return (
            "hard_negative",
            (
                f"leads to a state visited in successful trajectories "
                f"but is not the correct next step (gold→{gold_next_state[:12]})"
            ),
            None,
        )

    # 4. Detour — path from to_state to goal exists but is longer than gold
    dist = bfs_shortest_path_length(to_state, {goal_terminal}, adjacency)
    if dist is not None:
        extra = dist - gold_remaining
        if extra >= DETOUR_THRESHOLD:
            return (
                "detour_negative",
                f"leads toward goal but {extra} extra step(s) vs gold path",
                extra,
            )
        # Same length, different route — still a hard negative
        return (
            "hard_negative",
            "alternate route of equal length to gold — different branch",
            None,
        )

    # 5. Fallback
    return (
        "easy_negative",
        "destination unreachable from this state in the observed graph",
        None,
    )


# ── Domain-level cross-task negative index ────────────────────────────────────

class DomainIndex:
    """
    Accumulates (action, next_state) pairs seen FROM every state across ALL
    tasks in a domain.  Used to find cross-task negatives for gold-path states
    that have zero within-task alternatives.

    Design rationale
    ────────────────
    A web state (e.g. the Shopping Cart page) is visited by many different
    tasks pursuing different goals.  All of those visits produce (action,
    next_state) observations that are valid negatives for any OTHER task whose
    gold path passes through that same state — because the gold action for
    THAT task is different.

    This directly solves the trajectory-dropout sparsity problem: deep gold-
    path states that only one trajectory ever reached still get negatives
    mined from the broader domain pool.

    Cross-task negatives are always tagged "negative_source": "cross_task"
    in the output so researchers can filter or weight them separately.
    """

    def __init__(self):
        # state_id → list of (action, to_state_id) seen across all tasks
        # Using a list-of-unique-pairs structure for fast lookup
        self._index:    Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._seen:     Dict[str, Set[Tuple[str, str]]]  = defaultdict(set)
        # state_id → screenshot_path and url (for metadata in output)
        self._node_meta: Dict[str, dict] = {}

    def register_tree(self, tree: "TaskTree"):
        """
        Called after each TaskTree is built.  Indexes every (from, action, to)
        triple observed in that task so other tasks can draw on it.
        """
        for (from_id, to_id), entry in tree._edge_map.items():
            for action in entry["all_actions"]:
                pair = (action, to_id)
                if pair not in self._seen[from_id]:
                    self._seen[from_id].add(pair)
                    self._index[from_id].append(pair)
        # Absorb node metadata (url, screenshot) for any new states
        for sid, meta in tree.nodes.items():
            if sid not in self._node_meta:
                self._node_meta[sid] = meta

    def get_any_negative(
        self,
        state_id:    str,
        gold_next:   str,
        exclude_pairs: Set[Tuple[str, str]],
        max_count:   Optional[int] = 1,
        skip_states: Optional[Set[str]] = None,
    ) -> List[dict]:
        """
        Last-resort fallback: sample any (action, next_state) pair from the
        domain index that is NOT gold_next and NOT already covered.

        CRITICAL FIX: Only returns negatives where to_state has a screenshot
        in the domain index. This ensures all negatives are usable for training.

        skip_states: to_state IDs already returned in previous sampled calls
        for this task — enforces diversity so all 7 steps don't get the same
        action pointing to the same screenshot.

        Used only when a gold state has zero negatives after both within-task
        and cross-task passes — i.e. the state is so common/isolated that
        every observed transition from it leads to gold_next.
        """
        if skip_states is None:
            skip_states = set()
        results = []
        # Scan all states in the index, not just the current one
        for sid, pairs in self._index.items():
            if sid == state_id:
                continue  # skip self — we already exhausted those
            for (action, to_state) in pairs:
                if to_state == gold_next:
                    continue
                if (action, to_state) in exclude_pairs:
                    continue
                if to_state in skip_states:
                    continue
                # CRITICAL: Only use states that have screenshots in domain index
                meta = self._node_meta.get(to_state, {})
                screenshot = meta.get("screenshot_path")
                if not screenshot:  # Skip if no screenshot
                    continue
                results.append({
                    "action":          action,
                    "to_state":        to_state,
                    "next_screenshot": screenshot,
                    "next_url":        meta.get("url", ""),
                    "next_obs":         meta.get("obs_snippet", ""),
                    "next_obs_visible": meta.get("obs_visible_snippet", ""),
                })
                if max_count is not None and len(results) >= max_count:
                    return results
        return results

    def get_cross_task_negatives(
        self,
        state_id:        str,
        gold_next:       str,
        within_task_pairs: Set[Tuple[str, str]],
        max_count:       Optional[int] = MAX_NEG_PER_STEP,
    ) -> List[dict]:
        """
        Return up to (action, next_state) pairs from OTHER tasks
        that were observed at state_id but are NOT:
          - the gold transition (to gold_next)
          - already covered by within-task negatives

        CRITICAL FIX: Only returns negatives where to_state has a screenshot
        in the domain index. This ensures all negatives are usable for training.
        """
        results = []
        for (action, to_state) in self._index.get(state_id, []):
            if to_state == gold_next:
                continue
            if (action, to_state) in within_task_pairs:
                continue
            # CRITICAL: Only use states that have screenshots in domain index
            meta = self._node_meta.get(to_state, {})
            screenshot = meta.get("screenshot_path")
            if not screenshot:  # Skip if no screenshot
                continue
            results.append({
                "action":          action,
                "to_state":        to_state,
                "next_screenshot": screenshot,
                "next_url":        meta.get("url", ""),
                "next_obs":         meta.get("obs_snippet", ""),
                "next_obs_visible": meta.get("obs_visible_snippet", ""),
            })
            if max_count is not None and len(results) >= max_count:
                break
        return results


# ── Per-task tree builder ──────────────────────────────────────────────────────

class TaskTree:
    """
    Ingests all rollout steps for a single goal across multiple trajectories,
    builds the branching state graph, identifies the gold path, and produces
    step-level typed contrastive pairs.
    """

    def __init__(self, goal: str, screenshot_dir: str = ""):
        self.goal           = goal
        self.screenshot_dir = screenshot_dir
        if screenshot_dir:
            os.makedirs(screenshot_dir, exist_ok=True)

        self.nodes: Dict[str, dict]                = {}
        self._edge_map: Dict[Tuple[str,str], dict] = {}
        self._traj_steps: Dict[int, List[dict]]    = defaultdict(list)

        self.gold_path:      List[str]                         = []
        self.all_paths:      List[Tuple[int, bool, List[str]]] = []
        self._gold_traj_num: Optional[int]                     = None

    # ── ingest ────────────────────────────────────────────────────────────────

    def add_step(self, row: dict):
        """Called once per parquet row (one step of one trajectory)."""
        jd = row.get("json", {})
        sd = jd.get("step_data", {})
        nd = jd.get("node_data", {})
        td = jd.get("traj_data", {})

        traj_num    = td.get("traj_num",      0)
        step_number = sd.get("step_number",   0)
        url         = nd.get("node_url",      "")
        reward      = td.get("reward",        0.0)
        success     = td.get("success",       False)
        action      = sd.get("parsed_action", "") or ""

        obs             = sd.get("obs", {})
        axtree_txt      = obs.get("axtree_txt", "") or ""
        axtree_visible  = obs.get("axtree_visible_only_txt", "") or ""
        axtree_for_id   = axtree_visible or axtree_txt
        snippet         = axtree_txt if OBS_SNIPPET_LEN is None else axtree_txt[:OBS_SNIPPET_LEN]
        visible_snippet = axtree_visible if OBS_SNIPPET_LEN is None else axtree_visible[:OBS_SNIPPET_LEN]

        # Extract the REAL current URL from the axtree RootWebArea line.
        # node_data.node_url is always the root URL in go-browse (a known
        # data quirk) — the actual page URL is embedded in the axtree.
        # This fixes false state collisions for pages that differ only in
        # URL fragment (e.g. OSM zoom: #map=7/... vs #map=8/...) where the
        # axtree body is structurally identical but the page is visually
        # and semantically different.
        actual_url = extract_current_url(axtree_for_id, fallback_url=url)

        # Hash actual URL + visible axtree for a unique, stable state ID; fall back to raw if visible is absent.
        state_id   = make_state_id(actual_url, axtree_for_id)
        screenshot_path = self._save_screenshot(row, state_id)

        self._traj_steps[traj_num].append({
            "step":            step_number,
            "state_id":        state_id,
            "url":             actual_url,   # real URL, not the root stub
            "snippet":         snippet,
            "action":          action,
            "reward":          reward,
            "success":         success,
            "traj_num":        traj_num,
            "screenshot_path": screenshot_path,
        })

        if state_id not in self.nodes:
            self.nodes[state_id] = {
                "state_id":        state_id,
                "url":             actual_url,   # real current URL from axtree
                "obs_snippet":         snippet,
                "obs_visible_snippet": visible_snippet,
                "screenshot_path":     screenshot_path,
            }
        elif screenshot_path and not self.nodes[state_id].get("screenshot_path"):
            self.nodes[state_id]["screenshot_path"] = screenshot_path

    def _save_screenshot(self, row: dict, state_id: str) -> Optional[str]:
        if not self.screenshot_dir:
            return None
        png_data  = row.get("png", {})
        if not png_data:
            return None
        png_bytes = png_data.get("bytes") if isinstance(png_data, dict) else None
        if not png_bytes:
            return None

        path = os.path.join(self.screenshot_dir, f"{state_id}.png")
        if os.path.exists(path):
            return path
        try:
            raw = (png_bytes        if isinstance(png_bytes, (bytes, bytearray))
                   else png_bytes.tobytes() if hasattr(png_bytes, "tobytes")
                   else None)
            if raw:
                with open(path, "wb") as f:
                    f.write(raw)
                return path
        except Exception as e:
            print(f"  Warning: screenshot save failed for {state_id}: {e}")
        return None

    # ── build graph ───────────────────────────────────────────────────────────

    def build(self):
        """
        Build the edge map and path list from raw trajectory steps.
        Identifies the gold path (first reward=1.0 trajectory).
        """
        for traj_num, steps in self._traj_steps.items():
            steps   = sorted(steps, key=lambda x: x["step"])
            is_gold = (any(s["success"] for s in steps) or
                       any(s["reward"] >= 1.0 for s in steps))

            # Truncate trajectory at the first terminal action.
            # send_msg_to_user / report / answer signal the agent has finished.
            # Steps after a terminal action are the agent idling post-completion
            # and should not be recorded as edges or path states.
            terminal_step = None
            for s in steps:
                if is_terminal_action(s["action"]):
                    terminal_step = s["step"]
                    break
            if terminal_step is not None:
                steps = [s for s in steps if s["step"] <= terminal_step]

            path = [steps[0]["state_id"]]
            for i in range(1, len(steps)):
                prev    = steps[i - 1]
                curr    = steps[i]
                from_id = prev["state_id"]
                to_id   = curr["state_id"]
                action  = prev["action"]
                key     = (from_id, to_id)

                if key not in self._edge_map:
                    self._edge_map[key] = {
                        "from":        from_id,
                        "to":          to_id,
                        "action":      action,   # canonical (first seen)
                        "all_actions": [],
                        "_action_set": set(),
                        "traj_nums":   [],
                        "is_gold_edge": False,
                    }
                entry = self._edge_map[key]
                entry["traj_nums"].append(traj_num)
                if action not in entry["_action_set"]:
                    entry["_action_set"].add(action)
                    entry["all_actions"].append(action)

                path.append(to_id)

            self.all_paths.append((traj_num, is_gold, path))

            if is_gold and self._gold_traj_num is None:
                self._gold_traj_num = traj_num
                self.gold_path      = path

        # Fallback: no successful traj → use longest path as proxy gold
        if not self.gold_path and self.all_paths:
            self.gold_path = max(self.all_paths, key=lambda x: len(x[2]))[2]

        # Mark gold edges
        for i in range(len(self.gold_path) - 1):
            key = (self.gold_path[i], self.gold_path[i + 1])
            if key in self._edge_map:
                self._edge_map[key]["is_gold_edge"] = True

    # ── step-level contrastive pairs ──────────────────────────────────────────

    def build_local_steps(
        self,
        domain_index: Optional["DomainIndex"] = None,
        max_neg_per_step: Optional[int] = MAX_NEG_PER_STEP,
        exclude_noop_negatives: bool = True,
    ) -> List[dict]:
        """
        CORE CONTRIBUTION.

        For every state on the gold path (except the terminal), collect every
        alternative action taken by any other trajectory at that same state,
        classify it by negative type using only graph structure, and return
        the annotated list.

        domain_index (optional): a DomainIndex built from ALL tasks in this
        domain.  When a gold-path state has zero within-task negatives (the
        trajectory-dropout sparsity problem), cross-task alternatives are
        pulled from the index and classified the same way.  They are tagged
        with negative_source="cross_task" so researchers can filter them.
        """
        if len(self.gold_path) < 2:
            return []
        max_neg_per_step = normalize_max_neg_per_step(max_neg_per_step)

        # ── Precompute lookup structures ──────────────────────────────────────

        # Forward adjacency for BFS detour measurement
        adjacency: Dict[str, Set[str]] = defaultdict(set)
        for (f, t) in self._edge_map:
            adjacency[f].add(t)

        # States appearing in at least one successful trajectory
        successful_states: Set[str] = set()
        for (_, is_gold, path) in self.all_paths:
            if is_gold:
                successful_states.update(path)

        goal_terminal = self.gold_path[-1]

        # All (action, to_state) pairs observed FROM each state, across all trajs
        # Deduped so the same (action, to_state) pair isn't classified twice.
        state_action_targets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        seen_pairs:           Dict[str, Set[Tuple[str, str]]]  = defaultdict(set)
        for (from_id, to_id), entry in self._edge_map.items():
            for action in entry["all_actions"]:
                pair = (action, to_id)
                if pair not in seen_pairs[from_id]:
                    seen_pairs[from_id].add(pair)
                    state_action_targets[from_id].append(pair)

        # ── One local_step per gold-path state (skip terminal) ────────────────

        # Negative type display order: most informative first
        type_order = {
            "hard_negative":   0,
            "detour_negative": 1,
            "easy_negative":   2,
        }

        local_steps = []
        
        # Track sampled negative states across all steps to ensure diversity
        sampled_states_used: Set[str] = set()

        for step_idx in range(len(self.gold_path) - 1):
            state_id       = self.gold_path[step_idx]
            gold_next      = self.gold_path[step_idx + 1]
            gold_remaining = len(self.gold_path) - step_idx - 1

            # Skip steps where the gold action leads back to the same state.
            # This is a true self-loop in the raw data (agent got stuck but
            # the trajectory was still marked successful overall). It carries
            # no meaningful training signal — there is no correct action to
            # contrast against, because the "gold" move itself did nothing.
            if gold_next == state_id:
                continue

            # Gold action: the canonical action for the gold edge
            gold_action = ""
            gold_key    = (state_id, gold_next)
            if gold_key in self._edge_map:
                gold_action = self._edge_map[gold_key]["action"]

            node_meta = self.nodes.get(state_id, {})

            # ── Classify all non-gold actions at this state ───────────────────
            negative_actions = []
            neg_type_counts  = {"hard_negative": 0, "detour_negative": 0, "easy_negative": 0}

            # Track which (action, to_state) pairs we cover within-task,
            # so cross-task fallback doesn't duplicate them.
            within_task_pairs: Set[Tuple[str, str]] = set()

            def _classify_and_append(
                action,
                to_state,
                source: str,
                screenshot=None,
                next_url: str = "",
                next_obs: str = "",
                next_obs_visible: str = "",
            ):
                """Helper: classify one candidate negative and append if valid."""
                if to_state == gold_next:
                    return  # correct move, not a negative
                if exclude_noop_negatives and is_true_noop(action):
                    return
                if max_neg_per_step is not None and len(negative_actions) >= max_neg_per_step:
                    return

                neg_type, reason, detour_len = classify_negative(
                    from_state        = state_id,
                    action            = action,
                    to_state          = to_state,
                    gold_next_state   = gold_next,
                    successful_states = successful_states,
                    goal_terminal     = goal_terminal,
                    gold_remaining    = gold_remaining,
                    adjacency         = adjacency,
                )

                # Drop self-loops — they carry no navigation signal and
                # are not useful contrastive examples for a reward model.
                if neg_type == "self_loop":
                    return

                neg_type_counts[neg_type] = neg_type_counts.get(neg_type, 0) + 1
                
                # Use provided screenshot (from cross-task/sampled) or fall back to current task's nodes
                if screenshot is None or not next_url or not next_obs or not next_obs_visible:
                    next_meta = self.nodes.get(to_state, {})
                    screenshot = screenshot or next_meta.get("screenshot_path")
                    next_url = next_url or next_meta.get("url", "")
                    next_obs = next_obs or next_meta.get("obs_snippet", "")
                    next_obs_visible = next_obs_visible or next_meta.get("obs_visible_snippet", "")

                negative_actions.append({
                    # ── What the agent did ───────────────────────────────────
                    "action":           action,
                    "negative_type":    neg_type,
                    "reason":           reason,
                    "detour_length":    detour_len,
                    "negative_source":  source,
                    # ── Where it ended up (screenshot = state) ───────────────
                    "next_state":       to_state,
                    "next_screenshot":  screenshot,
                    "next_url":         next_url,
                    "next_obs":         next_obs,
                    "next_obs_visible": next_obs_visible,
                })

            # Pass 1: within-task negatives (same goal, different trajectories)
            for (action, to_state) in state_action_targets.get(state_id, []):
                if to_state == gold_next:
                    continue
                within_task_pairs.add((action, to_state))
                _classify_and_append(action, to_state, "within_task")

            # Pass 2: cross-task negatives (same state, different goals)
            # Only used when within-task negatives are insufficient.
            # This solves the trajectory-dropout sparsity problem: deep states
            # that only one trajectory ever reached still get negatives from
            # the broader domain pool.
            if (
                domain_index is not None and
                (max_neg_per_step is None or len(negative_actions) < max_neg_per_step)
            ):
                cross = domain_index.get_cross_task_negatives(
                    state_id          = state_id,
                    gold_next         = gold_next,
                    within_task_pairs = within_task_pairs,
                    max_count         = (
                        None if max_neg_per_step is None
                        else max_neg_per_step - len(negative_actions)
                    ),
                )
                for c in cross:
                    _classify_and_append(
                        c["action"],
                        c["to_state"],
                        "cross_task",
                        c["next_screenshot"],
                        c.get("next_url", ""),
                        c.get("next_obs", ""),
                        c.get("next_obs_visible", ""),
                    )

            # Pass 3: last-resort fallback for states still at zero negatives.
            # Sample any action from the domain that leads somewhere other than
            # gold_next. This is always easy_negative — any random action at
            # the correct state that goes somewhere unrelated is clearly wrong.
            # Tagged "sampled" so it can be filtered/down-weighted separately.
            zero_neg_reason = None
            if len(negative_actions) == 0:
                if domain_index is not None:
                    sampled = domain_index.get_any_negative(
                        state_id      = state_id,
                        gold_next     = gold_next,
                        exclude_pairs = within_task_pairs,
                        max_count     = 1,
                        skip_states   = sampled_states_used,
                    )
                    for c in sampled:
                        _classify_and_append(
                            c["action"],
                            c["to_state"],
                            "sampled",
                            c["next_screenshot"],
                            c.get("next_url", ""),
                            c.get("next_obs", ""),
                            c.get("next_obs_visible", ""),
                        )
                        sampled_states_used.add(c["to_state"])
                if len(negative_actions) == 0:
                    # Diagnose why — helps paper analysis
                    all_from_here = state_action_targets.get(state_id, [])
                    if not all_from_here:
                        zero_neg_reason = "no_outgoing_edges"
                    elif all(to == gold_next for (_, to) in all_from_here):
                        zero_neg_reason = "all_actions_lead_to_gold"
                    else:
                        zero_neg_reason = "all_alternatives_filtered"

            # Sort: hard negatives first, within_task before cross_task/sampled
            source_rank = {"within_task": 0, "cross_task": 1, "sampled": 2}
            negative_actions.sort(key=lambda x: (
                type_order.get(x["negative_type"], 9),
                source_rank.get(x["negative_source"], 3),
            ))

            gold_next_meta = self.nodes.get(gold_next, {})
            local_steps.append({
                # ── Current state ────────────────────────────────────────────
                "step_index":            step_idx,
                "state_id":              state_id,
                "screenshot_path":       node_meta.get("screenshot_path"),
                # ── Gold transition ──────────────────────────────────────────
                "gold_action":           gold_action,
                "gold_next_state":       gold_next,
                "gold_next_screenshot":  gold_next_meta.get("screenshot_path"),
                "gold_next_url":         gold_next_meta.get("url", ""),
                "gold_next_obs":         gold_next_meta.get("obs_snippet", ""),
                "gold_next_obs_visible": gold_next_meta.get("obs_visible_snippet", ""),
                # ── Negative transitions (action → next_screenshot only) ─────
                "negative_actions":      negative_actions,
                "num_negatives":         len(negative_actions),
                "neg_type_counts":       neg_type_counts,
                # ── Diagnostic: why zero negatives (null if negatives exist) ─
                "zero_neg_reason":       zero_neg_reason,
            })

        return local_steps

    # ── export ────────────────────────────────────────────────────────────────

    def to_dict(
        self,
        domain_index: Optional["DomainIndex"] = None,
        max_neg_per_step: Optional[int] = MAX_NEG_PER_STEP,
        exclude_noop_negatives: bool = True,
    ) -> dict:
        gold_tuple = tuple(self.gold_path)
        neg_paths  = [p for (_, _, p) in self.all_paths if tuple(p) != gold_tuple]

        exported_edges = [
            {
                "from":            from_id,
                "to":              to_id,
                "action":          entry["action"],
                "all_actions":     entry["all_actions"],
                "is_gold_edge":    entry["is_gold_edge"],
                "num_trajectories": len(set(entry["traj_nums"])),
            }
            for (from_id, to_id), entry in self._edge_map.items()
        ]

        local_steps = self.build_local_steps(
            domain_index=domain_index,
            max_neg_per_step=max_neg_per_step,
            exclude_noop_negatives=exclude_noop_negatives,
        )

        neg_type_totals = {
            "easy_negative": 0,
            "hard_negative": 0,
            "detour_negative": 0,
        }
        total_neg = 0
        for ls in local_steps:
            total_neg += ls["num_negatives"]
            for k, v in ls["neg_type_counts"].items():
                neg_type_totals[k] = neg_type_totals.get(k, 0) + v

        cross_task_count = sum(
            1 for ls in local_steps
            for na in ls["negative_actions"]
            if na.get("negative_source") == "cross_task"
        )
        within_task_count = total_neg - cross_task_count

        dataset_stats = {
            "num_local_steps":        len(local_steps),
            "total_neg_actions":      total_neg,
            "within_task_neg_count":  within_task_count,
            "cross_task_neg_count":   cross_task_count,
            "neg_type_totals":        neg_type_totals,
            # Useful filter: tasks with all 4 types have the richest signal
            # True if task has both a hard/detour negative AND an easy negative
            "has_all_neg_types":      all(v > 0 for v in neg_type_totals.values()),
        }

        return {
            # ── Core fields ──────────────────────────────────────────────────
            "goal":               self.goal,
            "has_gold_path":      len(self.gold_path) > 0,
            "gold_path":          self.gold_path,
            "nodes":              self.nodes,
            "edges":              exported_edges,
            # ── Backward compat (trajectory-level labels) ────────────────────
            "negative_paths":     neg_paths,
            "num_trajectories":   len(self.all_paths),
            "num_states":         len(self.nodes),
            "num_edges":          len(exported_edges),
            "num_negative_paths": len(neg_paths),
            # ── Step-level typed contrastive pairs (core contribution) ───────
            "local_steps":        local_steps,
            "dataset_stats":      dataset_stats,
        }


# ── Domain processor ──────────────────────────────────────────────────────────

def process_domain(
    domain:         str,
    parquet_files:  List[str],
    output_dir:     str,
    screenshot_dir: str = "",
    max_tasks:      Optional[int] = None,
    min_trajs:      int = MIN_TRAJ_PER_TASK,
    max_neg_per_step: Optional[int] = MAX_NEG_PER_STEP,
    exclude_noop_negatives: bool = True,
) -> Tuple[str, dict]:

    print(f"\n{'='*60}")
    print(f"Domain: {domain.upper()}")
    print(f"{'='*60}")

    goal_rows: Dict[str, List[dict]] = defaultdict(list)

    for file_idx, fpath in enumerate(parquet_files):
        if file_idx % 20 == 0:
            print(f"  Reading [{file_idx+1}/{len(parquet_files)}] "
                  f"{os.path.basename(fpath)}")
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=200):
            table = batch.to_pydict()
            n     = len(next(iter(table.values())))
            for i in range(n):
                row  = {k: table[k][i] for k in table.keys()}
                jd   = row.get("json", {})
                gd   = jd.get("graph_data", {})
                if gd.get("domain") != domain:
                    continue
                goal = jd.get("traj_data", {}).get("goal", "")
                if goal:
                    goal_rows[goal].append(row)

    print(f"  Found {len(goal_rows)} unique goals")

    skipped   = 0
    scr       = screenshot_dir or os.path.join(output_dir, "screenshots")
    out_path  = os.path.join(output_dir, f"{domain}_preference_trees.jsonl")

    # ── Pass 1: build all trees and populate the domain index ─────────────────
    # We need to see ALL tasks before we can mine cross-task negatives, so we
    # build every TaskTree first, register it in the DomainIndex, then write.
    print(f"  Pass 1: building trees and domain index...")
    domain_index = DomainIndex()
    built_trees  = []   # (tree, goal) pairs that passed the min_trajs filter

    for goal, rows in goal_rows.items():
        if max_tasks and len(built_trees) >= max_tasks:
            break

        traj_nums = {
            r.get("json", {}).get("traj_data", {}).get("traj_num")
            for r in rows
        } - {None}

        if len(traj_nums) < min_trajs:
            skipped += 1
            continue

        tree = TaskTree(goal, screenshot_dir=scr)
        for r in rows:
            tree.add_step(r)
        tree.build()

        domain_index.register_tree(tree)
        built_trees.append((tree, goal))

    print(f"  Domain index: {len(domain_index._index)} unique states indexed")

    # ── Pass 2: export with cross-task negatives filled in ────────────────────
    print(f"  Pass 2: exporting with cross-task negatives...")
    tasks_written   = 0
    skipped_no_steps = 0
    agg_local_steps = 0
    agg_neg_actions = 0
    agg_cross_task  = 0
    agg_neg_types   = {"easy_negative": 0,
                       "hard_negative": 0, "detour_negative": 0}

    with open(out_path, "w") as fout:
        for tree, goal in built_trees:
            # Skip tasks with single-state gold paths (no navigation steps)
            # These are tasks like "Identify X on the dashboard" where the
            # agent answered from the initial state without navigating.
            # They have no local_steps and are useless for training.
            if len(tree.gold_path) < 2:
                skipped_no_steps += 1
                continue
                
            record           = tree.to_dict(
                domain_index=domain_index,
                max_neg_per_step=max_neg_per_step,
                exclude_noop_negatives=exclude_noop_negatives,
            )
            record["domain"] = domain
            fout.write(json.dumps(record) + "\n")
            tasks_written += 1

            ds = record.get("dataset_stats", {})
            agg_local_steps += ds.get("num_local_steps", 0)
            agg_neg_actions += ds.get("total_neg_actions", 0)
            agg_cross_task  += ds.get("cross_task_neg_count", 0)
            for k in agg_neg_types:
                agg_neg_types[k] += ds.get("neg_type_totals", {}).get(k, 0)

    print(f"  Written      : {tasks_written} tasks → {out_path}")
    print(f"  Skipped      : {skipped} (< {min_trajs} trajectories)")
    print(f"  Skipped (len<2): {skipped_no_steps} (single-state gold paths)")
    print(f"  Local steps  : {agg_local_steps}")
    print(f"  Neg actions  : {agg_neg_actions}")
    print(f"    within_task : {agg_neg_actions - agg_cross_task}")
    print(f"    cross_task  : {agg_cross_task}")
    for k, v in agg_neg_types.items():
        print(f"    {k:<20s}: {v}")

    return out_path, {
        "num_tasks":            tasks_written,
        "num_local_steps":      agg_local_steps,
        "num_neg_actions":      agg_neg_actions,
        "cross_task_neg_count": agg_cross_task,
        "neg_type_totals":      agg_neg_types,
        "output_file":          os.path.basename(out_path),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global OBS_SNIPPET_LEN

    parser = argparse.ArgumentParser(
        description=(
            "Build step-level typed contrastive preference dataset from go-browse. "
            "Produces local_steps with hard/easy/detour/self-loop negative types "
            "at each gold-path state — no LLM annotation required."
        )
    )
    parser.add_argument("--data_dir",       default=DATA_DIR)
    parser.add_argument("--output_dir",     default=OUTPUT_DIR)
    parser.add_argument("--domain",         default=DOMAIN_FILTER,
                        help="Process one domain only, e.g. 'shopping'")
    parser.add_argument("--max_tasks",      type=int, default=MAX_TASKS,
                        help="Cap tasks per domain (useful for dev runs)")
    parser.add_argument("--min_trajs",      type=int, default=MIN_TRAJ_PER_TASK,
                        help="Min trajectories per task (need branching for negatives)")
    parser.add_argument(
        "--max_neg_per_step",
        type=int,
        default=MAX_NEG_PER_STEP,
        help="Max negatives per gold step. Use 0 or a negative value for no cap.",
    )
    parser.add_argument(
        "--keep_noop_negatives",
        action="store_true",
        help="Retain noop/scroll/wait negatives instead of filtering them out.",
    )
    parser.add_argument(
        "--obs_snippet_len",
        type=int,
        default=OBS_SNIPPET_LEN if OBS_SNIPPET_LEN is not None else 0,
        help="Max accessibility-tree chars to store. Use 0 or negative for full trees.",
    )
    parser.add_argument("--no_screenshots", action="store_true",
                        help="Skip saving PNG screenshots to disk")
    args = parser.parse_args()

    OBS_SNIPPET_LEN = args.obs_snippet_len if args.obs_snippet_len > 0 else None

    os.makedirs(args.output_dir, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))
    print(f"Found {len(parquet_files)} parquet files in {args.data_dir}")
    if not parquet_files:
        print("No parquet files found. Check DATA_DIR.")
        sys.exit(1)

    domains        = [args.domain] if args.domain \
                     else ["shopping", "shopping_admin", "gitlab", "reddit", "map"]
    screenshot_dir = "" if args.no_screenshots \
                     else os.path.join(args.output_dir, "screenshots")

    summary = {}
    for domain in domains:
        _, stats = process_domain(
            domain         = domain,
            parquet_files  = parquet_files,
            output_dir     = args.output_dir,
            screenshot_dir = screenshot_dir,
            max_tasks      = args.max_tasks,
            min_trajs      = args.min_trajs,
            max_neg_per_step = normalize_max_neg_per_step(args.max_neg_per_step),
            exclude_noop_negatives = not args.keep_noop_negatives,
        )
        summary[domain] = stats

    summary_path = os.path.join(args.output_dir, "dataset_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("DATASET SUMMARY")
    print(f"{'='*60}")
    grand = {k: 0 for k in ["tasks", "local_steps", "neg_actions",
                              "easy_negative", "hard_negative", "detour_negative"]}
    for domain, s in summary.items():
        print(f"\n  {domain.upper()}")
        print(f"    tasks        : {s['num_tasks']}")
        print(f"    local steps  : {s['num_local_steps']}")
        print(f"    neg actions  : {s['num_neg_actions']}")
        for k, v in s["neg_type_totals"].items():
            print(f"      {k:<20s}: {v}")
        grand["tasks"]       += s["num_tasks"]
        grand["local_steps"] += s["num_local_steps"]
        grand["neg_actions"] += s["num_neg_actions"]
        for k in ["easy_negative", "hard_negative", "detour_negative"]:
            grand[k] += s["neg_type_totals"].get(k, 0)

    print(f"\n  TOTAL")
    print(f"    tasks        : {grand['tasks']}")
    print(f"    local steps  : {grand['local_steps']}")
    print(f"    neg actions  : {grand['neg_actions']}")
    for k in ["easy_negative", "hard_negative", "detour_negative"]:
        print(f"      {k:<20s}: {grand[k]}")
    print(f"\nSummary → {summary_path}")

    # ── Example record ────────────────────────────────────────────────────────
    first_file = os.path.join(args.output_dir,
                              f"{domains[0]}_preference_trees.jsonl")
    if os.path.exists(first_file):
        with open(first_file) as f:
            ex = json.loads(f.readline())
        print(f"\n{'─'*60}")
        print(f"EXAMPLE  ({domains[0]})")
        print(f"{'─'*60}")
        print(f"  goal        : {ex['goal'][:80]}")
        print(f"  gold_path   : {' → '.join(ex['gold_path'])}")
        print(f"  local_steps : {len(ex.get('local_steps', []))}")
        for ls in ex.get("local_steps", [])[:3]:
            print(f"\n  Step {ls['step_index']}  [{ls['state_id']}]")
            print(f"    screenshot      : {ls['screenshot_path']}")
            print(f"    gold_action     : {ls['gold_action']}")
            print(f"    gold_next       : {ls['gold_next_state']}")
            print(f"    gold_next_ss    : {ls['gold_next_screenshot']}")
            print(f"    negatives       : {ls['num_negatives']}  {ls['neg_type_counts']}")
            for na in ls["negative_actions"][:2]:
                src = na.get("negative_source", "?")
                print(f"      [{na['negative_type']:<18s}|{src}] {na['action'][:50]}")
                print(f"        → {na['next_state']}")
                print(f"          screenshot : {na['next_screenshot']}")
                print(f"          reason     : {na['reason']}")


if __name__ == "__main__":
    main()
