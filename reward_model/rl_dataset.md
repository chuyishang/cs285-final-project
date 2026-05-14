# HuggingFace Dataset Schema: WebPRMCollection

**Source:** [WebShepherd/WebPRMCollection](https://huggingface.co/datasets/WebShepherd/WebPRMCollection)

## Overview

**WebPRMCollection** is a dataset released by WebShepherd containing trajectory data for web-based AI agent tasks. Each row represents a **single step** in a multi-step agentic task, capturing the agent's state, observations, thoughts, and chosen vs. rejected actions. It is designed for **process reward modeling (PRM)** and **preference learning / RLHF** on web navigation agents.

---

## Column Reference

| Column | Type | Description |
|---|---|---|
| `task_id` | string (851 classes) | Unique identifier for the top-level task |
| `step_id` | string (46 classes) | Step number within the task sequence |
| `intent` | string (850 classes) | The user's natural language goal/request |
| `website_name` | string (50 classes) | Name of the target website (e.g. `gametime`) |
| `start_url` | string (62 classes) | The URL where the task begins |
| `thought_history` | list | Agent's chain-of-thought reasoning at each prior step |
| `action_history` | list | Actions taken by the agent in prior steps |
| `current_url` | string | The URL the agent is currently on |
| `text_observation` | string | Accessibility tree / DOM snapshot of the current page |
| `image_observation` | image | Screenshot of the current browser state |
| `checklist` | string | Ordered list of sub-goals required to complete the task |
| `checklist_target_list` | string | Enumerated checklist items with completion status |
| `chosen` | dict | The preferred (correct) next action and reasoning |
| `rejected` | list (1–5 items) | One or more suboptimal alternative actions and reasonings |

---

## Field Details & Examples

### `task_id` / `step_id`

Composite key identifying a specific step in a specific task.

```
task_id: "2"
step_id: "4"
```

---

### `intent`

The user's original request, used as the agent's objective throughout the episode.

```
"I am considering making a leave to join the Chicago Bulls game next weekend.
Find me who the Bulls are playing against, and search me for a head-to-head
record against that team. You are required to start your task on 'gametime'."
```

---

### `start_url`

The URL the agent navigates to at the beginning of the task.

```
https://gametime.co/chicago-tickets/metros/chicago
```

---

### `thought_history`

A list of the agent's reasoning strings from previous steps. Each entry is a natural language explanation of why the agent took its prior action.

```json
[
  "The current webpage displays popular events in Chicago, including a game
   where the Chicago Bulls are playing against the Golden State Warriors.
   To achieve the user's goal of finding the head-to-head record between the
   Bulls and their opponent, additional information likely resides further
   down the page. Scrolling ..."
]
```

---

### `action_history`

A list of action strings (function calls) taken in prior steps. Actions use a structured API syntax.

```json
[
  "scroll(0, 500)",
  "click('2667')",
  "click('4383')",
  "click('4396')",
  "new_tab()",
  "goto('https://www.google.com/?gl=us&hl=en')",
  "fill('120', 'Chicago Bulls vs. Golden State Warriors Head-to-Head')",
  "press('120', 'Enter')"
]
```

**Common action types:**

| Action | Description |
|---|---|
| `scroll(x, y)` | Scroll the page by x, y pixels |
| `click('id')` | Click the element with the given accessibility ID |
| `fill('id', 'text')` | Fill an input field with text |
| `press('id', 'key')` | Press a key on an element |
| `goto('url')` | Navigate to a URL |
| `new_tab()` | Open a new browser tab |
| `send_msg_to_user('msg')` | Return a final answer to the user |

---

### `current_url`

The agent's current URL at this step.

```
https://gametime.co/chicago-bulls-tickets/performers/nbachi
```

---

### `text_observation`

An accessibility tree representation of the current page, listing interactive elements with their IDs, roles, and attributes. Used as the agent's primary textual perception of the page.

```
[3512] link '', url='https://gametime.co/'
[3516] button 'SPORTS'
[3517] button 'MUSIC'
[3518] button 'SHOWS'
[3520] link 'SUPER BOWL', url='https://gametime.co/super-bowl-tickets/...'
[3529] textbox 'Search team, artist...'
```

---

### `checklist`

A human-authored string describing the ordered sub-goals needed to complete the task.

```
"Checklist 1: Navigate to Chicago Bulls Schedule - Goal: Access the Chicago Bulls
page to view their upcoming game schedule.
Checklist 2: Filter for Next Weekend's Game - Goal: Identify the Chicago Bulls'
opponent for the next weekend by filtering the game schedule.
Checklist 3: Open New Tab for Head-to-Head Search - ..."
```

---

### `checklist_target_list`

A list of completion statuses for each checklist item, updated at each step.

```json
["Yes", "In Progress", "No", "No", "No"]
```

Values: `"Yes"` (completed) · `"In Progress"` (current) · `"No"` (not yet started)

---

### `chosen`

A dict representing the **preferred** action at this step, including the agent's thought and action string. This is the positive/winning sample in the preference pair.

```json
{
  "thought": "The current webpage displays the Chicago Bulls' game schedule, with the
              user aiming to find the opponent for the next weekend's game. To achieve
              this goal, the user needs to filter the events to show only those occurring
              next weekend...",
  "action": "click('4383')"
}
```

---

### `rejected`

A list of one or more dicts representing **suboptimal** actions at this step. These are the negative samples in the preference pair.

```json
[
  {
    "thought": "The current webpage provides information on upcoming games, including
                the Bulls' schedule. However, by clicking on the 'Event...' ...",
    "action": "click('4396')"
  },
  {
    "thought": "The user is interested in attending the Chicago Bulls game next weekend
                and wants to know who they are playing against. Instead of focusing
                solely on the Bulls, it might be worth exploring other entertainment
                options available in the city...",
    "action": "send_msg_to_user('There are many events in Chicago this weekend!')"
  }
]
```

---

## Dataset Structure Summary

```
Episode (task_id)
└── Step (step_id)
    ├── Context
    │   ├── intent            ← user's goal
    │   ├── start_url         ← starting point
    │   ├── website_name      ← target site
    │   ├── thought_history   ← prior reasoning
    │   └── action_history    ← prior actions
    ├── Observation
    │   ├── current_url       ← where the agent is now
    │   ├── text_observation  ← accessibility tree
    │   └── image_observation ← screenshot
    ├── Progress
    │   ├── checklist         ← sub-goal descriptions
    │   └── checklist_target_list ← completion statuses
    └── Preference Pair
        ├── chosen            ← preferred (thought + action)
        └── rejected          ← suboptimal alternatives (list)
```

---

## Intended Use

**WebPRMCollection** is structured for **process reward modeling (PRM)** and **offline preference learning** (e.g. DPO, RLHF) on web navigation agents. Each row provides a `(chosen, rejected)` pair at a given step, enabling training of agents to select better actions given the same page state and task context. The step-level granularity makes it particularly suited for training process reward models that score intermediate actions rather than only final outcomes.

---

## Citation

```
@dataset{webshepherd_webprmcollection,
  author    = {WebShepherd},
  title     = {WebPRMCollection},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/WebShepherd/WebPRMCollection}
}
```