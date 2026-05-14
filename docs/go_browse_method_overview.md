# Go-Browse Method Overview

This document describes the Go-Browse data and training method used in this
project. It is written for readers who are seeing the project for the first
time.

## Broad Method

The project starts from existing Go-Browse browser-agent rollouts. Each rollout
is a trajectory: a multi-step attempt to complete a web navigation goal. The
raw data contains the page state, accessibility tree, screenshot, action, and
trajectory-level outcome information.

The central idea is to turn those rollouts into step-level supervision. Instead
of only asking whether a full trajectory succeeded, the pipeline asks, at each
decision point:

> Given the current web state and action context, which next state or next
> action is better?

The method then supports two related training stages.

## Stage 1: World Modeling

The world-modeling stage teaches a model to understand browser transitions. A
transition is:

```text
current state + action -> next state
```

The data is converted into preference samples where the model must distinguish
the gold next state from negative next states. The gold next state is the state
that follows the successful trajectory. Negative next states come from observed
wrong branches or sampled contrastive states.

There are three implemented ways to use this data:

1. Discriminative next-state selection
   The model sees the current state, the action, and two candidate next states,
   then predicts `A` or `B`.

2. Generative next-state SFT
   The model sees the current state and action, then directly generates the gold
   next accessibility tree.

3. GRPO with GPT matching judge
   The model sees only the current state and action, generates a predicted next
   state, and GPT-4o judges whether that prediction better matches the gold
   candidate or the negative candidate.

The third path is closest to "train the model to output the next state as judged
by GPT." The first two are supervised training paths and do not use GPT as the
training reward.

## Stage 2: Action Evaluation

The action-evaluation stage converts transition preferences into action-choice
preferences. Each sample asks:

```text
current state + instruction + past actions + action A + action B -> better action
```

The gold action is the action that leads to the gold next state. The negative
action is an observed wrong action. Soft negatives are excluded by
default because they often contain sampled next states without an executable
action from the current state.

The GRPO action trainer asks the model to:

1. Predict the next page state after action A.
2. Predict the next page state after action B.
3. Reason about which predicted outcome better advances the task.
4. Output `A` or `B`.

The implemented reward for this action trainer is format adherence plus exact
match against the dataset label. It is not currently a GPT-scored reward.

## Important Terminology

- A `trajectory` is one full Go-Browse attempt for a `task_id`. It may produce
  multiple training samples.
- A `sample` is one JSONL line: one decision point with one gold candidate and
  one or more negative candidates.
- The grouped graph dataset stores one gold candidate and multiple negatives in
  a single sample.
- The pairwise dataset expands each grouped sample into separate gold-vs-negative
  samples. This is the main 2-choice preference format.

## Data Construction Details

The data pipeline has three main scripts.

### 1. Build Preference Trees

Script:

```text
scripts/build_go_browse_preference_trees.py
```

Input:

```text
/scratch/current/shang/go-browse-wa-raw/data
```

Output:

```text
/scratch/current/shang/go-browse-wa-raw/preference_trees_rel_time_norm
```

This script reads raw Go-Browse parquet rollouts, groups trajectories by domain
and goal, and builds state graphs. A state is identified from the current URL
plus the visible accessibility tree, with normalization for known non-semantic
noise.

For each trajectory group, it extracts the gold path and identifies local
negative actions at each gold-path state.

Negative types include:

- `easy_negative`: leads to a state outside the successful/gold path.
- `hard_negative`: reaches a real successful state, but not the correct next
  gold state.
- `detour_negative`: can still reach the goal region, but by a longer path.
- `self_loop`: true no-op action that leaves the state unchanged.

### 2. Convert to Grouped and Pairwise Graph Data

Script:

```text
scripts/convert_to_grouped_graph.py
```

Preferred output variant:

```text
/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup
```

This script converts preference trees into grouped decision-point samples.
With `--negatives_per_step 4`, each grouped sample has:

- one current state
- one gold next-state candidate
- four negative next-state candidates

It also writes the pairwise-expanded file:

```text
grouped_graph_pairwise_dataset.jsonl
```

In pairwise format, each sample stores choices as:

```json
{
  "candidates": {
    "gold": {
      "action": "...",
      "next_obs": "..."
    },
    "negative": {
      "action": "...",
      "next_obs": "..."
    }
  }
}
```

The gold choice is implicitly correct. There is no redundant top-level
`correct_label`, `correct_index`, `gold`, `negative`, `positive`, or action
label field.

### 3. Split by Trajectory

Script:

```text
scripts/split_grouped_graph_dataset.py
```

The split is by `task_id`, so all samples from the same trajectory stay entirely
in train or validation. The current split is deterministic 80/20 with seed `42`.

Preferred pairwise splits:

```text
/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train_pairwise.jsonl
/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val_pairwise.jsonl
```

Current preferred dataset counts:

- 7,730 grouped samples
- 2,839 trajectories
- 30,920 pairwise samples
- train: 24,760 pairwise samples from 2,271 trajectories
- validation: 6,160 pairwise samples from 568 trajectories

## Safe-Noise Deduplication

The preferred dataset uses `--safe_noise_dedupe`. This removes or normalizes
known volatile artifacts before negative deduplication, including:

- GitLab tooltip IDs such as `__bv_tooltip_123__`
- `busy=1` loading flags
- volatile shopping URL tokens such as `/uenc/...`, `_=` timestamps,
  `force_new_section_timestamp`, and `feed_token`
- relative timestamps such as `27 minutes ago`

The dedupe deliberately does not normalize meaningful UI state such as:

- focused state
- expanded/collapsed state
- checked or selected state
- form values
- combobox values
- generic numeric counts

This keeps the normalization conservative: it removes known noise without
collapsing states that may matter for web interaction.

## Training and Evaluation Code Paths

### World-Model Discriminative SFT

Script:

```text
train_qwen3_sft.py
```

For Go-Browse pairwise samples, the prompt includes the user goal, action
history, current accessibility tree, the current taken action, and candidate
next states A/B. The target is the correct choice, `A` or `B`.

This path trains with standard supervised loss. GPT is not used as the training
judge.

### World-Model Generative SFT

Dataset builder:

```text
scripts/build_go_browse_sft_dataset.py
```

This converts grouped graph samples into direct transition-generation examples:

```text
instruction + action history + current accessibility tree + current action
-> next accessibility tree
```

This is a direct supervised world-modeling format.

### World-Model GRPO with GPT Judge

Trainer:

```text
src/rl_trainer_lang.py
```

Launch script:

```text
scripts/train_rl_lang.sh
```

This path mirrors generative evaluation:

1. The model receives current state and action only.
2. It outputs `<predicted_state>...</predicted_state>`.
3. GPT-4o compares the predicted state against candidate A and candidate B.
4. The model receives reward if GPT selects the gold candidate.

This is the implemented RL path where GPT acts as the external judge.

### World-Model Evaluation

Script:

```text
src/eval_world_model.py
```

This supports:

- discriminative evaluation: model chooses between candidate next states
- generative evaluation: model predicts the next state, then GPT judges which
  candidate better matches the prediction

### Action-Choice Dataset

Builder:

```text
scripts/build_go_browse_action_rm_dataset.py
```

This reads pairwise next-state samples and converts them into action-choice
samples. It keeps only examples where both gold and negative candidates have
executable actions. Soft negatives are dropped by default.

Output fields include:

- instruction
- past actions
- current state accessibility tree
- candidate actions A/B
- label
- negative type metadata

### Action-Choice GRPO

Trainer:

```text
src/rl_trainer_action.py
```

Launch script:

```text
scripts/train_rl_action.sh
```

The model predicts next states for both candidate actions, reasons over them,
and outputs the better action. The rewards are:

- format reward: required XML fields are present and non-empty
- answer reward: final answer matches the gold A/B label

This is better described as an RL-trained action evaluator than a classic scalar
reward model.

## Main Research Story

The cleanest project story is:

> Use world modeling to make web-agent RL consequence-aware, then train a small
> goal-conditioned reward/progress model from logged transition preferences and
> use it as a frozen reward during GRPO.

The problem with answer-only GRPO is that it only asks:

```text
Did the policy pick the gold A/B label?
```

That reward is sparse and can encourage shortcut learning. The stronger setup
asks the policy to reason through consequences:

```text
If I take action A, what page state happens?
If I take action B, what page state happens?
Which resulting state better satisfies the goal?
```

The method has two parts.

### Part 1: World-Model Policy

The policy model is prompted to predict the next state for both candidate
actions before choosing the final answer:

```text
<predicted_state_a>...</predicted_state_a>
<predicted_state_b>...</predicted_state_b>
<reasoning>...</reasoning>
<answer>A or B</answer>
```

This makes the policy expose an intermediate representation of action
consequences. The policy can be initialized from a standard model, from
next-state SFT, or from an existing world-model checkpoint.

### Part 2: Small Goal-Conditioned Reward Model

Train a compact reward/progress model, for example Qwen3-0.6B or Qwen3-1.7B,
to score whether a transition advances the goal:

```text
R_phi(goal, current_state, action, next_state) -> scalar score
```

Training examples come directly from the Go-Browse pairwise transition data:

```text
positive = goal + current_state + gold_action + gold_next_state
negative = goal + current_state + negative_action + negative_next_state
```

The simplest training objective is pairwise ranking:

```text
loss = -log sigmoid(R_phi(positive) - R_phi(negative))
```

With grouped samples that contain multiple negatives, the same idea can be
written as an InfoNCE-style contrastive loss:

```text
loss = -log exp(R_phi(gold) / tau)
          / (exp(R_phi(gold) / tau) + sum_i exp(R_phi(negative_i) / tau))
```

This is where the goal-conditioned and contrastive RL framing enters:

- It is goal-conditioned because the score depends on the task goal.
- It is contrastive because the scorer is trained to rank gold transitions
  above negative transitions under the same goal/current state.
- It becomes an RL reward because the frozen scorer is later used during GRPO.

### Frozen Reward Model, Not Joint Training

The recommended setup is staged, not joint:

```text
Go-Browse transition pairs
        -> train R_phi
        -> freeze R_phi
        -> train policy with GRPO using R_phi as reward
```

Jointly updating the policy and reward model is possible, but it is not the
right first experiment. It makes the reward target non-stationary, increases
the chance of reward hacking, and makes results harder to interpret. A frozen
reward model isolates the effect of consequence-aware rewards.

An optional later extension is iterative refresh:

```text
train reward model
train policy
collect policy outputs
label or rank those outputs
refresh reward model
train policy again
```

This should be treated as an extension, not the core setup.

### Reward Terms From The Reward Model

During GRPO, the policy predicts two next states. The frozen reward model scores
both:

```text
score_A = R_phi(goal, current_state, action_A, predicted_state_a)
score_B = R_phi(goal, current_state, action_B, predicted_state_b)
```

There are two different reward terms we can derive.

Selected-transition score:

```text
selected_score = score_A if answer == A else score_B
```

This rewards the absolute quality of the transition the policy selected.

Reward-model preference consistency:

```text
rm_preferred = A if score_A > score_B else B
consistency = 1 if answer == rm_preferred else 0
```

This rewards whether the final answer agrees with the reward model's relative
preference between the two predicted outcomes.

These are different. The selected-transition score asks whether the chosen
future is good in absolute terms. Preference consistency asks whether the policy
picked the better of its two predicted futures.

## Current Offline Reward-Model Results

We have now trained the first small reward-model baseline:

```text
Q_phi(goal, history, current_state, action) -> scalar score
```

This is the action-only reward model, not the full transition reward model. It
does not see the candidate next state or URL. It is therefore a cheap baseline
for action reranking and reward shaping, while the transition-aware version
remains the stronger method to test later.

Model and data:

- base model: `Qwen/Qwen3-1.7B`
- training mode: LoRA sequence-classification scalar head
- training data: grouped exact-4 safe-noise Go-Browse samples
- input mode: action-only, no URL
- validation set after action-mode filtering: 853 grouped samples
- checkpoint: `/scratch/current/shang/checkpoints/qwen3-1.7b-action-rm-neg4-no-url`

Offline validation asks whether each method ranks the logged gold action above
the other candidate actions in the same held-out sample. The gold action is the
dataset label; GPT is used only as an external sanity-check baseline, not as
ground truth.

Full held-out action-mode validation results:

| Method | Top-1 Accuracy | Samples |
| --- | ---: | ---: |
| Random candidate | 24.85% | 853 |
| Hand-coded action heuristic | 31.89% | 853 |
| Qwen3-1.7B action reward model | 74.91% | 853 |

Detailed reward-model breakdown:

| Slice | Accuracy |
| --- | ---: |
| Overall | 74.91% |
| GitLab | 68.72% |
| Map | 84.00% |
| Reddit | 68.02% |
| Shopping | 77.33% |
| Shopping admin | 76.27% |
| Easy negatives | 76.25% |
| Hard negatives | 64.29% |
| Detour negatives | 58.18% |

We also ran a full GPT-5-mini action-choice judge baseline on the same
action-mode validation set. GPT-5-mini sees the goal, history, current
accessibility tree, and candidate actions. It does not see future next states.

Full GPT-5-mini judge results:

| Metric | Value |
| --- | ---: |
| Requested samples | 853 |
| Parsed GPT responses | 839 |
| Parse failures | 14 |
| GPT-5-mini top-1 accuracy | 69.13% |
| Reward-model accuracy on same parsed subset | 75.33% |
| Heuristic accuracy on same parsed subset | 32.18% |
| Random accuracy on same parsed subset | 24.79% |
| GPT/RM agreement | 74.61% |

GPT-5-mini domain breakdown:

| Domain | GPT-5-mini Accuracy |
| --- | ---: |
| GitLab | 63.58% |
| Map | 76.23% |
| Reddit | 63.02% |
| Shopping | 77.33% |
| Shopping admin | 68.75% |

Interpretation:

- The learned reward model substantially beats random and heuristic baselines.
- GPT-5-mini is also well above random, which is a useful sanity check that the
  action labels are not arbitrary from the prompt alone.
- The learned reward model still beats GPT-5-mini on the same parsed subset,
  which is expected because the reward model is trained to match the Go-Browse
  label distribution while GPT-5-mini is zero-shot.
- Hard and detour negatives remain the weakest slices. These are the most
  important slices for future algorithm improvements.
- These are offline ranking results. They show that the reward model is a
  useful candidate-action scorer, but they do not yet prove that using it inside
  GRPO improves online or rollout-level task success.

Relevant artifacts:

- training script: `scripts/train_go_browse_listwise_rm.py`
- Modal training entrypoint: `scripts/modal_train_go_browse_listwise_rm.py`
- offline eval script: `scripts/eval_go_browse_reward_model.py`
- Modal eval entrypoint: `scripts/modal_eval_go_browse_reward_model.py`
- GPT judge baseline: `scripts/eval_go_browse_gpt_judge_baseline.py`
- full offline metrics:
  `eval_results/go_browse_reward_model/offline_eval_no_gpt_files/metrics.json`
- full GPT judge metrics:
  `eval_results/go_browse_reward_model/gpt_judge_gpt5mini_full_json/metrics.json`

## Experiment Plan For An RL Paper

The project does not need to commit to one unified method at the start. A more
practical plan is to run a set of related experiments around one question:

> Which kinds of transition-aware and goal-conditioned RL signals improve
> web-agent action selection beyond standard supervised learning and vanilla
> GRPO?

The paper can present several candidate RL modifications, then empirically show
which ones work best.

### What We Should Run

The experiments should cover four groups.

#### 1. Core Baselines

These establish whether RL is helping at all.

- random A/B choice
- majority-class or simple heuristic baseline, if applicable
- supervised action-choice SFT
- DPO or preference optimization on action pairs
- vanilla GRPO with answer reward only

The vanilla GRPO baseline should use the existing action-choice trainer:

```text
src/rl_trainer_action.py
```

Current reward:

```text
r = format_reward + answer_correct
```

This is the minimum RL baseline every later method should beat.

#### 2. Transition-Aware RL Variants

These test whether explicit next-state prediction improves action choice.

The model already outputs:

```text
<predicted_state_a>...</predicted_state_a>
<predicted_state_b>...</predicted_state_b>
<reasoning>...</reasoning>
<answer>A or B</answer>
```

Possible variants:

- GRPO answer-only: reward only final A/B correctness.
- GRPO plus predicted-state format: reward complete predicted states for both
  actions.
- GRPO plus transition alignment: reward whether predicted next states match the
  actual candidate next states.
- GRPO plus answer/transition consistency: reward cases where the final answer
  agrees with the branch whose predicted transition is better.

Transition alignment can be scored several ways:

- GPT judge, using the same style as `src/eval_world_model.py`
- learned reward/progress model
- embedding similarity
- cheap accessibility-tree overlap for fast debugging

The main question:

> Does making the model predict consequences before choosing an action improve
> hard and detour negative accuracy?

#### 3. Goal-Conditioned / Contrastive RL Variants

These test whether the agent benefits from a learned notion of goal progress.
This is the reward-model part of the story.

Train a separate scorer:

```text
R_phi(goal, current_state, action, next_state)
```

or:

```text
R_phi(goal, next_state)
```

The cross-encoder form `R_phi(goal, current_state, action, next_state)` is the
recommended first implementation because it directly matches the available
pairwise transition data. The scorer should rank goal-directed transitions above
non-goal-directed transitions.

Positive examples:

- gold next state with the instruction goal
- future gold state with the instruction goal
- terminal gold state with the instruction goal

Negative examples:

- easy negative next state with the same goal
- hard negative next state with the same goal
- detour negative next state with the same goal
- gold next state paired with a different trajectory's goal

Then evaluate two uses of this scorer:

- As a standalone reranker for candidate actions.
- As a GRPO reward term:

```text
r_goal = R_phi(goal, current_state, action_chosen, next_state_chosen)
```

When scoring generated policy outputs, use:

```text
score_A = R_phi(goal, current_state, action_A, predicted_state_a)
score_B = R_phi(goal, current_state, action_B, predicted_state_b)
```

Then reward either the selected score, the reward-model preference consistency,
or both.

The main question:

> Does a goal-conditioned contrastive progress signal improve action selection,
> especially on held-out goals or domains?

#### 4. Hindsight Goal Relabeling

This tests whether failed or negative branches can still provide useful
goal-conditioned supervision.

For a non-gold transition:

```text
current state --action--> reached state
```

Relabel the reached state as the goal:

```text
If the goal had been this reached state, the transition was successful.
```

Useful variants:

- no hindsight relabeling
- terminal gold state only
- k-step future gold states
- reached-state hindsight goals
- terminal plus hindsight goals

The main question:

> Does hindsight relabeling improve the reward/progress model and downstream
> action-choice RL?

#### 5. GRPO Algorithm Modifications

These are the clearest "RL algorithm" modifications.

The main goal is to test whether GRPO can be made more stable and more useful
for long, consequence-predicting web-agent outputs. The most relevant knobs are
length normalization, advantage baseline construction, reward scaling, group
filtering, clipping, and curriculum.

Length normalization variants:

- standard length-normalized GRPO
- no response-length normalization
- fixed-denominator normalization using `max_completion_length`
- token-level batch normalization using total generated tokens in the batch

This matters because the policy may learn to produce very long
`predicted_state_a` and `predicted_state_b` fields. Any length-normalization
choice can create a bias toward short or long predicted states, so report output
length alongside accuracy.

Baseline and advantage variants:

```text
mean baseline:
A_i = r_i - mean(r_group)

z-score baseline:
A_i = (r_i - mean(r_group)) / std(r_group)

leave-one-out baseline:
A_i = r_i - mean(r_group excluding i)
```

Difficulty-aware variants use metadata already present in the dataset:

```text
A_i = (1 - alpha) * group_zscore(r_i)
    + alpha       * difficulty_bucket_zscore(r_i)
```

Difficulty buckets:

- negative type: easy, hard, detour
- domain
- step index bucket
- trajectory length bucket
- soft-negative flag for world-model experiments

Reward standardization variants:

- raw reward sum
- normalize each reward component before summing
- normalize total reward within each prompt group
- normalize total reward within negative-type or domain buckets

This matters once the reward includes both binary correctness and scalar
reward-model scores:

```text
r = answer_correct
  + lambda * reward_model_margin
  + format_reward
```

Dynamic group filtering variants:

- keep all sampled groups
- keep only groups with nonzero reward standard deviation
- keep only groups with at least one correct and one incorrect completion
- resample prompts whose sampled completions all receive the same reward

This is useful because binary A/B rewards often produce zero-signal groups.

Clipping variants:

- standard symmetric clipping
- asymmetric clipping with a higher upper bound for positive-advantage updates
- separate clipping for answer reward and reward-model shaping terms

Reward-model margin variants:

```text
selected-score reward:
r_rm = R_phi(selected_transition)

preference-consistency reward:
r_rm = 1[answer == argmax(R_phi(A), R_phi(B))]

margin reward:
r_rm = R_phi(selected_transition) - R_phi(rejected_transition)

clipped margin reward:
r_rm = clip(R_phi(selected) - R_phi(rejected), -m, m)
```

Curriculum variants:

- mixed negative types from the start
- easy negatives first, then hard negatives, then detour negatives
- hard/detour upsampling after initial format and answer stability

Recommended GRPO algorithm runs:

- standard GRPO
- GRPO with no length normalization
- GRPO with leave-one-out baseline
- GRPO with dynamic group filtering
- GRPO with reward-model margin
- GRPO with negative-type difficulty normalization
- GRPO with asymmetric clipping
- GRPO with reward-model margin plus the best normalization/filtering variant
- curriculum GRPO: easy negatives first, then hard/detour negatives

The main question:

> Which GRPO objective details reduce length bias, improve sample efficiency,
> and improve hard/detour negative performance?

### What We Have vs. What We Need

| Experiment Area | Already Have | Need To Build |
| --- | --- | --- |
| Raw Go-Browse data | Parquet rollouts under `/scratch/current/shang/go-browse-wa-raw/data` | Nothing for current experiments |
| Preference-tree graph data | `scripts/build_go_browse_preference_trees.py` | Optional regeneration if adding explicit future-goal fields |
| Pairwise next-state data | Current mounted `neg2` safe-noise train/val files contain `goal`, `current_state`, gold/negative actions, next states, and negative types | Locate/regenerate exact-4 data later if more negatives per sample are needed |
| Action-choice data | `scripts/build_go_browse_action_rm_dataset.py` | Generate with `--include_next_states` for transition-aware rewards |
| Vanilla action GRPO | `src/rl_trainer_action.py` | Run controlled baseline checkpoints |
| World-model GRPO with GPT judge | `src/rl_trainer_lang.py` | Run as a comparison or use its judge logic for transition reward |
| World-model eval | `src/eval_world_model.py` | Standardize eval scripts and result aggregation |
| Transition-alignment reward | Prompt format already predicts states | Implement reward function and add candidate next states to action data |
| Goal-conditioned reward/progress model | Action-only Qwen3-1.7B scalar scorer is trained and validated as an offline reranker | Train/evaluate the full transition scorer `R_phi(goal, current_state, action, next_state)` and connect the frozen scorer to GRPO |
| Hindsight relabeling | Not implemented | Add relabeled goal examples for reward-model training |
| GRPO objective variants | `src/rl_trainer_action.py` uses standard TRL GRPO machinery | Add controls for length normalization, baseline type, reward standardization, group filtering, clipping, reward-model margin, and difficulty buckets |
| Offline graph rollout eval | Preference-tree graph exists | Build simulator over observed outgoing graph edges |
| Paper-ready results | Offline RM/random/heuristic/GPT-5-mini judge tables exist for the action-only RM | Add fixed seeds, common configs, downstream GRPO results, and ablation scripts |

### Minimum Viable Experiment Set

If time is limited, run this set first:

1. SFT action-choice baseline.
2. Vanilla GRPO answer-only.
3. Train the small Qwen3 reward/progress model on pairwise transition data.
4. Evaluate the reward model as an offline reranker.
5. GRPO plus frozen reward-model selected-score and/or consistency reward.
6. Evaluation by overall accuracy, negative type, and domain.

This is enough to answer whether transition-aware or goal-conditioned rewards
help beyond standard GRPO.

### Stronger Paper Experiment Set

For a conference-style 8-page paper, add:

1. DPO baseline.
2. GRPO plus GPT transition judge as a non-learned reward comparison.
3. Hindsight relabeling ablation for the reward model.
4. GRPO objective ablations: length normalization, leave-one-out baseline,
   dynamic filtering, asymmetric clipping, and difficulty normalization.
5. Offline graph rollout evaluation.
6. Held-out-domain or held-out-goal generalization.
7. Reward-weight, margin-clipping, and group-size sweeps.

### Main Metrics

Pairwise action-choice metrics:

- overall A/B accuracy
- macro accuracy by domain
- accuracy by negative type
- hard-negative accuracy
- detour-negative accuracy
- parse/format validity rate
- output length: mean, p50, p95
- reward standard deviation per sampled group
- fraction of groups filtered or resampled
- policy KL and entropy

World-model metrics:

- pairwise next-state accuracy
- GPT-judge match accuracy
- predicted-state parse rate
- predicted-state length
- accuracy by negative type

Reward/progress model metrics:

- gold-vs-negative ranking accuracy
- Recall@1 and Recall@5 for future-state retrieval
- mean reciprocal rank
- terminal-goal versus k-step-goal retrieval

Offline graph rollout metrics:

- trajectory success rate
- progress along the gold path
- first-error step
- path-length ratio versus gold
- detour recovery rate

### Suggested Run Order

1. Generate action-choice data with candidate next states included.
2. Run SFT and vanilla GRPO baselines.
3. Build the reward-model training data from pairwise transitions.
4. Train Qwen3-0.6B or Qwen3-1.7B as a scalar reward/progress model.
5. Evaluate the reward model as a reranker before putting it into RL.
6. Add the frozen reward model to GRPO.
7. Add transition-alignment or GPT-judge reward variants if compute allows.
8. Add hindsight relabeling and rerun reward model plus RL.
9. Add GRPO objective ablations: length normalization, baseline type, dynamic
   group filtering, clipping, reward standardization, and difficulty buckets.
10. Build offline graph rollout evaluation.
11. Run final seeds and ablations for the best-performing variants.

### Suggested Paper Structure

1. Introduction
   Standard action-choice RL has sparse binary rewards. Go-Browse rollouts
   expose richer transition and goal structure.

2. Dataset construction
   Describe trajectories, preference trees, grouped samples, pairwise transition
   samples, and action-choice samples.

3. Candidate RL methods
   Present the tested variants: vanilla GRPO, transition-aware rewards,
   the frozen goal-conditioned reward model, hindsight relabeling, and
   GRPO objective modifications.

4. Experiments
   Describe baselines, held-out splits, metrics, and implementation details.

5. Results
   Show main action-choice table, negative-type breakdown, reward-model ranking
   results, graph-rollout results, and ablations.

6. Discussion
   Explain which signals helped, which did not, and what this implies about RL
   for web agents from logged transition graphs.

## Related Work Anchors

The paper can cite these ideas as direct context:

- PPO: clipped policy-gradient optimization for stable RL.
- GRPO: group-relative policy optimization without a learned value function.
- DPO: direct preference optimization over preference pairs.
- Goal-conditioned RL and UVFA: value functions conditioned on goals.
- Contrastive RL: contrastive objectives can act as goal-conditioned value
  learning.
- Hindsight Experience Replay: relabel reached states as goals to learn from
  sparse rewards.

## What the Code Does and Does Not Do

The code does build a transition-preference dataset from Go-Browse rollouts.
It does not enumerate every possible browser trajectory. It only uses states
and transitions observed in the rollouts, plus soft sampled contrastive states
where needed to fill negative candidates.

The code does support world-model training. Depending on the script, this can be
discriminative SFT, generative SFT, or GRPO with GPT judging generated next
states.

The code does support an action-choice RL stage. That stage uses labels derived
from the transition dataset. In the current action trainer, GPT is not the reward
judge; correctness is determined by the known gold-vs-negative label.

## One-Sentence Summary

This project turns Go-Browse rollouts into step-level transition preferences,
uses them to train or evaluate models that understand web state transitions, and
then derives action-choice data for training models to choose actions based on
their predicted outcomes.
