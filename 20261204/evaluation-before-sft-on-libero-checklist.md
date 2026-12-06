# LIBERO Pre-SFT Evaluation Checklist

Select one **model, harness, and inference settings** combination for SFT and RL. See the [experiment design](evaluation-before-sft-on-libero.md) for the full protocol and model settings.

## 1. Experiment Matrix and Fixed Conditions

| Factor | Levels |
| --- | --- |
| Model | Qwen3.8-27B, Qwen3.5-9B, Gemma 4 12B |
| Harness | PEAR direct-action loop, PyRUA-Lean `env-only` |
| Thinking settings | `low` and `xhigh` for Qwen3.8. Thinking caps of 1,024 and 4,096 tokens for Qwen3.5 and Gemma 4. |

- [ ] Mark which of the 12 configurations in the full matrix will run.
- [ ] Fix the standard LIBERO version, task instructions, and official success predicate. Use the same nine episodes across Object 7, Spatial 0, and Goal 3 for every configuration.
- [ ] Verify that both harnesses load the same initial states. Use `trial_id=0,1,2` for each task and simulator seed `7`. Record the model sampling seed separately.
- [ ] Match the task's native control-step budget, per-turn generation cap, and total context budget. Hold the other settings fixed when comparing one factor.

Current execution scope: the completed runs below use only the PEAR direct-action loop. Qwen3.5-9B and Gemma 4 12B have matched 4,096- and 8,192-token generation-cap runs; Qwen3.8-27B has an 8,192-token `xhigh` run. The PyRUA-Lean and full 12-configuration comparisons have not been run. All completed E1 runs use Object 7, Spatial 0, and Goal 3 with `trial_id=0,1,2` and simulator seed `7`.

## 2. Experiments and Criteria

| Experiment | Criteria | Unit of comparison |
| --- | --- | --- |
| **Experiment 1 · LIBERO Closed-Loop Evaluation** | 1. Task success and progress, 3. Valid closed-loop steps | Model + harness + inference settings |
| **Experiment 2 · Inference Memory and Context Capacity** | 2. Inference memory and context capacity | Model, measured on the same GPU in the PEAR inference environment |

- [ ] **E1 · Task success and progress.** Report official successes out of nine for each configuration. If there are zero successes, review each video and step-by-step record. Note the furthest verified milestone and the step that shows it. Use the same milestones for a given task across configurations.
- [ ] **E1 · Valid closed-loop steps.** Count one step when the agent receives an observation, produces a valid action, and the environment executes it. Observation-only turns and rejected actions count as zero. Compare step counts at similar task progress and budgets.
- [ ] **E2 · Context capacity.** Build test requests the same way across models. For each tested length, record total context tokens, peak allocated and reserved GPU memory, and whether the run passed or hit OOM. Report the largest passing length and the shortest length that hit OOM.

## 3. Reproduction and Selection

- [ ] Assign each run a `run_id` that links to the exact command, code and model revisions, quantization, backend, GPU, sampling settings, and budgets.
- [ ] Keep raw measurements, action logs, and videos. Link manual review notes to the `run_id`, task, initial state, and supporting step number. Label pilot and incomplete results separately.
- [ ] Specify the minimum required context, screen models with E2, then use E1 to select one configuration from the eligible models.

## 4. Fillable Tables

### Run Register

| Run ID | Experiment | Model | Harness | Thinking setting | Status | Settings and logs |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | | |

### Experiment 1 · Closed-Loop Episode Review

Copy the nine rows for each configuration. Use `Unknown` when the available evidence does not establish a milestone.

- **Run ID:**
- **Official successes out of nine:**

| LIBERO task | Trial ID | Official success | End reason | Furthest verified milestone | Evidence step | Valid closed-loop steps | Video and action log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Object 7 | 0 | | | | | | |
| Object 7 | 1 | | | | | | |
| Object 7 | 2 | | | | | | |
| Spatial 0 | 0 | | | | | | |
| Spatial 0 | 1 | | | | | | |
| Spatial 0 | 2 | | | | | | |
| Goal 3 | 0 | | | | | | |
| Goal 3 | 1 | | | | | | |
| Goal 3 | 2 | | | | | | |

### Experiment 2 · Inference Memory and Context Capacity

Record one row per tested length. Mark the lowest OOM point as `Not observed` if all tested lengths pass.

| Run ID | Model | Total context tokens | Peak allocated (GiB) | Peak reserved (GiB) | Pass or OOM |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

### Model Screening and Final Selection

- **Minimum required context (tokens):**

| Model | E2 run ID | Highest passing context (tokens) | Lowest OOM point (tokens) | Eligible for E1 |
| --- | --- | --- | --- | --- |
| | | | | |

- **Selected E1 run ID and reason:**
