# LIBERO Pre-SFT Evaluation Checklist

Select one **model, harness, and inference settings** combination for SFT and RL. See the [experiment design](evaluation-before-sft-on-libero.md) for the full protocol and model settings.

## 1. Experiment Matrix and Fixed Conditions

| Factor | Levels |
| --- | --- |
| Model variant | Qwen3.8-27B NF4, Qwen3.5-9B BF16, Gemma 4 12B BF16, Gemma 4 12B NF4 (Unsloth + bitsandbytes) |
| Harness | PyRUA-Lean `env-only` code-cell loop. PEAR is excluded from the active experiment matrix. |
| Thinking settings | Compare thinking enabled and disabled in matched PyRUA-Lean NF4 runs only. Where the model supports effort levels, also compare low/high effort. Keep the token cap, model precision, harness, tasks, and initial states fixed within each pair. BF16 thinking-off controls and new PEAR direct-action runs are omitted to save GPU time. |

- [x] Record the executed configurations in the Run Register; additional matrix configurations remain future work.
- [ ] Fix the standard LIBERO version, task instructions, and official success predicate. Use the same nine episodes across Object 7, Spatial 0, and Goal 3 for every configuration.
- [ ] Verify that the active PyRUA-Lean runner loads the requested initial states. Use `trial_id=0,1,2` for each task and simulator seed `7`. Record the model sampling seed separately.
- [ ] Match the task's native control-step budget, per-turn generation cap, and total context budget. Hold the other settings fixed when comparing one factor.
- [ ] For the Gemma 4 12B BF16 and NF4 comparison, use the same checkpoint revision and Unsloth generation path for both arms.
- [ ] Run thinking-disabled PyRUA-Lean controls only for Qwen3.8-27B NF4 and Gemma 4 12B NF4. BF16 thinking-off controls and new PEAR experiments are omitted to save GPU time. Compare success, verified milestones, valid closed-loop steps, generation tokens, repetition loops, and wall time against the matched thinking-enabled NF4 run. Do not substitute a 4K/8K token-cap comparison for this control.

Current execution scope: active E1 records use only PyRUA-Lean `env-only`. PEAR result rows are omitted from this document; their raw logs remain in the original output directories. All active E1 runs use Object 7, Spatial 0, and Goal 3 with `trial_id=0,1,2` and simulator seed `7`.

## 2. Experiments and Criteria

| Experiment | Criteria | Unit of comparison |
| --- | --- | --- |
| **Experiment 1 · LIBERO Closed-Loop Evaluation** | 1. Task success and progress, 3. Valid closed-loop steps | Model + harness + inference settings |
| **Experiment 2 · Inference Memory and Context Capacity** | 2. Inference memory and context capacity | Model, measured on the same GPU in the same inference environment |

- [ ] **E1 · Task success and progress.** Report official successes out of nine for each configuration. If there are zero successes, review each video and step-by-step record. Note the furthest verified milestone and the step that shows it. Use the same milestones for a given task across configurations.
- [ ] **E1 · Valid closed-loop steps.** Count one step when the agent receives an observation, produces a valid action, and the environment executes it. Observation-only turns and rejected actions count as zero. Compare step counts at similar task progress and budgets.
- [ ] **E2 · Context capacity.** Build test requests the same way across models. For each tested length, record total context tokens, peak allocated and reserved GPU memory, and whether the run passed or hit OOM. Report the largest passing length and the shortest length that hit OOM.
- [ ] **E2 · Refine large brackets.** If the largest passing and lowest OOM context differ by more than 10,000 tokens, measure their midpoint and continue bisecting the remaining pass/OOM bracket. Reuse existing points; do not stop after the first coarse OOM point.

## 3. Reproduction and Selection

- [ ] Assign each run a `run_id` that links to the exact command, code and model revisions, quantization, backend, GPU, sampling settings, and budgets.
- [ ] Keep raw measurements, action logs, and videos. Link manual review notes to the `run_id`, task, initial state, and supporting step number. Label pilot and incomplete results separately.
- [ ] Specify the minimum required context, screen models with E2, then use E1 to select one configuration from the eligible models.

## 4. Fillable Tables

### Run Register

| Run ID | Experiment | Model | Quantization | Harness | Thinking setting | Status | Settings and logs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pyrua-qwen35-8192` | E1 | Qwen3.5-9B | BF16 | PyRUA-Lean `env-only` | Enabled; 8,192-token turn cap | Smoke running; full run queued | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-qwen35-9b-8192/) |
| `pyrua-gemma4-8192` | E1 | Gemma 4 12B | BF16 | PyRUA-Lean `env-only` | Enabled; 8,192-token turn cap | Queued | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-gemma4-12b-8192/) |
| `pyrua-qwen38-xhigh-8192` | E1 | Qwen3.8-27B | NF4 | PyRUA-Lean `env-only` | `xhigh`; 8,192-token turn cap | Queued | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-qwen38-27b-8192/) |
| `context-qwen38-nf4` | E2 | Qwen3.8-27B | NF4 | Two-image capacity probe | Embedding offload | Complete | [Results](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) |
| `context-qwen35-bf16` | E2 | Qwen3.5-9B | BF16 | Two-image capacity probe | Automatic embedding offload | Complete | [Run directory](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/) |
| `context-gemma4-bf16` | E2 | Gemma 4 12B | BF16 | Two-image capacity probe | SDPA; no embedding offload | Complete | [Run directory](../../vlm-qlora-lab/outputs/gemma4-12b-context-capacity/) |
| `context-gemma4-nf4` | E2 | Gemma 4 12B | NF4 | Two-image capacity probe | Unsloth FastVisionModel + bitsandbytes | Queued | Unsloth + bitsandbytes |
| `context-gemma4-unsloth-bf16` | E2 | Gemma 4 12B | BF16 | Two-image capacity probe | Unsloth FastVisionModel | Queued | Matched Unsloth BF16 arm |
| `pyrua-gemma4-unsloth-bf16-8192` | E1 | Gemma 4 12B | BF16 | PyRUA-Lean `env-only` | Enabled; 8,192-token turn cap | Queued | Matched Unsloth BF16 arm |
| `pyrua-gemma4-nf4-8192` | E1 | Gemma 4 12B | NF4 | PyRUA-Lean `env-only` | Enabled; 8,192-token turn cap | Queued | Unsloth + bitsandbytes |
| `pyrua-qwen38-nf4-nothink-8192` | E1 | Qwen3.8-27B | NF4 | PyRUA-Lean `env-only` | Disabled; 8,192-token turn cap | Queued | Matched thinking-off control |
| `pyrua-gemma4-nf4-nothink-8192` | E1 | Gemma 4 12B | NF4 | PyRUA-Lean `env-only` | Disabled; 8,192-token turn cap | Queued | Matched thinking-off control |
| `context-gemma4-nf4-refine` | E2 | Gemma 4 12B | NF4 | 32K–64K refinement; 40K/48K/56K/60K tokens | Queued | Unsloth + bitsandbytes |
| `context-gemma4-unsloth-bf16-refine` | E2 | Gemma 4 12B | BF16 | 32K–64K refinement; 40K/48K/56K/60K tokens | Queued | Unsloth FastVisionModel |

### Experiment 1 · Completed Run Summary

Use the automatic PyRUA-Lean table below for active E1 results. PEAR summaries are omitted from the active record; raw trajectories remain available in the original output directories.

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

| Run ID | Model | Quantization | Total context tokens | Peak allocated (GiB) | Peak reserved (GiB) | Pass or OOM |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `context-qwen38-nf4` | Qwen3.8-27B | NF4 | 32,768 | 26.794 | 27.406 | Pass |
| `context-qwen38-nf4` | Qwen3.8-27B | NF4 | 81,920 | 39.045 | 39.867 | Pass |
| `context-qwen38-nf4` | Qwen3.8-27B | NF4 | 98,304 | 43.128 | 44.420 | Pass |
| `context-qwen38-nf4` | Qwen3.8-27B | NF4 | 114,688 | 46.759 | 46.834 | OOM |
| `context-qwen38-nf4` | Qwen3.8-27B | NF4 | 131,072 | 46.205 | 46.852 | OOM |

### Model Screening and Final Selection

- **Minimum required context (tokens):** 32,768 for the current E1 configuration.

| Model | Quantization | E2 run ID | Highest passing context (tokens) | Lowest OOM point (tokens) | Eligible for E1 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | NF4 | `context-qwen38-nf4` + bisection | 106,496 | 114,688 | Yes |
| Qwen3.5-9B | BF16 | `context-qwen35-bf16` + bisection | 180,224 | 188,416 | Yes |
| Gemma 4 12B | BF16 | `context-gemma4-bf16` | 32,768 | 65,536 | Yes |
| Gemma 4 12B | BF16 | `context-gemma4-unsloth-bf16` + refinement | 40,960 | 49,152 | Yes |
| Gemma 4 12B | NF4 | `context-gemma4-nf4` + refinement | 57,344 | 61,440 | Yes |

The [raw Qwen3.8-27B capacity log](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) records NF4 weights for every measured point. The BF16 checkpoint exceeds the single-GPU memory budget. All final pass/OOM brackets are at most 10,000 tokens wide.

- **Selected E1 run ID and reason:** `pyrua-qwen38-xhigh-8192` is the provisional SFT candidate: 2/9 environment successes, versus 0/9 with thinking disabled. Final selection remains subject to milestone and trajectory review.

<!-- PRE_SFT_AUTOMATIC_UPDATE -->
## Automatic experiment update
Recorded at 2026-12-07 04:35:41 +0800. Milestones and recovery labels remain pending manual review.

### PyRUA-Lean env-only E1

| Model | Quantization | Completed episodes | Environment successes | Status counts | Logs |
| --- | --- | ---: | ---: | --- | --- |
| qwen35-9b | BF16 | 9 | 0 | `{"call_budget": 2, "completed": 7}` | `pyrua-envonly-qwen35-9b-8192` |
| qwen35-9b / thinking off | BF16 | 0 | 0 | `{}` | `pyrua-envonly-qwen35-9b-nothink-8192` |
| gemma4-12b | BF16 | 9 | 1 | `{"call_budget": 7, "completed": 2}` | `pyrua-envonly-gemma4-12b-8192` |
| gemma4-12b / thinking off | BF16 | 0 | 0 | `{}` | `pyrua-envonly-gemma4-12b-nothink-8192` |
| qwen38-27b | NF4 | 9 | 2 | `{"call_budget": 2, "completed": 7}` | `pyrua-envonly-qwen38-27b-8192` |
| qwen38-27b / thinking off | NF4 | 9 | 0 | `{"call_budget": 3, "completed": 6}` | `pyrua-envonly-qwen38-27b-nothink-8192` |
| gemma4-12b-unsloth-bf16 | BF16 | 9 | 1 | `{"call_budget": 7, "completed": 2}` | `pyrua-envonly-gemma4-12b-unsloth-bf16-8192` |
| gemma4-12b-unsloth-bf16 / thinking off | BF16 | 0 | 0 | `{}` | `pyrua-envonly-gemma4-12b-unsloth-bf16-nothink-8192` |
| gemma4-12b-nf4 | NF4 | 9 | 0 | `{"call_budget": 6, "completed": 3}` | `pyrua-envonly-gemma4-12b-nf4-8192` |
| gemma4-12b-nf4 / thinking off | NF4 | 9 | 0 | `{"call_budget": 2, "completed": 7}` | `pyrua-envonly-gemma4-12b-nf4-nothink-8192` |

### E2 measured context points

| Model | Quantization | Context tokens | Peak allocated GiB | Peak reserved GiB | Result |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.8-27B | NF4 | 32,768 | 26.794 | 27.406 | ok |
| Qwen3.8-27B | NF4 | 81,920 | 39.045 | 39.867 | ok |
| Qwen3.8-27B | NF4 | 98,304 | 43.128 | 44.420 | ok |
| Qwen3.8-27B | NF4 | 106,496 | 45.170 | 46.783 | ok |
| Qwen3.8-27B | NF4 | 114,688 | 46.759 | 46.834 | oom |
| Qwen3.8-27B | NF4 | 131,072 | 46.205 | 46.852 | oom |
| Qwen3.5-9B | BF16 | 32,768 | 21.000 | 21.219 | ok |
| Qwen3.5-9B | BF16 | 65,536 | 27.330 | 27.588 | ok |
| Qwen3.5-9B | BF16 | 81,920 | 28.923 | 29.229 | ok |
| Qwen3.5-9B | BF16 | 98,304 | 35.412 | 35.977 | ok |
| Qwen3.5-9B | BF16 | 114,688 | 38.053 | 38.711 | ok |
| Qwen3.5-9B | BF16 | 131,072 | 40.693 | 41.408 | ok |
| Qwen3.5-9B | BF16 | 163,840 | 45.975 | 46.830 | ok |
| Qwen3.5-9B | BF16 | 180,224 | 46.661 | 46.814 | ok |
| Qwen3.5-9B | BF16 | 188,416 | 46.532 | 46.717 | oom |
| Qwen3.5-9B | BF16 | 196,608 | 46.720 | 46.768 | oom |
| Gemma 4 12B | BF16 | 32,768 | 40.288 | 42.277 | ok |
| Gemma 4 12B | BF16 | 32,768 | 40.296 | 41.008 | ok |
| Gemma 4 12B | BF16 | 40,960 | 46.668 | 46.883 | ok |
| Gemma 4 12B | BF16 | 49,152 | 46.383 | 46.766 | oom |
| Gemma 4 12B | BF16 | 57,344 | 46.567 | 46.688 | oom |
| Gemma 4 12B | BF16 | 61,440 | 46.337 | 46.846 | oom |
| Gemma 4 12B | BF16 | 65,536 | 41.430 | 43.721 | oom |
| Gemma 4 12B | BF16 | 65,536 | 41.439 | 43.721 | oom |
| Gemma 4 12B | NF4 | 32,768 | 25.231 | 25.748 | ok |
| Gemma 4 12B | NF4 | 40,960 | 31.603 | 32.234 | ok |
| Gemma 4 12B | NF4 | 49,152 | 38.724 | 39.500 | ok |
| Gemma 4 12B | NF4 | 57,344 | 46.595 | 46.844 | ok |
| Gemma 4 12B | NF4 | 61,440 | 46.476 | 46.820 | oom |
| Gemma 4 12B | NF4 | 65,536 | 46.342 | 46.605 | oom |

Qwen3.5-9B's long-context Unsloth load enabled embedding offload automatically; the final setup record reports the actual device. Gemma 4 used SDPA. OOM memory is measured at failure. No full LIBERO benchmark or milestone claim is made.
