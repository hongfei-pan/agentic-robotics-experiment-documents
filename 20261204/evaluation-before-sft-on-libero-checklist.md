# LIBERO Pre-SFT Evaluation Checklist

Select one **model, harness, and inference settings** combination for SFT and RL. See the [experiment design](evaluation-before-sft-on-libero.md) for the full protocol and model settings.

## 1. Experiment Matrix and Fixed Conditions

**Table 1. Experiment matrix and fixed conditions.**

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

**Table 2. Experiments, criteria, and units of comparison.**

| Experiment | Criteria | Unit of comparison |
| --- | --- | --- |
| **Experiment 1 · LIBERO Closed-Loop Evaluation** | 1. Task success and progress, 5. Valid closed-loop steps | Model + harness + inference settings |
| **Experiment 2 · Inference Memory and Context Capacity** | 2. Inference memory and context capacity | Model, measured on the same GPU in the same inference environment |
| **Experiment 3 · Unsloth QLoRA SFT Context Capacity** | 3. Training memory and context capacity | Gemma 4 12B NF4 versus Qwen3.8-27B NF4 on the same GPU |
| **Experiment 4 · GRPO and PPO Context Capacity** | 4. End-to-end RL memory and context capacity | Gemma 4 12B NF4 and Qwen3.8-27B NF4; GRPO versus PPO on the same GPU |

- [ ] **E1 · Task success and progress.** Report official successes out of nine for each configuration. If there are zero successes, review each video and step-by-step record. Note the furthest verified milestone and the step that shows it. Use the same milestones for a given task across configurations.
- [ ] **E1 · Valid closed-loop steps.** Count one step when the agent receives an observation, produces a valid action, and the environment executes it. Observation-only turns and rejected actions count as zero. Compare step counts at similar task progress and budgets.
- [x] **E2 · Context capacity.** Build test requests the same way across models. For each tested length, record total context tokens, peak allocated and reserved GPU memory, and whether the run passed or hit OOM. Report the largest passing length and the shortest length that hit OOM.
- [ ] **E2 · Refine large brackets.** If the largest passing and lowest OOM context differ by more than 10,000 tokens, measure their midpoint and continue bisecting the remaining pass/OOM bracket. Reuse existing points; do not stop after the first coarse OOM point.
- [x] **E3 · Match the Unsloth QLoRA configuration.** Load only Gemma 4 12B NF4 and Qwen3.8-27B NF4 with `load_in_4bit=True` and `full_finetuning=False`. Use Unsloth's model-specific loader, LoRA rank/alpha 16, language attention and MLP adapters, Unsloth gradient checkpointing, and 8-bit AdamW. Use batch size and gradient accumulation 1; do not tune vision layers.
- [x] **E3 · Measure Gemma training context from small to large.** Gemma 4 12B NF4 completed 1,024 through 65,536 tokens with full forward/backward/optimizer steps, GPU peaks, one-second host RAM/CPU sampling, and no observed OOM. Loss and adapter quality are not evaluation criteria.
- [ ] **E3 · Complete the Qwen training-context record.** Qwen3.8-27B NF4 passed through 32,768 tokens on retry, but the initial 32K scan and later 65K point caused host RAM OOM. Complete per-point host-resource records and a stable pass/OOM boundary are still missing.
- [x] **E4 · Measure GRPO and PPO without quality claims.** Test Gemma 4 12B NF4 and Qwen3.8-27B NF4 with the E3 QLoRA settings. Use total context = prompt + 2 completion tokens (65,534 prompt tokens at the largest tested point), rollout and training microbatch 1, serial rollout/update, and synthetic rewards. GRPO uses two serial completions and the shared base with adapters disabled as reference. PPO uses one completion, an independent NF4 QLoRA critic with a value head, and the shared actor base as reference. These are explicit one-step probes; PPO is not a TRL PPOTrainer run because TRL 1.15 does not provide PPO.
- [x] **E4 · Complete the Gemma and Qwen GRPO boundaries.** Full pass requires actual rollout, old/reference/value computation, and update. Gemma GRPO/PPO are complete at 1K resolution with CUDA allocated-memory gaps ≤1 GiB. Qwen GRPO is complete at 512-token resolution: 52,224 full pass and 52,736 update host RAM OOM. A 48 GiB per-process host RAM limit and one-second resource sampling are used.
- [ ] **E4 · Complete Qwen PPO bisection.** Qwen PPO passed 16,384 tokens; 20,480 was interrupted by a system reboot during update and is not classified as OOM. The next observed CUDA OOM is 24,576. The boundary remains incomplete.

## 3. Reproduction and Selection

- [ ] Assign each run a `run_id` that links to the exact command, code and model revisions, quantization, backend, GPU, sampling settings, and budgets.
- [ ] Keep raw measurements, action logs, and videos. Link manual review notes to the `run_id`, task, initial state, and supporting step number. Label pilot and incomplete results separately.
- [ ] Specify the minimum required context, screen models with E2, then use E1 to select one configuration from the eligible models.

## 4. Run Register and Review Template

### Run Register

**Table 3. Run register.**

| Run ID | Experiment | Model | Quantization | Harness | Thinking setting | Status | Settings and logs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qlora-context-qwen38-nf4` | E3 | Qwen3.8-27B | NF4 | One-step Unsloth QLoRA capacity probe | 1,024–65,536 tokens; stop at first OOM | Paused; 32,768 passed on retry; host RAM OOM in initial 32K scan and at 65K | [Run directory](../../vlm-qlora-lab/outputs/qwen38-qlora-context-capacity/) |
| `qlora-context-gemma4-nf4` | E3 | Gemma 4 12B | NF4 | One-step Unsloth QLoRA capacity probe | 1,024–65,536 tokens; stop at first OOM | Complete through 65,536; 48 GiB host RAM limit | [Results](../../vlm-qlora-lab/outputs/gemma4-12b-qlora-context-capacity/results.jsonl) |
| `rl-context-gemma4-grpo` | E4 | Gemma 4 12B | NF4 | One-step GRPO rollout/update probe | 2 serial completions; 1K-resolution bisection | Complete; full pass 50,176; failure 51,200 | [Bisection results](../../vlm-qlora-lab/outputs/gemma4-12b-grpo-bisect/bisection.jsonl) |
| `rl-context-gemma4-ppo` | E4 | Gemma 4 12B | NF4 | One-step PPO actor/critic probe | 1 completion + independent critic; 1K bisection | Complete; full pass 37,888; failure 38,912 | [Bisection results](../../vlm-qlora-lab/outputs/gemma4-12b-ppo-bisect/bisection.jsonl) |
| `rl-context-qwen38-grpo` | E4 | Qwen3.8-27B | NF4 | One-step GRPO rollout/update probe | 2 serial completions; 512-token final bracket | Complete; full pass 52,224; host RAM OOM 52,736 | [Run directory](../../vlm-qlora-lab/outputs/qwen38-27b-grpo-bisect/) |
| `rl-context-qwen38-ppo` | E4 | Qwen3.8-27B | NF4 | One-step PPO actor/critic probe | 1 completion + independent critic; interrupted bisection | Paused; full pass 16,384; 20,480 interrupted; OOM 24,576 | [Run directory](../../vlm-qlora-lab/outputs/qwen38-27b-ppo-bisect/) |

### Closed-Loop Episode Review Template

Copy the nine rows for each configuration. Use `Unknown` when the available evidence does not establish a milestone.

- **Run ID:**
- **Official successes out of nine:**

**Table 4. Closed-loop episode review template.**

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

## 5. Experiment Results

<!-- PRE_SFT_AUTOMATIC_UPDATE -->
Recorded at 2026-12-08 09:19:55 +0800. Milestones and recovery labels remain pending manual review.

### E1 · LIBERO task evaluation

| Model | Quantization | Completed episodes | Environment successes | Status counts | Logs |
| --- | --- | ---: | ---: | --- | --- |
| qwen35-9b | BF16 | 9 | 0 | `{"call_budget": 2, "completed": 7}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-qwen35-9b-8192/) |
| gemma4-12b | BF16 | 9 | 1 | `{"call_budget": 7, "completed": 2}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-gemma4-12b-8192/) |
| qwen38-27b | NF4 | 9 | 2 | `{"call_budget": 2, "completed": 7}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-qwen38-27b-8192/) |
| qwen38-27b / thinking off | NF4 | 9 | 0 | `{"call_budget": 3, "completed": 6}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-qwen38-27b-nothink-8192/) |
| gemma4-12b-unsloth-bf16 | BF16 | 9 | 1 | `{"call_budget": 7, "completed": 2}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-gemma4-12b-unsloth-bf16-8192/) |
| gemma4-12b-nf4 | NF4 | 9 | 0 | `{"call_budget": 6, "completed": 3}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-gemma4-12b-nf4-8192/) |
| gemma4-12b-nf4 / thinking off | NF4 | 9 | 0 | `{"call_budget": 2, "completed": 7}` | [Run directory](../../vlm-qlora-lab/outputs/pyrua-envonly-gemma4-12b-nf4-nothink-8192/) |

### E2 · Inference context capacity

| Model | Quantization | Run | Model memory (GiB) | Context memory (GiB) | Context tokens | Peak allocated (GiB) | Peak reserved (GiB) | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) | 18.452 | 8.342 | 32,768 | 26.794 | 27.406 | ok |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) | 18.452 | 20.593 | 81,920 | 39.045 | 39.867 | ok |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) | 18.452 | 24.676 | 98,304 | 43.128 | 44.420 | ok |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) | 18.452 | 28.307 | 114,688 | 46.759 | 46.834 | oom |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl) | 18.452 | 27.753 | 131,072 | 46.205 | 46.852 | oom |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 5.359 | 32,768 | 21.000 | 21.219 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 11.689 | 65,536 | 27.330 | 27.588 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 13.282 | 81,920 | 28.923 | 29.229 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 19.771 | 98,304 | 35.412 | 35.977 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 22.412 | 114,688 | 38.053 | 38.711 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 25.052 | 131,072 | 40.693 | 41.408 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 30.334 | 163,840 | 45.975 | 46.830 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity/results.jsonl) | 15.641 | 31.079 | 196,608 | 46.720 | 46.768 | oom |
| Gemma 4 12B | BF16 | [context-gemma4-bf16](../../vlm-qlora-lab/outputs/gemma4-12b-context-capacity/results.jsonl) | 22.285 | 18.003 | 32,768 | 40.288 | 42.277 | ok |
| Gemma 4 12B | BF16 | [context-gemma4-bf16](../../vlm-qlora-lab/outputs/gemma4-12b-context-capacity/results.jsonl) | 22.285 | 19.145 | 65,536 | 41.430 | 43.721 | oom |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity/results.jsonl) | 22.286 | 18.010 | 32,768 | 40.296 | 41.008 | ok |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity/results.jsonl) | 22.286 | 19.153 | 65,536 | 41.439 | 43.721 | oom |
| Gemma 4 12B | NF4 | [context-gemma4-nf4](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity/results.jsonl) | 7.221 | 18.010 | 32,768 | 25.231 | 25.748 | ok |
| Gemma 4 12B | NF4 | [context-gemma4-nf4](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity/results.jsonl) | 7.221 | 39.121 | 65,536 | 46.342 | 46.605 | oom |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16-refine](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity-refine/results.jsonl) | 22.286 | 24.382 | 40,960 | 46.668 | 46.883 | ok |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16-refine](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity-refine/results.jsonl) | 22.286 | 24.097 | 49,152 | 46.383 | 46.766 | oom |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16-refine](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity-refine/results.jsonl) | 22.286 | 24.281 | 57,344 | 46.567 | 46.688 | oom |
| Gemma 4 12B | BF16 | [context-gemma4-unsloth-bf16-refine](../../vlm-qlora-lab/outputs/gemma4-12b-unsloth-bf16-context-capacity-refine/results.jsonl) | 22.286 | 24.051 | 61,440 | 46.337 | 46.846 | oom |
| Gemma 4 12B | NF4 | [context-gemma4-nf4-refine](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity-refine/results.jsonl) | 7.221 | 24.382 | 40,960 | 31.603 | 32.234 | ok |
| Gemma 4 12B | NF4 | [context-gemma4-nf4-refine](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity-refine/results.jsonl) | 7.221 | 31.503 | 49,152 | 38.724 | 39.500 | ok |
| Gemma 4 12B | NF4 | [context-gemma4-nf4-refine](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity-refine/results.jsonl) | 7.221 | 39.374 | 57,344 | 46.595 | 46.844 | ok |
| Gemma 4 12B | NF4 | [context-gemma4-nf4-refine](../../vlm-qlora-lab/outputs/gemma4-12b-nf4-context-capacity-refine/results.jsonl) | 7.221 | 39.255 | 61,440 | 46.476 | 46.820 | oom |
| Qwen3.8-27B | NF4 | [context-qwen38-nf4-bisect](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo-bisect/results.jsonl) | 18.452 | 26.718 | 106,496 | 45.170 | 46.783 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16-bisect](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity-bisect/results.jsonl) | 17.536 | 29.125 | 180,224 | 46.661 | 46.814 | ok |
| Qwen3.5-9B | BF16 | [context-qwen35-bf16-bisect](../../vlm-qlora-lab/outputs/qwen35-9b-context-capacity-bisect/results.jsonl) | 17.536 | 28.996 | 188,416 | 46.532 | 46.717 | oom |

Model memory is the allocated memory before inference. Context memory is peak allocated memory minus model memory, including the KV cache and temporary prompt-processing allocations. OOM memory is measured at failure.

Qwen3.5-9B's long-context Unsloth load enabled embedding offload automatically; the setup record reports the actual device. Gemma 4 used SDPA.
<!-- END_PRE_SFT_AUTOMATIC_UPDATE -->

### E3 · Gemma SFT Memory–Context Points

All points use Unsloth QLoRA, batch/gradient accumulation 1, two 512 × 512 images, and one full forward/backward/optimizer step. Host RAM is system-wide used memory sampled once per second. Qwen3.8-27B remains partial: 32K passed on a fresh retry, but host RAM OOM stopped the initial 32K scan and the later 65K point.

**Table 5. Gemma SFT memory–context points.**

| Context tokens | Peak allocated GiB | Peak reserved GiB | Peak host RAM GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1,024 | 8.281 | 8.770 | 11.475 | Pass |
| 2,048 | 8.513 | 8.709 | 12.669 | Pass |
| 4,096 | 9.186 | 9.605 | 14.158 | Pass |
| 8,192 | 10.638 | 11.170 | 17.100 | Pass |
| 16,384 | 13.939 | 14.748 | 23.045 | Pass |
| 32,768 | 22.046 | 23.168 | 34.395 | Pass |
| 65,536 | 44.104 | 46.383 | 52.638 | Pass |

[Raw SFT results](../../vlm-qlora-lab/outputs/gemma4-12b-qlora-context-capacity/results.jsonl) · [One-second resource samples](../../vlm-qlora-lab/outputs/gemma4-12b-qlora-context-capacity/resources.jsonl)

### E4 · GRPO and PPO Memory–Context Points

RL peaks below are the maxima across rollout, old/reference/value, and update phases. A full pass requires actual rollout and update. `Update-only pass` uses a synthetic completion after rollout OOM and is not an end-to-end pass. Host RAM is sampled system-wide usage; process RSS, Swap, and CPU peaks remain in the raw logs.

#### Gemma 4 12B GRPO · 2 serial completions, shared-base reference

**Table 6. Gemma GRPO memory–context points.**

| Context tokens | Peak allocated GiB | Peak reserved GiB | Peak host RAM GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1,024 | 8.501 | 8.736 | 9.532 | Full pass |
| 32,768 | 29.671 | 31.734 | 21.245 | Full pass |
| 49,152 | 44.783 | 46.631 | 33.690 | Full pass |
| 50,176 | 45.842 | 46.795 | 33.351 | Full pass |
| 51,200 | 46.429 | 46.795 | 33.356 | Update OOM |
| 53,248 | 46.078 | 46.795 | 33.199 | Update OOM |
| 57,344 | 46.667 | 46.717 | 33.177 | Rollout and update OOM |
| 65,536 | 46.086 | 46.850 | 33.471 | Rollout OOM; update-only pass |

[GRPO bisection points](../../vlm-qlora-lab/outputs/gemma4-12b-grpo-bisect/bisection.jsonl) · [GRPO summary](../../vlm-qlora-lab/outputs/gemma4-12b-grpo-bisect/summary.json) · [65K phase results](../../vlm-qlora-lab/outputs/gemma4-12b-grpo-65k/results.jsonl)

#### Gemma 4 12B PPO · 1 completion, independent NF4 QLoRA critic

**Table 7. Gemma PPO memory–context points.**

| Context tokens | Peak allocated GiB | Peak reserved GiB | Peak host RAM GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1,024 | 15.930 | 16.152 | 9.881 | Full pass |
| 32,768 | 40.754 | 42.234 | 21.445 | Full pass |
| 36,864 | 44.781 | 46.623 | 33.609 | Full pass |
| 37,888 | 45.889 | 46.805 | 33.622 | Full pass |
| 38,912 | 46.436 | 46.779 | 33.603 | Update OOM |
| 40,960 | 45.394 | 46.383 | 33.609 | Update OOM |
| 49,152 | 46.646 | 46.842 | 33.635 | Update OOM |
| 65,536 | 46.540 | 46.840 | 32.820 | Rollout and update OOM |

[PPO bisection points](../../vlm-qlora-lab/outputs/gemma4-12b-ppo-bisect/bisection.jsonl) · [PPO summary](../../vlm-qlora-lab/outputs/gemma4-12b-ppo-bisect/summary.json) · [65K phase results](../../vlm-qlora-lab/outputs/gemma4-12b-ppo-65k/results.jsonl)

#### Qwen3.8-27B GRPO · 2 serial completions, shared-base reference

**Table 8. Qwen3.8-27B GRPO memory–context points.**

| Context tokens | Peak allocated GiB | Peak reserved GiB | Peak host RAM GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1,024 | 19.821 | 20.312 | 13.261 | Full pass |
| 32,768 | 31.084 | 32.699 | 43.754 | Full pass |
| 49,152 | 36.922 | 38.029 | 43.489 | Full pass |
| 51,200 | 40.612 | 42.504 | 43.523 | Full pass |
| 52,224 | 41.035 | 42.602 | 43.254 | Full pass |
| 52,736 | 32.206* | 32.934* | 52.929 | Update host RAM OOM |
| 53,248 | 32.333* | 33.070* | 53.595 | Update host RAM OOM |
| 57,344 | 33.354* | 34.379* | 53.602 | Update host RAM OOM |
| 65,536 | 35.396* | 36.725* | 53.704 | Update host RAM OOM |

[Qwen GRPO recorded bisection points](../../vlm-qlora-lab/outputs/qwen38-27b-grpo-bisect/bisection.jsonl) · [52,224 full-pass result](../../vlm-qlora-lab/outputs/qwen38-27b-grpo-bisect/52224/results.jsonl) · [52,736 pre-OOM samples](../../vlm-qlora-lab/outputs/qwen38-27b-grpo-bisect/52736/resources.jsonl)

#### Qwen3.8-27B PPO · 1 completion, independent NF4 QLoRA critic

**Table 9. Qwen3.8-27B PPO memory–context points.**

| Context tokens | Peak allocated GiB | Peak reserved GiB | Peak host RAM GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1,024 | 38.988 | 39.488 | 15.541 | Full pass |
| 16,384 | 44.655 | 45.643 | 30.363 | Full pass |
| 20,480 | 43.502* | 43.715* | 30.308 | System reboot interrupted update |
| 24,576 | 46.627 | 46.816 | 30.231 | Update OOM |
| 32,768 | 46.674 | 46.742 | 14.935 | Update OOM |
| 65,536 | 46.755 | 46.783 | 13.396 | Rollout and old/reference OOM |

[Qwen PPO 16K full-pass result](../../vlm-qlora-lab/outputs/qwen38-27b-ppo-bisect/16384/results.jsonl) · [24K OOM result](../../vlm-qlora-lab/outputs/qwen38-27b-ppo-bisect/24576/results.jsonl) · [65K phase results](../../vlm-qlora-lab/outputs/qwen38-27b-ppo-65k/results.jsonl)

**Table 10. GRPO and PPO full-pass boundaries.**

| Model | Algorithm | Largest full pass | First observed failure | Lower passing point for margin | Boundary status |
| --- | --- | ---: | ---: | ---: | --- |
| Gemma 4 12B | GRPO | 50,176 | 51,200 CUDA OOM | 49,152 | Complete; 1K bracket |
| Gemma 4 12B | PPO | 37,888 | 38,912 CUDA OOM | 36,864 | Complete; 1K bracket |
| Qwen3.8-27B | GRPO | 52,224 | 52,736 host RAM OOM | 51,200 | Complete; 512-token bracket |
| Qwen3.8-27B | PPO | 16,384 | 24,576 CUDA OOM | 1,024 | Incomplete; 20,480 interrupted |

For host-OOM or interrupted rows, starred GPU values are maxima observed before termination, not completed update peaks. Gemma's CUDA-OOM boundaries satisfy the ≤1 GiB allocated-memory gap criterion. Qwen GRPO is a 512-token host-RAM boundary, so pre-OOM CUDA values cannot establish the CUDA-gap criterion. Qwen PPO remains incomplete: 20,480 is unknown rather than failed, and its bisection was paused after the system reboot. These brackets apply only to 2-token completions and microbatch 1; no RL quality or task-performance claim is made.

### Model Screening and Final Selection

- **Minimum required context (tokens):** 32,768 for the current E1 configuration.

See [task evaluation](#e1--libero-task-evaluation) and [inference context capacity](#e2--inference-context-capacity) for the measurements used for screening.

- **Provisional SFT candidate:** `pyrua-envonly-qwen38-27b-8192`. The PyRUA task results are exploratory. The server could execute a code fence from reasoning text when no structured tool call was parsed, so they should not be used as a controlled harness comparison.
- **Selected RL scheme:** Qwen3.8-27B NF4 with GRPO and a **50,000-token total context cap including prompt and completion**. Use two serial completions, microbatch 1, one accumulated update over the group, serial rollout/reference/update, shared-base reference, and the E3 QLoRA settings. PPO is excluded at 50K because its tested Qwen full-pass context is only 16,384.
- **50K resource plan:** interpolation between the full-pass 49,152 and 51,200 measurements gives about **38–41 GiB allocated GPU**, **40–43 GiB reserved**, **43.5 GiB system RAM**, and **about 38 GiB process RSS**. One update (two backward passes plus one optimizer step) is approximately **180 seconds / 3 minutes**. A complete two-token probe round is about **320 seconds excluding model loading**.
- **50K stability result:** the [real PyRUA run](../../vlm-qlora-lab/outputs/pyrua-grpo-qwen38-50k-stability/results.jsonl) completed **12/12 updates** with up to 512 completion tokens and no OOM or system restart. Warmed-up update time averaged about 151 seconds; peak process RSS was 44.427 GiB and minimum available RAM was 9.879 GiB. Completion budgets above 512 tokens remain untested.
