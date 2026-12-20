# Status
## Progress
### Know-how for RL and SFT
+ SFT primarily provides interface alignment and basic 3D perception capabilities
+ Before SFT, first verify whether the model has basic perception and tool-use capabilities
  + Whether the policy is random
  + Perplexity
+ For models already aligned for tool calling, SFT may not be very important; RL is more important (PEAR)
### The base model and framework are finalized
- Model: **Qwen3.8-27B NF4**
- Framework: **Unsloth QLoRA**
- RL algorithm: **GRPO**, with a **50,000-token total context cap including prompt and completion**
- Execution: two serial completions per group, rollout/training microbatch 1, one accumulated update over the group, serial rollout/reference/update, and shared-base reference with adapters disabled
- PPO is excluded at 50K because its tested Qwen full-pass context is only 16,384 tokens

### Resource plan for the selected 50K GRPO configuration

The estimates interpolate only between the full-pass 49,152 and 51,200 measurements. They are planning values, not an exact 50K benchmark.

| Metric | Planned value | Measurement basis |
| --- | ---: | --- |
| Peak allocated GPU memory | About 38–41 GiB | 36.922 GiB at 49,152; 40.612 GiB at 51,200 |
| Peak reserved GPU memory | About 40–43 GiB | 38.029 GiB at 49,152; 42.504 GiB at 51,200 |
| Peak system RAM | About 43.5 GiB | 43.489 GiB at 49,152; 43.523 GiB at 51,200 |
| Peak process RSS | About 38 GiB | 37.333 GiB at 49,152; 37.833 GiB at 51,200 |
| One accumulated update | About 180 seconds / 3 minutes | 176.48 seconds at 49,152; 185.28 seconds at 51,200 |
| Complete two-token probe round | About 320 seconds excluding model loading | Two serial rollouts, old/reference computation, and update |

“One update” means two serial backward passes, one per completion, followed by one optimizer step. It excludes rollout generation, old/reference computation, and model loading. A “complete probe round” includes two serial rollouts, old/reference computation, and that accumulated update. The measured round uses synthetic 2-token completions; it is not the time for a real long robot completion.

### 50K PyRUA stability result

The selected configuration completed **12/12 real PyRUA GRPO updates** on `libero_object` task 7 with up to **512 completion tokens**. All 12 updates executed a tool in the persistent environment. No CUDA OOM, host RAM OOM, process kill, or system restart occurred. [Raw results](../../vlm-qlora-lab/outputs/pyrua-grpo-qwen38-50k-stability/results.jsonl)

- Total sequence lengths were 49,504–50,000 tokens; rounds 4 and 7 reached exactly 50,000.
- Warmed-up rounds had 37.290–37.684 GiB allocated GPU peaks. The cold first round reached 40.069 GiB.
- Peak system RAM was 52.015 GiB and peak process RSS was 44.427 GiB; minimum available RAM stayed above 9.879 GiB.
- RSS moved to a new plateau in round 3, then stayed within 43.956–44.427 GiB, with no continuing accumulation through round 12.
- Update time averaged 152.87 seconds overall and about 150.56 seconds after the first warmup round.
- A complete real-generation round averaged about 311 seconds excluding model loading; all 12 rounds plus startup took about 63 minutes.
- This establishes pipeline stability only, not learned-policy quality or task success.

## Blockers and Open Questions
### Validate the selected recipe with real completions
+ The 50K configuration is validated through 12 updates with up to 512 completion tokens; longer completion budgets remain untested
+ Longer generations add rollout time and are not covered by the two-token timing estimates
+ The 50K cap includes completion tokens; prompt history must be shortened to reserve generation space
+ These resource results do not establish RL quality or task performance

## Plan
### Pre-SFT validation
+ Evaluate model capabilities and the necessity of SFT
+ Environment and task
  + LIBERO
+ Review the dataset and the libero tasks

### Long term
+ Develop an Agentic Robotics RL setup that runs on a single 24 GB/40 GB GPU
