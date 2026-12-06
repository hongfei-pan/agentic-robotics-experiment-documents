# Evaluation Before SFT on Libero

## Background
+ We're researching the post-training on agentic robotics.
+ Our goal is to Leveraging the visual perception, spacial reasoning, and task planning capabilities of the pretrained VLMs through direct robot control under the instructions.
+ Post-training typically involves SFT followed by RL. But for models with strong baseline capabilities, SFT is not always necessary.
+ We design this experiment to assess whether the baseline models have the abilities we need.

## Purpose
+ Select one model, harness, and inference-settings combination that fits the available GPU for later SFT and RL.

## Central Questions
+ Do the models have language-conditioned manipulation abilities?
+ How far can it get in completing a task of libero? Which task milestones does it reach when it falls short.
+ Why does it fails? Which capability was it lacking?
  + Visual / 3D Grounding:
    + Connecting words in an instruction to what the robot sees.
    + Recognize the 3D relative pose between objects
  + Goal Interpretation: Does the model infer the desired end state correctly?
  + Task planning: Is the model able to break the task into sub-process correctly?
  + Progress Monitoring:
    + Can it understand the progress by the latest observation.
  + Failure Diagnosis and Recovery:
    + Can it recognize the failure?
    + Can it understand where the rollout first?
    + Can it recover from the failure?

The criteria above determines the post-training method we'll adopt.

## Experiment Setup
### Models and Inference Settings

Use released checkpoints before our robot post-training. Load no local SFT or RL adapter. Treat each model and weight precision pair as a separate candidate. The settings below are starting presets for the pilot. Keep a model’s inference settings fixed for its matched post-SFT evaluation.

#### Qwen3.8-27B (NF4)

- Checkpoint
  - Use the local copy at `agentic-robotics/vlm-qlora-lab/models/qwen38-27b` of Unsloth’s official `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` release, revision `8aa5f05d26b7205477066e1449e0af13f762a299`.
  - The [BF16 checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/main) is approximately 51.8 GiB on disk. Its weights alone exceed the single 48 GB GPU budget for GPU-resident inference and BF16 LoRA.
- Thinking: compare `reasoning_effort="xhigh"` and `reasoning_effort="low"` with `enable_thinking=True` and `preserve_thinking=True` in both conditions.
- sampling: Use Qwen’s thinking preset for the primary direct-action baseline. Keep this preset for the matched post-SFT evaluation. [Qwen3.8 inference settings](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices)
  - `do_sample=True`
  - `temperature=1.0`
  - `top_p=0.95`
  - `top_k=20`
  - `min_p=0.0`
  - `presence_penalty=0.0`
  - `repetition_penalty=1.0`
- Runtime:
  -  Use Unsloth in evaluation mode with the checkpoint’s processor and chat template.
  -  Record the actual Unsloth, Transformers, and bitsandbytes versions, camera views, and image resize settings.
  -  Verify that the inference backend applies the sampling settings and that the controller can execute a generated action, return the observation, and receive the model’s next action.
- Generation budget.
  - 8,192-token generation cap per model turn
  - 32,768-token total context limit. 
  - Test result for reference: Context Length and GPU Memory
    - [Inference stress-test results](../../vlm-qlora-lab/outputs/qwen38-context-capacity-20261205-GlnDgo/results.jsonl)
    - local NF4 checkpoint on one 48 GB RTX 4090
    - embedding offload and the default KV cache.
    - Each request contained two 512 × 512 camera images and synthetic text history, and generated two tokens.
    - Context length includes the processed input and those two output tokens.

      | Total context tokens | Peak allocated (GiB) | Peak reserved (GiB) | Result |
      | ---: | ---: | ---: | --- |
      | 32,768 | 26.79 | 27.41 | Passed |
      | 81,920 | 39.05 | 39.87 | Passed |
      | 98,304 | 43.13 | 44.42 | Passed |
      | 114,688 | — | — | OOM |
      | 131,072 | — | — | OOM |

    - The loaded checkpoint occupied **18.45 GiB** before inference. 
    - The BF16 KV cache adds **64 KiB per token** across the full-attention layers. 
    - Peak allocated memory grew by about **0.255 GiB per additional 1,024 tokens** between the successful long-context runs, including temporary memory used to process the prompt.

    > The earlier [QLoRA speed benchmark](../../../ExperimentWebpage/training-benchmark.html) used single-step samples averaging about 245 tokens, with a 1,024-token cap. In a separate [length test](../../vlm-qlora-lab/outputs/qwen38-memory-kernel-check-20261205-3OnRp1/phases.log) on one 48 GB RTX 4090 with gradient checkpointing off, 1,536 tokens fit and 2,048 ran out of memory. Long-context QLoRA is deferred until more GPU capacity is available.

#### Qwen3.5-9B

- Checkpoint
  - Use the local BF16 copy of [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) at `agentic-robotics/vlm-qlora-lab/models/qwen35-9b`.
- Thinking
  - Set `enable_thinking=True` and compare per-turn thinking caps of 1,024 and 4,096 tokens, leaving room for the final action in both conditions. Keep final actions in the history and let the native template omit previous thinking.
- Sampling
  - Use the [model card’s general thinking preset](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices).
  - `do_sample=True`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`
- Runtime
  - Use Unsloth in evaluation mode with `load_in_4bit=False` and the checkpoint’s processor and chat template. Verify that the generation path applies the presence penalty.
- Generation budget
  - Use the same pilot limits as Qwen3.8-27B.

#### Gemma 4 12B Unified (BF16 and NF4)

- Checkpoint
  - Use Google’s instruction-tuned [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it), revision `43c9d014b231474fa7212dbb48a762566c2b255d`, from the workstation Hugging Face cache for both candidates. Single-GPU loading and multi-image generation have been verified for BF16.
- Thinking
  - Set `enable_thinking=True` in the chat template and compare per-turn thinking caps of 1,024 and 4,096 tokens, leaving room for the final action in both conditions. Keep final actions in the history and omit previous thinking for direct control.
- Sampling
  - Use the [model card’s standard preset](https://huggingface.co/google/gemma-4-12B-it#best-practices).
  - `do_sample=True`, `temperature=1.0`, `top_p=0.95`, `top_k=64`
- Runtime
  - BF16 reference: use Transformers `AutoModelForMultimodalLM` and `AutoProcessor` in evaluation mode.
  - NF4 candidate: use Unsloth `FastVisionModel` with bitsandbytes and `load_in_4bit=True`. For the matched comparison, run BF16 through the same Unsloth path with `load_in_4bit=False`. Keep the processor, chat template, and inference settings fixed, and put images before the observation text in both arms. Verify single-GPU loading and two-image generation before scoring.
- Generation budget
  - Use the same pilot limits as Qwen3.8-27B.

### Harness Settings
- **PyRUA-Lean code-cell loop.** Use the existing [LIBERO env-only runner](../../vlm-qlora-lab/run_pyrua_libero.py). The model writes Python cells that call observation and control tools and uses the returned feedback to choose its next action.
- For matched comparisons, hold the model, inference budget, task, and actual LIBERO initial state fixed. PEAR direct-action is excluded from active experiments and result tables.

### Environment, Tasks and Seeds
For each evaluated model, harness, and thinking configuration, use the three LIBERO tasks and three fixed initial states per task, for nine episodes. Use the same tasks, initial states, and overall generation budgets for matched comparisons.

#### Libero (evaluate in this experiment)
- Initial states: `trial_id=0,1,2`; simulator seed: `7` (PEAR's LIBERO setting).
- `libero_object`, `task_id=7`: `pick_up_the_milk_and_place_it_in_the_basket`
  - Object recognition, language grounding, and basic grasping.
- `libero_spatial`, `task_id=0`: `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`
  - Spatial relations, target disambiguation, and precise placement.
- `libero_goal`, `task_id=3`: `open_the_top_drawer_and_put_the_bowl_inside`
  - Multi-stage planning and progress monitoring.

#### Libero Pro (later)
- Initial states: `trial_id=0,1,2`; simulator seed: `7` (same as LIBERO).
Use the LIBERO-Spatial bowl-between-plate-and-ramekin task above as the anchor:
- `perturbation=lan`: goal interpretation after instruction paraphrasing.
- `perturbation=swap`: visual and spatial re-grounding after swapping initial object positions.

#### Robodojo (later)
- Initial states: `layout_set=0`, `layout_id=0,1,2`, `random_seed=0`.
- `stack_blocks_by_language`
  - Language grounding, sequential planning, stacking, and retrying after failure.
- `plug_in_charger`
  - Precise alignment, contact-rich operation, and adjustment after obstruction.

#### RoboCasa Target-50 (later)
- Seeds: `0,1,2`.
- `PickPlaceCounterToCabinet`
  - Basic grasping, target-container recognition, and placement.
- `PrepareVegetableRoasting`
  - Multi-object, multi-stage planning and progress monitoring. This proposed task is outside the current [Target-50 manifest](https://github.com/RLinf/RPent/blob/main/robots/robocasa/eval/target50.json).

Before freezing the list, verify that the selected LIBERO-Pro perturbations are officially valid.

## Criteria

1. **Task success and progress (model + harness + inference settings).**
  - Compare configurations on the same nine LIBERO episodes and report official successes out of nine.
  - When success is zero, manually review every episode video and its step-by-step record.
  - Record the furthest verified milestone and the step where it occurred, using the same milestones for a given task across configurations.
2. **Inference memory and context capacity (model).**
  - Use measurements on the current GPU and the same inference environment across models.
  - For each model, record the checkpoint, quantization, and inference backend, then report peak allocated and reserved GPU memory against total context length, the largest passing context, and the first observed OOM point.
  - Use this capacity measurement solely to exclude models that cannot run on this machine.
3. **Valid closed-loop task steps (model + harness).**
  - Count one step each time the agent receives an observation and uses it to produce a valid control action that the environment executes.
  - Count the perception–control cycle once, regardless of how many native simulator steps the controller uses.
  - Observation-only turns and rejected actions add zero. Report the count per episode and prefer more valid steps when task progress and episode budgets are comparable.

Screen models by inference memory and context capacity first. Compare task success, verified progress, and valid closed-loop task steps across configurations that use eligible models, then select one configuration for SFT and RL.

## 细节补充
> 当前结果记录仅包含 PyRUA-Lean；thinking-off 对照只运行 NF4 模型，BF16 thinking-off 组取消。
+ Token 与上下文预算：27B 的单轮生成上限和总上下文上限已由容量实验确定；其他模型需进行同样的实验，并实测多轮图像输入对上下文的影响。
+ context 超限策略：预算不足时结束 episode，不删除旧对话。
+ 采样随机性：每个环境、每个任务、每个初始状态只运行一次。
+ 评分指标与里程碑：
  + 成功率
  + milestone 的评估方法，还没确定，需要看别的论文
+ 任务选择
  + **暂时先跑libero的三个任务，其它的任务暂缓**
+ 思考深度
  + 目前不确定更高的思考强度是否有用。因为更高的思考强度意味着更大的上下文开销。
  + 所以我们对于每个模型，都要测试它 关闭/开启 思考，以及 最高强度思考/最低强度思考 的性能
  + 如果思考强度降低，但是有效的交互轮次变多，那可能也是有意义的，尤其是经过SFT以后

## 8,192-token PyRUA-Lean Comparison

Recorded while the remaining queue is running. Counts below are completed episodes so far, not a final comparison.

### PyRUA-Lean `env-only` · 8,192 tokens per turn

| Model | Quantization | Completed episodes | Environment successes |
| --- | --- | ---: | ---: |
| Qwen3.5-9B | BF16 | 9 | 0 |
| Gemma 4 12B | BF16 | 9 | 1 (`Object 7`, trial 0) |
| Qwen3.8-27B | NF4 | 9 | 2 (`Object 7` and `Spatial 0`, trial 0) |

These early PyRUA successes confirm nonzero pick-and-place capability without robot SFT. See the [checklist](evaluation-before-sft-on-libero-checklist.md) for active run IDs, model precision, and E2 measurements. The final automatic update will replace partial counts in the checklist and `TASK_CHECKPOINT.md` when the queue finishes.
