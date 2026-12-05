## Status
### Choosing a Topic
Robotic Use Agentic Post-training on VLMs

### Gathering Baseline
- model (better to be supported by unsloth):
  - Qwen3.5-9B (BF16 Lora, short RL Rollout)
    - 4-bit QLora
  - Gemma4-12B unified
    - 4-bit QLora
  - qwen3.8-27b
    - maybe not the best choice
    - SFT is OK, and we already have some advances on libero
    - but RL might not be feasible under 48G constraint
- framework:
  - unsloth, QLoRA, 4bit
  - Gradient Checkpoint
  - RL:
    - Weight Sharing
    - Sequential Rollout
- Recipe
  - SFT(maybe we don't need it, we'll explain it later) + RL
    - There's no existing open-source recipe
    - We can refer to the nvidia nemotron-3
    - We need to build our pipeline and framework
  - Add GPT distillation to some phases?
- Agentic Framework:
  - PEAR (multi-turn tool use, similar to RPENT)
  - PyRUA (Code as Policy, based on RPENT)
- environment:
  - Cold Start Finetuning: LIBERO, LIBERO-Plus, LIBERO-Pro
  - Reinforcement Learning: Robodojo (Already have experiences on LIBERO, so RL can work, according to PEAR)

## Plan for November 27

**Explore within-episode memory.** Inspect how PEAR builds context from earlier turns, what its cache reuses, and where the history grows fastest. Use a baseline rollout or an existing trace to track text and image tokens by turn. Where measurements are available, record prefill latency, peak VRAM, and why the episode ended. Consider a bounded history that preserves the task, current views, and recent action outcomes, with selected older frames when needed. Keep the full trace for replay. [PEAR paper](https://arxiv.org/html/2611.18562#A5)

## Longer-term plan

1. **Reproduce the key PEAR comparison on one 48 GB RTX 4090.** Run base Qwen3.8-27B and the released Qwen3.8-27B-PEAR checkpoint in PEAR’s original agent loop on a small LIBERO subset. Use the same tasks, initial states, observations, and rollout budget. Record paired simulator success and save model outputs, executed actions, tool returns, camera frames, and timing. The reproduction uses the released checkpoints. [PEAR repository](https://github.com/mit-han-lab/pear)
2. **Find a repeatable PEAR failure.** Review failed rollouts and rerun promising cases across several initial states. Pick one failure mode where PEAR consistently struggles, then set aside additional states to test any improvement. Keep the original comparison subset as a regression check.
3. **Investigate preprocessing for overlong training observations.** Trace how PEAR converts camera inputs, robot state, and earlier turns into training sequences. Check frame selection and resizing, the token budget, and what happens when a single observation or the accumulated rollout exceeds it. If we try preprocessing changes, check that the retained views and state still give the model the information it needs for the next action.
4. **Make one small change at a time.** Compare each change against the PEAR baseline on the same evaluation states and budget. If we compare post-training methods, fix the starting model, agent framework, and training task and state split. Report simulator success, generated tokens, and episode time.

Keep the research topic and post-training method open until we review the reproduced rollouts.

## Some possible ideas

- **Longer-term exploration.** Explore whether tool calls such as `move_to(pose)`, together with their returns and camera frames, can replace some of the generated chain-of-thought text while preserving task success and reducing latency.

## Progress update — December 4, 2026

### LIBERO task 13 · QLoRA speed optimization

We used the shortest LIBERO 40 task by multimodal input tokens to check the token-derived training-time estimate against real QLoRA training. Task 13 (`put the cream cheese in the bowl`) contains 40 episodes, 4,203 timesteps, and 8,406 images from two synchronized cameras. Its 605,232 input tokens correspond to a theoretical lower bound of 9.87 minutes on one RTX 4090 at 165.5 TFLOP/s. This is an idealized 6ND estimate, not a wall-clock prediction: it assumes 100% peak FP16 utilization and excludes vision encoding, data loading, optimizer work, and other overheads.

The optimization proceeded as follows:

1. **Measured the original configuration.** Qwen3.8-27B 4bit QLoRA with gradient checkpointing ran at approximately 8.40 seconds per optimizer step, implying about 36.9 minutes per epoch. The initial long run was stopped early and did not produce a final adapter.
2. **Completed the CUDA kernel stack.** Installed and validated xformers 0.0.36 with MSLK 1.4.0, causal-conv1d 1.7.0, and flash-attn 2.8.3.post2 while keeping Torch 2.14.1+cu130 unchanged. MSLK came directly from the PyTorch index; the other sources and CUDA 13.0 build tools came from the Tsinghua mirror without using a proxy. All three extensions passed real CUDA forward/backward tests. Training logs report `FA [Xformers = 0.0.36. FA2 = True]`, with no important fallback.
3. **Disabled gradient checkpointing.** A 40-step run (15.23% of an epoch) completed without OOM, using 23.624 GiB peak VRAM. It took 240 seconds in total and reached about 5.81 seconds/step at steady state, implying roughly 25.5–26.3 minutes per epoch. This improvement combined the completed kernels and checkpointing change, so we did not attribute it to either change alone.
4. **Ran controlled comparisons for 20% of an epoch.** Every run used the same all-frame data, QLoRA recipe, completed kernels, and disabled gradient checkpointing. Each ran for 53 of 263 steps (848 samples, 20.15%). Global batch size stayed at 16 by adjusting gradient accumulation with the micro-batch size.

| Configuration | Seconds/step | Peak VRAM | Estimated epoch time | Speedup vs. new baseline |
| --- | ---: | ---: | ---: | ---: |
| Batch 1 × accumulation 16, embedding offload on | 5.955 | 23.624 GiB | 26.10 min | 1.00× |
| Batch 2 × accumulation 8, embedding offload on | 5.219 | 27.454 GiB | 22.88 min | 1.14× |
| Batch 2 × accumulation 8, embedding offload off | 4.575 | 29.822 GiB | 20.06 min | 1.30× |
| Batch 4 × accumulation 4, embedding offload off | **4.281** | **37.408 GiB** | **18.77 min** | **1.39×** |

All four controlled runs completed without OOM or important fallback. At that point, the selected configuration was **4bit QLoRA, micro-batch 4, gradient accumulation 4, global batch 16, no gradient checkpointing, and no embedding offload**. It was about 1.39× faster than the new baseline, although the projected epoch time remained above 15 minutes and above the 9.87-minute theoretical lower bound. These are 20%-progress measurements rather than completed-epoch timings.

### DataLoader worker follow-up

Starting from the batch-4 configuration above, we changed only `dataloader_num_workers` and repeated the same 53-step benchmark. The baseline used zero workers, so JPEG decoding, image processing, and collation all ran in the main training process.

| DataLoader workers | Seconds/step | Peak VRAM | Estimated epoch time | Speedup vs. workers 0 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 4.281 | 37.408 GiB | 18.77 min | 1.00× |
| 2 | 4.032 | 37.343 GiB | 17.67 min | 1.06× |
| 4 | **4.026** | **37.343 GiB** | **17.65 min** | **1.06×** |

Workers 2 improved throughput by about 6.2% without increasing peak VRAM. Workers 4 was the fastest measured configuration, but its additional gain over workers 2 was only about 0.14%, so two workers already captured nearly all of the benefit. Relative to the original new baseline, workers 4 reached about 1.48× speedup with an estimated 17.65-minute epoch. Both worker runs completed without OOM or important fallback.

Results and reproducibility artifacts are available in `ExperimentWebpage/training-benchmark.html` and `ExperimentWebpage/data/training-benchmark.json`. Logs and adapters are under `model-offline/qwen38-27b-libero40-task13-speed-benchmark/`; the benchmark-generation script is `ExperimentWebpage/build_training_benchmark.py`. No training, download, checksum, compilation, or reporting jobs remain active.
