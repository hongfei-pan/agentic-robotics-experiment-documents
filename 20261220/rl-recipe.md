# Design an RL Recipe

## Background
+ We've already specified our base-model and training framework and tasks
  + Model: Qwen3.8-27B-Unsloth-NF4
  + Training framework: unsloth + Transformer

+ Problem
  + We can't find a feasible agentic-robotic RL recipe with the constraint of `48GB GPU memory + 64GB DRAM`
  + What approach should we use? Off policy SFT, or on policy Distillation / RL?
    + on policy distillation
    + on policy RL
    + off policy SFT
  + We need to find an approach to improve the rollout efficiency of on-policy RL

## Experimental Design

This experiment has 3 stages. with agentic robotics harness.
- S1-1: Prompt-only inference: to test the ability of the base model
- S1-2: Demonstration-conditioned inference
- S2-1: Off-policy SFT:
  - If S1 demonstrates a good performance, we can skip this stage
  - Otherwise, we apply an off-policy SFT to improve the ability of the model
- S2-2 On-policy Distillation (DAgger):
  - This is the comparison experiment with S2-1, by Dagger distillation from the demonstration
  - If the base policy can perform well, we can skip this stage too.
- S3-1: Vanilla GRPO
- S3-2: Demonstration-conditioned GRPO
  - add one or two success demonstration to the context
  - without additional task-specific prompts by language

And all experiments are based on the following tasks
+ `libero_object`, `task_id=7`: Pick up the milk and place it in the basket.
+ `libero_spatial`, `task_id=0`: Pick up the black bowl between the plate and the ramekin and place it on the plate.
+ `libero_goal`, `task_id=3`: Open the top drawer and put the bowl inside.
+ Use initial states `trial_id=0,1,2` for each task and simulator seed `7`, for nine episodes per evaluation configuration.

### S1. prompt-only inference v.s. demonstration conditioned inference

### S2. Off-policy SFT vs. DAgger

### S3. Vanilla GRPO v.s. Demo-conditioned GRPO
