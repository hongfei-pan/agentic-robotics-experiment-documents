# Status
## Progress
### Know-how for RL and SFT
+ SFT primarily provides interface alignment and basic 3D perception capabilities
+ Before SFT, first verify whether the model has basic perception and tool-use capabilities
  + Whether the policy is random
  + Perplexity
+ For models already aligned for tool calling, SFT may not be very important; RL is more important (PEAR)
### The base model and framework can be finalized
- model (preferably supported by Unsloth):
  - Qwen3.5-9B (BF16 LoRA, short RL rollout)
    - 4-bit
  - Gemma4-12B unified
    - 4-bit
  - Qwen3.8-27B
    - 4-bit
- Unsloth framework

## Blockers and Open Questions
### The recipe remains undecided
#### No RL baseline has been selected yet
+ GRPO for agentic multimodal tasks requires far more than 48 GB of GPU memory
+ No baseline fits within 48 GB while supporting SFT, RL, a 27B model, and a mature recipe
- PPO
  - With small batches, long-horizon tasks, and expensive rollouts, PPO may outperform GRPO (To Critic or Not to Critic, 2026.11.24)
  - Performance may be unstable (VISTA-Gym, CVPR 2026)
+ Possible solutions
  + Evaluate whether we need to develop our own RL recipe
  + Adapt an RL recipe from simple tasks such as VQA
  + Increase the GPU memory budget to 2 × 80 GB to validate the baseline, but this cannot be done until after December 18

## Plan
### Pre-SFT validation
+ Evaluate model capabilities and the necessity of SFT
+ Environment and task
  + LIBERO
+ Review the dataset and the libero tasks

### Long term
+ Develop an Agentic Robotics RL setup that runs on a single 24 GB/40 GB GPU
