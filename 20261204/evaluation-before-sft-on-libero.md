# Evaluation Before SFT on Libero

## Background
+ We're researching the post-training on agentic robotics.
+ Our goal is to Leveraging the visual perception, spacial reasoning, and task planning capabilities of the pretrained VLMs, invoking tools and atomic skills to interact with the environment under the instructions.
+ Post-training typically involves SFT followed by RL. But for models with strong baseline capabilities, SFT is not always necessary.
+ We design this experiment to assess whether the baseline models have the abilities we need.

## Central Questions
+ Do the models have language-conditioned manipulation abilities, with the provided toools.
+ How far can it get in completing a task of libero? Which task milestones does it reach when it falls short.
+ Why does it fails? Which capability was it lacking?
  + Visual / 3D Grounding:
    + Connecting words in an instruction to what the robot sees.
    + Recognize the 3D relative pose between objects
  + Tool interface use: Can it produce executable calls and interpret the feedback returned by RPENT/PyRUA?
  + Goal Interpretation: Does the model infer the desired end state correctly?
  + Task planning: Is the model able to break the tools into sub-process correctly?
  + Progress Monitoring:
    + Can it correctly call the latest observation?
    + Can it understand the progress by the latest observation.
  + Failure Diagnosis and Recovery:
    + Can it recognize the failure?
    + Can it understand where the rollout first?
    + Can it recover from the failure?

The criteria above determines the post-training method we'll adopt.

## Experiment Setup
### Models and Inference Settings
#### Qwen3.8-27B

- Checkpoint
  - Use the local copy at `agentic-robotics/vlm-qlora-lab/models/qwen38-27b` of Unsloth’s official `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` release, revision `8aa5f05d26b7205477066e1449e0af13f762a299`.
- Thinking: xhigh (refer to `PEAR` of `MIT-Hans-Lab`).
- sampling: Use Qwen’s instruct preset for the primary direct-action baseline. Keep this preset for the matched post-SFT evaluation. [Qwen3.8 inference settings](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices)
  - `enable_thinking=True`
  - `do_sample=True`
  - `temperature=0.7`
  - `top_p=0.80`
  - `top_k=20`
  - `min_p=0.0`
  - `presence_penalty=1.5`
  - `repetition_penalty=1.0`
- Runtime:
  -  Use Unsloth in evaluation mode with the checkpoint’s processor and chat template.
  -  Record the actual Unsloth, Transformers, and bitsandbytes versions, camera views, and image resize settings.
  -  Verify that the inference backend applies the sampling settings and that the harness can execute a generated action, return its result, and receive the model’s next action.
- Generation budget.
- Start the pilot with a 4,096-token generation cap per model turn and a 32,768-token total context limit. Check for truncation on longer pilot episodes and fix both limits before the scored run. Log truncation separately from invalid tool calls and robot execution failures.

### Harness Settings

### Environment
Give every model the same tasks, same initial states and the same instructions.

#### Libero Tasks and Seeds:

#### Robodojo Tasks and Seeds:

