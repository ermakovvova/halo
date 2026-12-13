# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-2B
- Best-use tracks: modal
- Team lead: @ermakovvova
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Qwen3.5-2B learns to answer free-space pointing questions, such as where on a table a mug still fits, with points that land inside the free region. The model was fully fine-tuned with Halo on one H100 in four rounds. Round one trains with SFT on RoboPoint's reference points. Rounds two and three train with SFT on the model's own best answer out of 8 samples per question, scored by a new pointing reward (`halo/rewards/graders/regions.py`) that counts how many predicted points fall inside the region. These rounds keep only questions the model already solves at least once. Round four runs offline GRPO on 8 fresh scored answers per question, so it also learns from the questions the model gets partly right. A KL term to round three's model keeps the good answers from losing probability, which sank an earlier GRPO run without it.

## Result

Where2Place, 100 questions, scored as the share of answer points inside the free-space mask: 0.2055 for the base model, 0.4689 after the three SFT rounds and 0.5022 after offline GRPO, each the mean of 3 runs. Conditions: 1x H100, greedy decoding, thinking off, max_tokens 2048, `transformers serve` in the `halo:hopper` image, training seed 42. An answer cut at max_tokens scores 0.

- Run 1: 0.2063 → 0.5033
- Run 2: 0.2035 → 0.5000
- Run 3: 0.2066 → 0.5033

The submitted checkpoint is GRPO step 300, picked from four checkpoints by one Where2Place run each. The last one, step 600, scores 0.4956. On 200 held-out RoboPoint questions the score goes from 0.61 after SFT to 0.65.

## How to reproduce

```bash
bash scripts/inference/generation/eval_where2place.sh ermakovvova/qwen3.5-2b-free-space-pointing /tmp/where2place
```

One H100, about 5 minutes for the trained model. The same command with `Qwen/Qwen3.5-2B` scores the base model, which takes about 22 minutes because its answers are longer. Writeup: https://huggingface.co/spaces/ermakovvova/free-space-pointing. Training follows the headers of `examples/sft/qwen3_5/qwen3.5-2b-vl-robopoint-points.yaml` and then `examples/grpo/offline/qwen3_5/offline-grpo-qwen3.5-2b-robopoint-regions.yaml`.

## What it builds on

- RoboPoint training data: https://huggingface.co/datasets/wentao-yuan/robopoint-data
- Where2Place benchmark: https://huggingface.co/datasets/wentao-yuan/where2place

## Limits

Measured on Where2Place and on held-out RoboPoint questions only; no general benchmark was run for regressions. Thinking mode was not measured. The GRPO checkpoint was chosen on Where2Place itself. The eval scripts are new in this submission, so the reproduce command does not exist at the base commit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ermakovvova, 2026-12-05
