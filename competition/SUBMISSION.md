# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-2B
- Best-use tracks: modal
- Team lead: @ermakovvova
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Qwen3.5-2B learns to answer free-space pointing questions, such as where on a table a mug still fits, with points that land inside the free region. The model was fully fine-tuned with Halo's SFT trainer on one H100 in three rounds. Round one trains on RoboPoint's reference points. Rounds two and three train on the model's own best answer out of 8 samples per question, scored by a new pointing reward (`halo/rewards/graders/regions.py`) that counts how many predicted points fall inside the region. Offline GRPO on the same scored groups lowered the score, so it is not part of the recipe.

## Result

Where2Place, 100 questions, scored as the share of answer points inside the free-space mask: 0.2055 for the base model and 0.4689 after training, each the mean of 3 runs. Conditions: 1x H100, greedy decoding, thinking off, max_tokens 2048, `transformers serve` in the `halo:hopper` image, training seed 42. An answer cut at max_tokens scores 0.

- Run 1: 0.2063 → 0.4667
- Run 2: 0.2035 → 0.4700
- Run 3: 0.2066 → 0.4700

## How to reproduce

```bash
bash scripts/inference/generation/eval_where2place.sh ermakovvova/qwen3.5-2b-free-space-pointing /tmp/where2place
```

One H100, about 5 minutes for the trained model. The same command with `Qwen/Qwen3.5-2B` scores the base model, which takes about 22 minutes because its answers are longer. Writeup: https://huggingface.co/spaces/ermakovvova/free-space-pointing. Training follows the header of `examples/sft/qwen3_5/qwen3.5-2b-vl-robopoint-points.yaml`.

## What it builds on

- RoboPoint training data: https://huggingface.co/datasets/wentao-yuan/robopoint-data
- Where2Place benchmark: https://huggingface.co/datasets/wentao-yuan/where2place

## Limits

Measured on Where2Place and on held-out RoboPoint questions only; no general benchmark was run for regressions. Thinking mode was not measured. The eval scripts are new in this submission, so the reproduce command does not exist at the base commit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ermakovvova, 2026-12-05
