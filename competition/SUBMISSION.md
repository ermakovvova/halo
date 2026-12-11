# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none, a benchmark of our own (`scripts/benchmarks/qwen3_5_sft/sweep.py`)
- Best-use tracks: modal
- Team lead: @ermakovvova
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

On Hopper, fla refuses its Triton kernel for the gated chunk backward (`chunk_bwd_kernel_dqkwg`) under Triton 3.4.0 to 3.7.0 after a report of corrupted gradients on an H20 ([fla #640](https://github.com/fla-org/flash-linear-attention/issues/640)). Halo's image ships Triton 3.6.0, so every GatedDeltaNet backward of Qwen3.5 on an H100 ran Halo's slower torch copy of that kernel. `halo/kernels/gated_delta_backward.py` now registers a second fla backend that runs fla's own kernel past the refusal, but only on what Halo verified: an H100, Triton 3.6.0 and fla-core 0.6.0, head width 128, Qwen3.5's and Ring's head counts, bf16 inputs, deterministic algorithms off. Unpacked batches run as one packed row with a document per row. Every other call keeps the torch copy. On the H100 the kernel sits as close to the fp32 recurrence as the torch copy does, at every autotune config, and fla's own tests pass with it, #640's case included. The analysis in #640 puts the miscompile in the 64-wide key tile, and fla tiles a 128-wide head at 128 on Hopper.

The second change is in `halo/optimizers/adamw_bf16.py`. Halo's fused AdamWBF16 kernel can step up to 256 tensors in one launch, but Halo enabled that only on B200 and B300. On an H100 it launched once per tensor, thousands of launches a step, and at short lengths and small batches the host bounds the step. Adding sm_90 to the gate changes no kernel code. On 2x H100 the many-tensor launch matches one tensor per launch bit for bit.

## Result

Tokens per second on one H100 SXM, Qwen3.5-4B LoRA SFT on packed UltraChat rows, seed 42, 3 launches a side after a warm-up, base and head interleaved in one job. Geometric mean over the 11 measured points: 7977 without the changes, 10840 with them.

| Point | Base | Head |
|---|---|---|
| seq 1k, batch 1 | 2810 | 3379 |
| seq 1k, batch max (32) | 10360 | 14048 |
| seq 2k, batch 1 | 5134 | 6611 |
| seq 2k, batch max (16) | 10443 | 14208 |
| seq 4k, batch 1 | 5613 | 8157 |
| seq 4k, batch max (8) | 10173 | 14076 |
| seq 8k, batch 1 | 8715 | 12870 |
| seq 8k, batch max (4) | 10120 | 14121 |
| seq 16k, batch 1 | 9961 | 13446 |
| seq 16k, batch max (2) | 10247 | 13763 |
| seq 32k, batch 1 and batch max (1) | 10368 | 14100 |

Both sides trained the same tokens at every point, and each head step's loss stayed within 0.006 of the base's mean, the base's own spread between launches being up to 0.006. Over 1,000 steps at 4k tokens and batch 1, the head's loss sat 0.00082 from a base run per step on average, against 0.00076 between two base runs. That run came before the AdamWBF16 change, whose step is bit-identical.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml --model_name_or_path=Qwen/Qwen3.5-4B --model_revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --max_length=4096 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=30 --lr_scheduler_type=constant --warmup_steps=0 --eval_strategy=no --save_strategy=no --train_sampling_strategy=sequential --seed=42 --data_seed=42 --gradient_checkpointing=true --dataloader_num_workers=2 --enable_efficiency_metrics=true --report_to=none --output_dir=/tmp/qwen3.5-sft-step
```

One H100, measured on H100 SXM, 5 minutes from an empty cache in the `halo:hopper-1.3.0` image. It is the point at 4k tokens and batch 1; the other points change `--max_length` and `--per_device_train_batch_size`. The whole sweep is `python scripts/benchmarks/qwen3_5_sft/sweep.py run --base d18283633f241412d888c2d9a3c3858698be38bd --root <scratch>`.

## What it builds on

[flash-linear-attention](https://github.com/fla-org/flash-linear-attention): its kernel `chunk_bwd_kernel_dqkwg` runs unchanged. AdamWBF16's many-tensor launch is Halo's own kernel, which this change turns on for H100. Prior work we did not copy: unsloth-zoo PR #1010 keeps the same fast path on Hopper, and the root cause comes from fla #640.

## Limits

Only H100, Triton 3.6.0 and fla-core 0.6.0, head width 128 and the verified head counts; H200 and H20 were not run and keep the torch copy, as do `full_determinism` runs. No gain on Blackwell, where fla already runs this kernel. The kernel is not bit-identical to the torch copy. The optimizer launch gains most where the host bounds the step, at short lengths and batch 1. It turns on for H200 too, the same sm_90, which was not run. Measured on one GPU with Qwen3.5-4B only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ermakovvova, 2026-12-05
