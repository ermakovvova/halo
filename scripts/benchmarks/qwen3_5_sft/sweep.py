"""Qwen3.5-4B LoRA SFT step time on one GPU: a base commit and this checkout's HEAD, interleaved, at every SFT sweep
point (1k to 32k tokens, batch 1 and the largest batch the base fits). Each launch is the one command `launch_command`
builds from a recipe both commits hold, so the same line runs on either. Run inside the Halo image from the checkout:
``python scripts/benchmarks/qwen3_5_sft/sweep.py run --base <commit> --root <scratch>`` then ``... report <out>...``.
Stdlib only: every launch runs in its own process, each commit's tree on its own ``PYTHONPATH``."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"
MODEL = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
SIDES = ("base", "head")
# Packed rows of a batch merge into one row, so a batch is bounded by its token count.
MAX_BATCH_TOKENS = 65536
STEPS = 30
# Steps left out of the rate: the first ones compile and autotune kernels and grow the allocator.
SKIPPED_STEPS = 10
PROBE_STEPS = 3
OUT_OF_MEMORY = ("OutOfMemoryError", "CUDA out of memory")


def launch_command(seq: int, batch: int, output_dir: str, steps: int = STEPS) -> list[str]:
    """The SFT launch at one point: the recipe with the model, length, batch and a fixed short schedule set on the
    command line, every key one the base commit declares too."""
    return [
        "python", "scripts/training/sft.py", RECIPE,
        f"--model_name_or_path={MODEL}", f"--model_revision={MODEL_REVISION}",
        f"--max_length={seq}", f"--per_device_train_batch_size={batch}", "--gradient_accumulation_steps=1",
        f"--max_steps={steps}", "--lr_scheduler_type=constant", "--warmup_steps=0",
        "--eval_strategy=no", "--save_strategy=no", "--train_sampling_strategy=sequential",
        "--seed=42", "--data_seed=42", "--gradient_checkpointing=true", "--dataloader_num_workers=2",
        "--enable_efficiency_metrics=true", "--report_to=none", f"--output_dir={output_dir}",
    ]  # fmt: skip


def export_tree(commit: str, root: Path) -> Path:
    """``commit``'s files under ``root/trees/<sha>``, exported once with ``git archive``."""
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=REPO_ROOT, check=True, capture_output=True,
        text=True,
    ).stdout.strip()  # fmt: skip
    tree = root / "trees" / sha
    if not tree.is_dir():
        # Extracted aside and renamed whole, so an interrupted export never passes for a tree.
        partial = root / "trees" / f"{sha}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        archive = subprocess.Popen(["git", "archive", sha], cwd=REPO_ROOT, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(partial)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise SystemExit(f"git archive {sha} failed")
        partial.rename(tree)
    return tree


def parse_log(log: str) -> dict:
    """The per-step records (loss, tokens seen, step rate) and the GPU the efficiency callback detected."""
    steps, gpu = [], None
    for line in log.splitlines():
        if line.startswith("{'loss'"):
            record = ast.literal_eval(line)
            steps.append(
                {
                    "loss": float(record["loss"]),
                    "tokens_seen": int(record["num_input_tokens_seen"]),
                    # The first step's record carries no rate.
                    "tokens_per_second": float(record.get("step_tokens_per_second", "nan")),
                }
            )
        elif "Detected GPU:" in line:
            gpu = line.split("Detected GPU:")[1].split(",")[0].strip()
    return {"steps": steps, "gpu": gpu}


def launch(tree: Path, seq: int, batch: int, run_dir: Path, steps: int) -> dict | None:
    """One launch in ``tree``; its parsed log, or None when it ran out of memory. Any other failure raises."""
    run_dir.mkdir(parents=True, exist_ok=True)
    command = launch_command(seq, batch, str(run_dir / "output"), steps)
    environment = {**os.environ, "PYTHONPATH": str(tree), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    print(f"[sweep] {tree.name[:12]} {seq}x{batch}: {shlex.join(command)}", flush=True)
    process = subprocess.run(
        command, cwd=tree, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    (run_dir / "launch.log").write_text(process.stdout)
    if process.returncode:
        tail = "\n".join(process.stdout.splitlines()[-40:])
        # Only the traceback at the end decides: an earlier line may name an out-of-memory error the run survived.
        if any(marker in tail for marker in OUT_OF_MEMORY):
            return None
        raise SystemExit(f"{run_dir}: exit status {process.returncode}\n{tail}")
    parsed = parse_log(process.stdout)
    if len(parsed["steps"]) != steps:
        raise SystemExit(f"{run_dir}: {len(parsed['steps'])} step records, expected {steps}")
    return parsed


def tokens_per_second(steps: list[dict]) -> float:
    """The rate over the measured steps: their tokens over the sum of each step's tokens at its own rate."""
    tokens = [b["tokens_seen"] - a["tokens_seen"] for a, b in zip(steps, steps[1:], strict=False)]
    measured = list(zip(tokens[SKIPPED_STEPS - 1 :], steps[SKIPPED_STEPS:], strict=True))
    return sum(n for n, _ in measured) / sum(n / step["tokens_per_second"] for n, step in measured)


def find_max_batch(tree: Path, seq: int, out: Path) -> int:
    """The largest batch, doubling from 2, at which the base fits ``seq`` within :data:`MAX_BATCH_TOKENS`; 1 when
    batch 2 does not fit."""
    fitting, batch = 1, 2
    while batch * seq <= MAX_BATCH_TOKENS:
        if launch(tree, seq, batch, out / "max-batch" / f"{seq}x{batch}", PROBE_STEPS) is None:
            break
        fitting, batch = batch, batch * 2
    print(f"[sweep] {seq}: the base fits batch {fitting}", flush=True)
    return fitting


def measure_point(trees: dict[str, Path], seq: int, batch: int, repeats: int, out: Path) -> dict:
    """``repeats`` launches a side after one discarded warm-up each, the order alternating per pair."""
    point = out / f"{seq}x{batch}"
    for side in SIDES:
        launch(trees[side], seq, batch, point / f"{side}-warm-up", PROBE_STEPS)
    runs: dict[str, list[dict]] = {side: [] for side in SIDES}
    for repeat in range(repeats):
        for side in SIDES if repeat % 2 == 0 else SIDES[::-1]:
            result = launch(trees[side], seq, batch, point / f"{side}-{repeat + 1}", STEPS)
            if result is None:
                raise SystemExit(f"{seq}x{batch}: {side} ran out of memory in a measured launch")
            runs[side].append(result)
    return judge_point(seq, batch, runs)


def judge_point(seq: int, batch: int, runs: dict[str, list[dict]]) -> dict:
    """Per side the median rate and its spread; whether every launch trained the same tokens; the largest gap
    between a head step's loss and the base's mean at that step, beside the base's own largest spread."""
    seen = {json.dumps([step["tokens_seen"] for step in run["steps"]]) for side in SIDES for run in runs[side]}
    if len(seen) != 1:
        raise SystemExit(f"{seq}x{batch}: the launches trained different tokens, so their rates do not compare")
    rates = {side: [tokens_per_second(run["steps"]) for run in runs[side]] for side in SIDES}
    base_losses = list(zip(*([step["loss"] for step in run["steps"]] for run in runs["base"]), strict=True))
    base_mean = [statistics.mean(losses) for losses in base_losses]
    head_gap = max(
        abs(step["loss"] - mean) for run in runs["head"] for step, mean in zip(run["steps"], base_mean, strict=True)
    )
    base_spread = max(max(losses) - min(losses) for losses in base_losses)
    medians = {side: statistics.median(rates[side]) for side in SIDES}
    return {
        "seq": seq,
        "batch": batch,
        "gpu": sorted({run["gpu"] for side in SIDES for run in runs[side]}),
        "tokens_per_second": rates,
        "median": medians,
        "speedup": medians["head"] / medians["base"],
        "same_tokens": True,
        "head_loss_gap": head_gap,
        "base_loss_spread": base_spread,
    }


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).absolute()
    out = Path(args.out).absolute() if args.out else root / "results"
    trees = {"base": export_tree(args.base, root), "head": export_tree("HEAD", root)}
    print(f"[sweep] base {trees['base'].name}, head {trees['head'].name}, out {out}", flush=True)
    for seq in args.seq or LENGTHS:
        largest = find_max_batch(trees["base"], seq, out)
        batches = list(dict.fromkeys((1, largest)))
        for batch in batches:
            result = measure_point(trees, seq, batch, args.repeats, out)
            # At a length where the base fits only batch 1, the one launch set stands for both required points.
            result["labels"] = [f"seq {seq // 1024}k, batch {name}" for name, b in (("1", 1), ("max", largest))
                                if b == batch]  # fmt: skip
            result["max_batch"] = largest
            result |= {"base_commit": trees["base"].name, "head_commit": trees["head"].name, "repeats": args.repeats}
            (out / f"{seq}x{batch}.json").write_text(json.dumps(result, indent=1))
            print(f"[sweep] {seq}x{batch}: x{result['speedup']:.3f} {json.dumps(result['median'])}", flush=True)
    return 0


def report(args: argparse.Namespace) -> int:
    points = sorted(
        (json.loads(path.read_text()) for directory in args.dirs for path in Path(directory).glob("[0-9]*x[0-9]*.json")),
        key=lambda point: (point["seq"], point["batch"]),
    )
    for point in points:
        base, head = point["tokens_per_second"]["base"], point["tokens_per_second"]["head"]
        print(
            f"{point['seq']:>6}x{point['batch']:<3} base {point['median']['base']:>8.0f} [{min(base):.0f}-"
            f"{max(base):.0f}]  head {point['median']['head']:>8.0f} [{min(head):.0f}-{max(head):.0f}]  "
            f"x{point['speedup']:.3f}  same tokens {point['same_tokens']}  loss gap {point['head_loss_gap']:.4f} "
            f"(base spread {point['base_loss_spread']:.4f})  {', '.join(point['labels'])}  {point['gpu']}"
        )
    for point in points:
        for label in point["labels"]:
            print(
                f'  - {{label: "{label}", baseline: {point["median"]["base"]:.0f}, value: {point["median"]["head"]:.0f}}}'
            )
    return 0


def curve(args: argparse.Namespace) -> int:
    """A long run at one point: the base twice and HEAD once, the gap between the two base runs being the noise
    floor the head's gap to the first base run is read against."""
    root = Path(args.root).absolute()
    out = Path(args.out).absolute() if args.out else root / "curve"
    trees = {"base": export_tree(args.base, root), "head": export_tree("HEAD", root)}
    runs = {
        name: launch(trees[side], args.seq, args.batch, out / name, args.steps)
        for name, side in (("base-1", "base"), ("head", "head"), ("base-2", "base"))
    }
    if any(run is None for run in runs.values()):
        raise SystemExit(f"{args.seq}x{args.batch} ran out of memory")
    losses = {name: [step["loss"] for step in run["steps"]] for name, run in runs.items()}
    if len({json.dumps([step["tokens_seen"] for step in run["steps"]]) for run in runs.values()}) != 1:
        raise SystemExit("the runs trained different tokens")
    window = losses["base-1"][-100:]
    summary = {
        "seq": args.seq,
        "batch": args.batch,
        "steps": args.steps,
        "base_commit": trees["base"].name,
        "head_commit": trees["head"].name,
        "last_100_mean": {name: statistics.mean(values[-100:]) for name, values in losses.items()},
        "mean_abs_gap_to_base_1": {
            name: statistics.mean(abs(a - b) for a, b in zip(values, losses["base-1"], strict=True))
            for name, values in losses.items()
            if name != "base-1"
        },
        "losses": losses,
    }
    (out / "curve.json").write_text(json.dumps(summary, indent=1))
    print(f"[sweep] last 100 steps, base-1 mean {statistics.mean(window):.4f}: {json.dumps(summary['last_100_mean'])}")
    print(f"[sweep] mean |loss - base-1| per step: {json.dumps(summary['mean_abs_gap_to_base_1'])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    both = commands.add_parser("run", help="measure the base commit and HEAD, interleaved")
    both.add_argument("--base", required=True, help="the base commit")
    both.add_argument("--root", required=True, help="scratch directory for the exported trees and results")
    both.add_argument("--out", help="result directory (default: <root>/results)")
    both.add_argument("--seq", type=int, action="append", choices=LENGTHS, help="one length (default: all)")
    both.add_argument("--repeats", type=int, default=3)
    commands.add_parser("report", help="the table and manifest points of result directories").add_argument(
        "dirs", nargs="+"
    )
    long = commands.add_parser("curve", help="loss curves of a long run: the base twice, HEAD once")
    long.add_argument("--base", required=True, help="the base commit")
    long.add_argument("--root", required=True, help="scratch directory for the exported trees and results")
    long.add_argument("--out", help="result directory (default: <root>/curve)")
    long.add_argument("--seq", type=int, default=4096, choices=LENGTHS)
    long.add_argument("--batch", type=int, default=1)
    long.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    return {"run": run, "report": report, "curve": curve}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
