#!/usr/bin/env python
"""Turn an offline-GRPO dataset into SFT rows: each prompt answered by its highest-reward completion (rejection
sampling), kept only when that reward reaches ``--min_reward``."""

import argparse
import logging
import math
from pathlib import Path

from datasets import Dataset, Features, Image, List

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)


def _as_prompt_turn(turn: dict, parts: bool) -> dict:
    dropped = sorted(
        key
        for key, value in turn.items()
        if key not in ("role", "content") and (value.strip() if isinstance(value, str) else value)
    )
    if dropped:
        raise ValueError(
            f"a kept completion turn carries {dropped}, which these SFT rows would drop; "
            "generate without reasoning or tool calls, or keep them inside content"
        )
    content = turn["content"]
    if parts and isinstance(content, str):
        content = [{"type": "text", "text": content}]
    elif not parts and isinstance(content, list):
        raise ValueError("a completion holds content parts but its prompt holds plain strings; store one shape")
    return {"role": turn["role"], "content": content}


def build_best_completion_row(row: dict, min_reward: float) -> dict | None:
    """``row`` with its best completion appended to ``prompt``, or ``None`` below ``min_reward``; ties go to the first.

    Raises ``ValueError`` on a group without one finite reward per completion, or a kept turn holding more than
    ``role`` and ``content``."""
    rewards = row["rewards"]
    if len(rewards) != len(row["completions"]):
        raise ValueError(f"{len(row['completions'])} completions but {len(rewards)} rewards; rescore the group")
    if not rewards or not all(isinstance(reward, (int, float)) and math.isfinite(reward) for reward in rewards):
        raise ValueError(f"rewards {rewards} hold no finite score to rank; rescore the group or drop the row")
    best = max(range(len(rewards)), key=rewards.__getitem__)
    if rewards[best] < min_reward:
        return None
    parts = any(isinstance(turn["content"], list) for turn in row["prompt"])
    turns = [_as_prompt_turn(turn, parts) for turn in row["completions"][best]]
    if not turns:
        raise ValueError("the best completion holds no turn; drop empty completions before scoring")
    kept = {key: value for key, value in row.items() if key not in ("completions", "rewards")}
    return {**kept, "prompt": [*row["prompt"], *turns]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Offline-GRPO .parquet (image rows, as generate_image_groups.py writes) or text-only .jsonl, with "
        "'completions' and 'rewards'.",
    )
    parser.add_argument("--output", required=True, help="SFT rows written as .parquet.")
    parser.add_argument(
        "--min_reward",
        type=float,
        required=True,
        help="A prompt whose best completion scores below this is left out (1.0 keeps only full-credit answers).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.min_reward):
        parser.error(f"--min_reward {args.min_reward} is not finite")
    if Path(args.input).suffix not in (".parquet", ".jsonl"):
        parser.error(f"--input {args.input} is neither .parquet nor .jsonl")
    if Path(args.output).suffix != ".parquet":
        parser.error(f"--output {args.output} must be .parquet, which keeps image bytes")
    return args


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    source, output = Path(args.input), Path(args.output)
    groups = Dataset.from_parquet(str(source)) if source.suffix == ".parquet" else Dataset.from_json(str(source))
    missing = {"prompt", "completions", "rewards"} - set(groups.column_names)
    if missing:
        raise ValueError(f"{source} lacks {sorted(missing)}: pass scored groups, e.g. generate_image_groups.py output")
    if source.suffix == ".jsonl" and "images" in groups.column_names:
        raise ValueError(f"{source} holds images, which a .jsonl stores as paths; pass the groups as .parquet")
    features = Features({name: f for name, f in groups.features.items() if name not in ("completions", "rewards")})
    # Image bytes pass through as read: decoding and re-encoding would rewrite them.
    for name, feature in groups.features.items():
        if isinstance(feature, Image):
            groups = groups.cast_column(name, Image(decode=False))
        elif isinstance(feature, List) and isinstance(feature.feature, Image):
            groups = groups.cast_column(name, List(Image(decode=False)))
    rows = [kept for row in groups if (kept := build_best_completion_row(row, args.min_reward)) is not None]
    if not rows:
        raise ValueError(f"no prompt in {source} has a completion scoring at least {args.min_reward}")
    selected = Dataset.from_list(rows, features=features)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(output)
    logger.info("kept %d of %d prompts (best reward >= %s) -> %s", len(rows), len(groups), args.min_reward, output)


if __name__ == "__main__":
    main()
