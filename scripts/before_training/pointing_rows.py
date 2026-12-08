"""The row a pointing dataset writes: an image question asking for Qwen-VL's 0-1000 points inside ``<answer>``, the
image's bytes, and its target mask as COCO RLE JSON text, the shape the ``pointing`` reward term reads."""

import json
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image, List, Value

from halo.rewards.graders.regions import MaskRegion, encode_coco_rle

# Replaces a RoboPoint-style request for [0, 1] coordinates: Qwen-VL models point on 0-1000 whatever the prompt says.
INSTRUCTION = (
    " Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple contains "
    "the x and y coordinates of a point satisfying the conditions above. The coordinates should be integers between 0 "
    "and 1000, indicating the normalized pixel locations of the points in the image. Put the final list inside "
    "<answer></answer> tags."
)
FEATURES = Features(
    {
        "id": Value("string"),
        "category": Value("string"),
        "question": Value("string"),
        "prompt": List({"role": Value("string"), "content": List({"type": Value("string"), "text": Value("string")})}),
        "images": List(Image()),
        "answer": Value("string"),
    }
)


def task_of(question: str) -> str:
    """The question without its answer-format sentences (and RoboPoint's ``<image>`` line)."""
    task, found, _ = question.removeprefix("<image>\n").partition(" Your answer should be")
    if not found:
        raise ValueError(
            f"no answer-format sentence (' Your answer should be') to replace in {question[:120]!r}; "
            "drop the row or rewrite its question"
        )
    return task


def build_pointing_row(row_id: str, category: str, question: str, image: bytes, mask: np.ndarray) -> dict:
    """A row whose mask is parsed as the grader parses it, so an empty one fails here rather than mid-run."""
    rle = encode_coco_rle(mask.tolist())
    try:
        MaskRegion.from_coco_rle(rle)
        task = task_of(question)
    except ValueError as error:
        raise ValueError(f"row {row_id}: {error}") from error
    return {
        "id": row_id,
        "category": category,
        "question": task,
        "prompt": [
            {
                "role": "user",
                "content": [{"type": "image", "text": None}, {"type": "text", "text": task + INSTRUCTION}],
            }
        ],
        "images": [{"bytes": image, "path": None}],
        "answer": json.dumps(rle),
    }


def build_sft_row(row: dict, points: list[tuple[float, float]]) -> dict:
    """The row as an SFT conversation: ``points`` (each axis in ``[0, 1]``) answered as ``INSTRUCTION`` asks."""
    listed = ", ".join(f"({round(x * 1000)}, {round(y * 1000)})" for x, y in points)
    answer = {"role": "assistant", "content": [{"type": "text", "text": f"<answer>[{listed}]</answer>"}]}
    return {**row, "prompt": [*row["prompt"], answer]}


def save_pointing_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows, features=FEATURES).to_parquet(path)
