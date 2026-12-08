#!/usr/bin/env python
"""Write Where2Place (RoboPoint's free-space pointing benchmark, 100 images) as ``pointing`` evaluation rows: the
benchmark's point question, its image in ``images`` and its mask in ``answer`` as COCO RLE JSON text. A test set only.

    halo run prepare-where2place --output_path data/where2place.parquet
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image, List, Value
from huggingface_hub import snapshot_download
from PIL import Image as PILImage

from halo.log import configure_cli_logging
from halo.rewards.graders.regions import MaskRegion, encode_coco_rle

logger = logging.getLogger(__name__)

DATASET = "wentao-yuan/where2place"
REVISION = "54e4be4680a4f6c3b9348e5af3497cc36dedc08d"
FEATURES = Features(
    {
        "question_id": Value("int64"),
        "category": Value("string"),
        "prompt": List({"role": Value("string"), "content": List({"type": Value("string"), "text": Value("string")})}),
        "images": List(Image()),
        "answer": Value("string"),
    }
)


def target_mask(root: Path, stem: str) -> np.ndarray:
    """The lossless PNG mask where the release has one; else its JPEG, whose compression noise the threshold drops."""
    png = root / "masks" / f"{stem}.png"
    path = png if png.is_file() else root / "masks" / f"{stem}.jpg"
    with PILImage.open(path) as mask:
        return np.asarray(mask.convert("L")) > 127


def build_row(root: Path, question: dict) -> dict:
    image = root / "images" / question["image"]
    mask = target_mask(root, Path(question["image"]).stem)
    with PILImage.open(image) as opened:
        width, height = opened.size
    if mask.shape != (height, width):
        raise ValueError(f"{question['image']}: mask {mask.shape[::-1]} does not match image {(width, height)}")
    rle = encode_coco_rle(mask.tolist())
    # The grader's own parse, so an empty mask fails here rather than mid-evaluation.
    MaskRegion.from_coco_rle(rle)
    return {
        "question_id": question["question_id"],
        "category": question["category"],
        "prompt": [
            {
                "role": "user",
                "content": [{"type": "image", "text": None}, {"type": "text", "text": question["text"]}],
            }
        ],
        "images": [{"bytes": image.read_bytes(), "path": None}],
        "answer": json.dumps(rle),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_path", required=True, type=Path, help="parquet file to write")
    parser.add_argument("--revision", default=REVISION, help=f"dataset revision (default: {REVISION[:12]})")
    args = parser.parse_args()
    configure_cli_logging()

    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=args.revision))
    lines = (root / "point_questions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [build_row(root, json.loads(line)) for line in lines if line.strip()]
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows, features=FEATURES).to_parquet(args.output_path)
    logger.info(f"{len(rows)} questions written to {args.output_path}")


if __name__ == "__main__":
    main()
